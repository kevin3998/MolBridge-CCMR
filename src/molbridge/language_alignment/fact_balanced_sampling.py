"""Deterministic fact/polarity sampling over a finite, non-replacement pool.

Model/loss independent. Every sampled pair contains one positive and one negative
for one fact. Molecules already reserved for other tasks cannot be consumed.
Single-class facts belong to sanity checks, never fake balanced supervision.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import heapq
from typing import Mapping, Sequence

import numpy as np

SAMPLING_VERSION = 'molbridge_fact_polarity_capacity_balanced_v2'


def stable_key(*parts):
    return hashlib.sha256('\0'.join(map(str, (SAMPLING_VERSION, *parts))).encode()).hexdigest()


def scaffold_round_robin(indices, scaffold_ids, ranks):
    """Visit each available scaffold once before taking its second molecule."""
    indices = np.asarray(indices, dtype=np.int64)
    if not len(indices):
        return indices
    grouped = indices[np.lexsort((ranks[indices], scaffold_ids[indices]))]
    groups = scaffold_ids[grouped]
    starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
    within = np.arange(len(grouped)) - np.repeat(starts, np.diff(np.r_[starts, len(grouped)]))
    return grouped[np.lexsort((ranks[grouped], within))]


def sample_fact_balanced(
    *, identities: Sequence[str], scaffolds: Sequence[str], truth: np.ndarray,
    facts: Sequence[Mapping], quotas: Mapping[str, int], reserved: Sequence[bool],
    epoch: int, seed: int = 42,
):
    """Return (molecule_index, fact_column, polarity) and honest capacity accounting.

    Initial reservations prioritize the rarest fact so every feasible fact gets a
    pair before bulk allocation. A task-normalized water-filling heap distributes
    the remaining budget equally across facts until their finite pools run out.
    A shared used mask enforces one molecule/epoch, including across task types.
    """
    n = len(identities)
    if len(set(identities)) != n or len(scaffolds) != n:
        raise ValueError('molecular identities must be unique and align with scaffolds')
    truth = np.asarray(truth)
    reserved = np.asarray(reserved, dtype=bool)
    if truth.dtype != np.bool_ or truth.shape != (n,len(facts)) or reserved.shape != (n,):
        raise ValueError('boolean truth table or reserved mask does not align')
    if len({(f['task'], f['fact']) for f in facts}) != len(facts):
        raise ValueError('duplicate task/fact cell')
    if set(quotas) != {f['task'] for f in facts} or any(q < 0 for q in quotas.values()):
        raise ValueError('task quotas do not match fact definitions')
    if sum(quotas.values()) > int((~reserved).sum()):
        raise ValueError('insufficient unique unreserved molecules')
    used = reserved.copy()
    ranks = np.array([int(stable_key('molecule',seed,epoch,x)[:16],16) for x in identities],dtype=np.uint64)
    _, scaffold_ids = np.unique(np.asarray(scaffolds), return_inverse=True)
    # Keep rare minority molecules from being casually spent as majority examples
    # of unrelated facts. They remain available when a cell actually needs them.
    protected=np.zeros(n,dtype=bool)
    nominal={task:quota/(2*sum(f['task']==task for f in facts)) for task,quota in quotas.items()}
    for column,fact in enumerate(facts):
        yes=int((truth[:,column]&~reserved).sum());no=int((~truth[:,column]&~reserved).sum())
        if 0<min(yes,no)<nominal[fact['task']]:
            protected |= (truth[:,column] if yes<=no else ~truth[:,column]) & ~reserved

    def ordered(indices):
        return np.concatenate([scaffold_round_robin(indices[~protected[indices]],scaffold_ids,ranks),
                               scaffold_round_robin(indices[protected[indices]],scaffold_ids,ranks)])

    cells, stats = {}, []
    for column,fact in enumerate(facts):
        positive = np.flatnonzero(truth[:,column] & ~reserved)
        negative = np.flatnonzero(~truth[:,column] & ~reserved)
        total_positive = int(truth[:,column].sum())
        info = dict(task=fact['task'],fact=fact['fact'],pool_yes=total_positive,pool_no=n-total_positive,
                    eligible_yes=len(positive),eligible_no=len(negative),sampled_yes=0,sampled_no=0,
                    status='core' if total_positive and total_positive<n else 'single_class_sanity_only')
        stats.append(info)
        if info['status'] != 'core':
            continue
        if not len(positive) or not len(negative):
            info['status']='unavailable_after_other_task_reservations'
            continue
        cells[column] = {'positive':ordered(positive),
                         'negative':ordered(negative),
                         'positive_cursor':0,'negative_cursor':0,'pairs':0,
                         'capacity':min(len(positive),len(negative)),
                         'tie':stable_key('fact',seed,epoch,fact['task'],fact['fact'])}
    pair_budget={task:int(quota)//2 for task,quota in quotas.items()}
    consumed=Counter()
    fact_counts=Counter(facts[i]['task'] for i in cells)
    assignments=[]

    def peek(cell,polarity):
        key=polarity+'_cursor'; candidates=cell[polarity]
        while cell[key]<len(candidates) and used[candidates[cell[key]]]:
            cell[key]+=1
        return int(candidates[cell[key]]) if cell[key]<len(candidates) else None

    def take_pair(column):
        cell=cells[column]
        positive,negative=peek(cell,'positive'),peek(cell,'negative')
        if positive is None or negative is None:
            return False
        used[positive]=used[negative]=True
        cell['positive_cursor']+=1; cell['negative_cursor']+=1; cell['pairs']+=1
        assignments.extend([(positive,column,True),(negative,column,False)])
        consumed[facts[column]['task']]+=1
        return True

    # A rare fact must not be starved by bulk sampling a common overlapping fact.
    for column in sorted(cells,key=lambda c:(cells[c]['capacity'],cells[c]['tie'])):
        task=facts[column]['task']
        if consumed[task]<pair_budget[task]:
            take_pair(column)
    # Exhaust the jointly shared, genuinely scarce support fairly before common
    # strata can consume it. This never duplicates a molecule or invents a label.
    scarce=[c for c in cells if cells[c]['capacity']<nominal[facts[c]['task']]]
    while scarce:
        active=[]
        for column in sorted(scarce,key=lambda c:(cells[c]['pairs'],cells[c]['capacity'],cells[c]['tie'])):
            task=facts[column]['task']
            if consumed[task]<pair_budget[task] and take_pair(column):
                active.append(column)
        scarce=active
    heap=[]
    for column,cell in cells.items():
        task=facts[column]['task']
        if pair_budget[task]:
            heapq.heappush(heap,(cell['pairs']*fact_counts[task]/pair_budget[task],cell['capacity'],cell['tie'],column))
    while heap:
        _,_,_,column=heapq.heappop(heap)
        task=facts[column]['task'];cell=cells[column]
        if consumed[task]>=pair_budget[task]:
            continue
        if take_pair(column):
            heapq.heappush(heap,(cell['pairs']*fact_counts[task]/pair_budget[task],cell['capacity'],cell['tie'],column))
    for task,budget in pair_budget.items():
        if consumed[task]!=budget:
            raise ValueError(f'{task}: cannot fill balanced quota without reuse ({consumed[task]}/{budget} pairs)')
    # The one unavoidable odd record alternates polarity by epoch; no fact gets
    # an arbitrarily large majority tail to fill its quota.
    for task,quota in quotas.items():
        if quota%2:
            preference='positive' if epoch%2==0 else 'negative'
            candidates=sorted((c for c in cells if facts[c]['task']==task),
                              key=lambda c:(cells[c]['pairs'],cells[c]['tie']))
            chosen=next(((c,peek(cells[c],preference)) for c in candidates
                         if peek(cells[c],preference) is not None),None)
            if chosen is None:
                raise ValueError(f'{task}: unavailable polarity for odd quota')
            c,index=chosen;used[index]=True
            assignments.append((index,c,preference=='positive'))
    for index,column,positive in assignments:
        stats[column]['sampled_yes' if positive else 'sampled_no']+=1
    for info in stats:
        if info['status']=='core' and not info['sampled_yes']:
            info['status']='shared_pool_exhausted'
        elif info['status']=='core' and min(info['sampled_yes'],info['sampled_no'])<100:
            info['status']='balanced_but_low_unique_support'
    assert len(assignments)==sum(quotas.values())
    assert len({a[0] for a in assignments})==len(assignments)
    assert all(abs(x['sampled_yes']-x['sampled_no'])<=1 for x in stats)
    return assignments,stats

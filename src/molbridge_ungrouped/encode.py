"""Resumable full-precision packet export; no adapter or LLM training."""
import argparse
import functools
import json
import shutil
import sqlite3
import time
from collections import Counter
from pathlib import Path

import torch
from .runtime import ROOT, config, publish, read, sha
from .representation import load_representation, graph_from_smiles
from ._stage1.graph_corruption import generate_valid_graph_corruption
from ._stage1.stage1b_v2_optimized_batch import Stage1BV2OptimizedCollator
from ._stage1.data_schema import MolecularGraph
from rdkit import Chem
from ogb.utils.features import atom_to_feature_vector,bond_to_feature_vector
from .runtime import load_legacy_package
load_legacy_package()
from molbridge_interns2_legacy.stage2.token_cache import write_token_cache_shard
from molbridge_interns2_legacy.stage2.hashing import canonical_json_sha256
from molbridge_interns2_legacy.stage2.formal_tasks import build_fact_supervision


@functools.lru_cache(maxsize=2)
def source_records(path):
    return torch.load(ROOT/path,map_location='cpu',weights_only=True)


def source_graph(row):
    """Preserve registered SMILES and atom order; never recanonicalize source IDs."""
    original=source_records(row['source'])[row['rownum']]
    assert original['canonical_smiles']==row['smiles'] and original['molecule_hash']==row['hash']
    mol=Chem.MolFromSmiles(row['smiles'])
    assert mol is not None and len(Chem.GetMolFrags(mol))==1
    x=torch.tensor([atom_to_feature_vector(a) for a in mol.GetAtoms()],dtype=torch.long)
    edges=[];attributes=[]
    for bond in mol.GetBonds():
        u,v=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx();f=bond_to_feature_vector(bond)
        edges.extend([(u,v),(v,u)]);attributes.extend([f,f])
    ei=torch.tensor(edges,dtype=torch.long).t().contiguous() if edges else torch.empty((2,0),dtype=torch.long)
    ea=torch.tensor(attributes,dtype=torch.long) if attributes else torch.empty((0,3),dtype=torch.long)
    assert torch.equal(x,original['graph_x']),row['hash']
    assert torch.equal(ei,original['graph_edge_index']),row['hash']
    stored=original['graph_edge_attr']
    if not torch.equal(ea,stored):
        # Registered SMILES (and its hash) is the molecular identity authority.
        # A second RDKit canonicalization can flip a macrocyclic double-bond
        # stereo label. Recompute only from the unchanged registered string;
        # reject any topology, bond-type, conjugation, or atom-feature drift.
        assert ea.shape==stored.shape and torch.equal(ea[:,[0,2]],stored[:,[0,2]]),row['hash']
        changed=(ea!=stored).nonzero()
        assert torch.all(changed[:,1]==1)
        print(json.dumps({'event':'source_bond_stereo_correction','molecule_hash':row['hash'],'directed_edge_indices':changed[:,0].tolist(),'stored_values':stored[changed[:,0],1].tolist(),'registered_smiles_values':ea[changed[:,0],1].tolist(),'authority':'unchanged_registered_smiles'}),flush=True)
    charge=sum(a.GetFormalCharge() for a in mol.GetAtoms())
    assert charge==int(original['net_charge'])
    return MolecularGraph(x=x,edge_index=ei,edge_attr=ea,molecule_id=row['hash'],canonical_smiles=row['smiles'],net_charge=charge)


def encode_rows(rows, model, col, device):
    identities=[r['hash'] for r in rows]
    parts=[];hashes=list(identities);variants=[0]*len(rows)
    if rows[0]['split']=='zinc':
        records=[]
        for r in rows:
            item=dict(source_records(r['source'])[r['rownum']])
            assert item['canonical_smiles']==r['smiles']
            item['corruption_available']=bool(r['has_corrupt'])
            records.append(item)
        b=col(records).to(device)
        parts.append(model.packet(b))
        if b.corrupted_hierarchy is not None:
            parts.append(model.encode_tokens(b.corrupted_hierarchy,b.corrupted_relations))
            ix=b.corruption_indices.cpu().tolist()
            hashes.extend(identities[i] for i in ix);variants.extend([1]*len(ix))
        for r in rows:
            if r['required_facts']!='[]':
                supervision=build_fact_supervision(correct_canonical_smiles=r['smiles'],corrupted_canonical_smiles=r['corrupt_smiles'])
                assert set(json.loads(r['required_facts'])).issubset(supervision.changed_fact_ids)
    else:
        graphs=[source_graph(r) for r in rows]
        parts.append(model.encode_graphs(graphs,device))
        corrupt=[]
        for r,g in zip(rows,graphs):
            if not r['has_corrupt']:continue
            result=generate_valid_graph_corruption(g)
            assert result.ok and result.corrupted_graph is not None,r['hash']
            cg=result.corrupted_graph
            supervision=build_fact_supervision(correct_canonical_smiles=g.canonical_smiles,corrupted_canonical_smiles=cg.canonical_smiles)
            assert supervision.preference_available
            assert set(json.loads(r['required_facts'])).issubset(supervision.changed_fact_ids)
            corrupt.append(cg);hashes.append(r['hash']);variants.append(1)
        if corrupt:parts.append(model.encode_graphs(corrupt,device))
    tokens=torch.cat(parts).float().cpu()
    assert torch.isfinite(tokens).all()
    return tokens,hashes,torch.tensor(variants,dtype=torch.int8)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['zinc','chembl-training','development'],required=True)
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--limit-batches',type=int)
    a=ap.parse_args();c=config();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    prep=ROOT/c['preparation_root'];inventory=read(prep/'input_inventory.json')
    assert sha(prep/'structures.sqlite')==inventory['database_sha256']
    db=sqlite3.connect('file:'+str(prep/'structures.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    rows=[dict(r) for r in db.execute('SELECT * FROM molecules WHERE split=? ORDER BY source,rownum',(a.split,))];db.close()
    out=ROOT/c['cache_root']/a.split
    if a.limit_batches is not None:out=prep/'smoke_cache'/a.split;rows=rows[:a.limit_batches*64]
    out.mkdir(parents=True,exist_ok=True)
    bind={'representation_sha256':c['representation']['weights_sha256'],'input_inventory_sha256':sha(prep/'input_inventory.json'),'exporter_sha256':sha(__file__),'representation_source_sha256':sha(Path(__file__).with_name('representation.py')),'batch_size':64,'precision':'float32_no_autocast','split':a.split,'limit_batches':a.limit_batches}
    if (out/'binding.json').exists():assert read(out/'binding.json')==bind,'Export provenance changed'
    else:publish(out/'binding.json',bind)
    if (out/'manifest.json').exists():print('Already complete',a.split,flush=True);return
    required=len(rows)*2*16*768*4
    if shutil.disk_usage(out).free<required+10*2**30:raise RuntimeError('Insufficient free disk with 10 GiB reserve')
    model=load_representation(c,a.device)
    raw=read(ROOT/'stages/stage1b/data/stage1b_v2_optimized/zinc250k/manifest.json')
    col=Stage1BV2OptimizedCollator(torch.tensor(raw['descriptor_train_mean']),torch.tensor(raw['descriptor_train_std']))
    journal=out/'shards.jsonl';completed=[]
    if journal.exists():
        data=journal.read_bytes();lines=data.splitlines(keepends=True)
        if lines and not lines[-1].endswith(b'\n'):journal.write_bytes(b''.join(lines[:-1]));lines=lines[:-1]
        completed=[json.loads(line) for line in lines]
        for i,s in enumerate(completed):
            assert s['batch_index']==i and sha(out/s['path'])==s['sha256']
    started=time.time();initial=len(completed)
    with torch.inference_mode(),journal.open('a',buffering=1) as log:
        for bi,start in enumerate(range(0,len(rows),64)):
            if bi<initial:continue
            chunk=rows[start:start+64]
            tokens,hashes,variants=encode_rows(chunk,model,col,a.device)
            s=write_token_cache_shard(out,tokens=tokens,molecule_hashes=hashes,variant_ids=variants)
            item={'batch_index':bi,'path':s.path.name,'sha256':s.sha256,'size_bytes':s.path.stat().st_size,'record_count':s.record_count,'variant_counts':s.variant_counts}
            log.write(json.dumps(item)+'\n');completed.append(item)
            if bi%20==0 or start+64>=len(rows):
                progress={'split':a.split,'molecules_completed':min(start+64,len(rows)),'molecules_total':len(rows),'completed_batches':bi+1,'seconds_this_process':time.time()-started}
                publish(out/'progress.json',progress);print(json.dumps(progress),flush=True)
    identities=[];variants=Counter()
    for s in completed:
        p=torch.load(out/s['path'],map_location='cpu',weights_only=True,mmap=True)
        identities.extend((bytes(h).hex(),v) for h,v in zip(p['molecule_hash'].tolist(),p['variant_id'].tolist()))
        variants.update(s['variant_counts'])
    expected={(r['hash'],0) for r in rows}|{(r['hash'],1) for r in rows if r['has_corrupt']}
    assert len(identities)==len(set(identities)) and set(identities)==expected
    old=read(ROOT/inventory['cache'][a.split]['reference_manifest'])
    manifest={k:v for k,v in old.items() if k not in ['shards','provenance','identity_sha256','source_cache_manifest_sha256']}
    manifest.update(representation='ungrouped',formal=a.limit_batches is None,record_count=len(identities),molecule_count=len(rows),variant_counts=dict(variants),identity_sha256=canonical_json_sha256(tuple(identities)),shards=[{k:v for k,v in s.items() if k!='batch_index'} for s in completed],source_cache_manifest_sha256=inventory['cache'][a.split]['reference_manifest_sha256'],export_binding_sha256=sha(out/'binding.json'))
    manifest['provenance']=dict(old['provenance'],stage1b_sha256=c['representation']['weights_sha256'])
    assert sha(c['representation']['architecture_config']['molecular_encoder']['checkpoint_path'])==manifest['provenance']['stage1a_sha256']
    if a.limit_batches is None:
        assert variants==inventory['cache'][a.split]['variant_counts']
        import hashlib
        assert hashlib.sha256(json.dumps(sorted(identities),separators=(',',':')).encode()).hexdigest()==inventory['cache'][a.split]['variant_set_sha256']
    publish(out/'manifest.json',manifest)
    print('EXPORT COMPLETE',a.split,len(identities),flush=True)


if __name__=='__main__':main()

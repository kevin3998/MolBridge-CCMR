"""Shared, provenance-bound RDKit screening for both language backends."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from rdkit import Chem, rdBase
from ..language_alignment.descriptor_backend import compute_descriptors
from .candidate_universe import CONFIG, canonicalize_candidate

ROOT = Path(__file__).resolve().parents[3]
POLICY_PATH = ROOT / 'configs/semantic_readout/rdkit_screening_v1.json'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def reference(path):
    return {'path': str(Path(path).resolve()), 'sha256': digest(path)}

def resolve(item):
    path = Path(item['path'])
    if digest(path) != item['sha256']: raise ValueError('screening input hash mismatch: ' + str(path))
    return path

def publish(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)

def policy():
    value = json.loads(POLICY_PATH.read_text())
    if value['candidate_domain'] != CONFIG['filter']: raise ValueError('candidate-domain policy differs from registered rules')
    if value['descriptor_backend'] != 'rdkit': raise ValueError('only RDKit descriptors supported')
    if value['ranking'] != ['cll_score_descending', 'molecule_hash_ascending']: raise ValueError('unsupported ranking')
    supported = set(compute_descriptors('CCO'))
    for key, bounds in value['descriptor_bounds'].items():
        if key not in supported or not bounds or set(bounds)-{'min','max'}: raise ValueError('invalid descriptor rule')
        if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in bounds.values()): raise ValueError('invalid bound')
        if bounds.get('min',-math.inf)>bounds.get('max',math.inf): raise ValueError('inverted bounds')
    return value

def assess(record, rules):
    smiles = record['canonical_smiles']; key = record['molecule_hash']
    if hashlib.sha256(smiles.encode()).hexdigest() != key: raise ValueError('molecule identity mismatch')
    # Parsing/computation errors stop publication rather than substituting model values.
    values = compute_descriptors(smiles)
    reason, _ = canonicalize_candidate(int(record['pubchem_cid']), smiles)
    reasons = [] if reason == 'accepted' else ['candidate_domain:' + reason]
    for name, bound in rules['descriptor_bounds'].items():
        v = values[name]
        if v < bound.get('min',-math.inf) or v > bound.get('max',math.inf): reasons.append('descriptor:' + name)
    return dict(molecule_hash=key, canonical_smiles=smiles, descriptors=values,
                accepted=not reasons, rejection_reasons=reasons,
                rdkit_canonical_smiles=Chem.MolToSmiles(Chem.MolFromSmiles(smiles),isomericSmiles=True))

def prepare(candidate_ref, output):
    """Run all deterministic filters before loading an LLM; immutable output."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        bound = reference(manifest_path); load(bound, candidate_ref); return bound
    rules = policy(); source = resolve(candidate_ref)
    with gzip.open(source,'rt') as f: candidates = [json.loads(line) for line in f]
    if len({r['molecule_hash'] for r in candidates}) != len(candidates): raise ValueError('duplicate candidate')
    records = [assess(r,rules) for r in candidates]
    data = output / 'descriptors.jsonl'
    tmp = data.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records)); tmp.replace(data)
    sources = [Path(__file__), ROOT/'src/molbridge/language_alignment/descriptor_backend.py',
               ROOT/'src/molbridge/language_alignment/facts.py', ROOT/'src/molbridge/semantic_readout/candidate_universe.py']
    publish(manifest_path, dict(schema_version=1,status='complete',backend='rdkit',rdkit_version=rdBase.rdkitVersion,
        candidate_file=candidate_ref,policy=reference(POLICY_PATH),sources=[reference(p) for p in sources],
        descriptors=reference(data),input_count=len(records),accepted_count=sum(r['accepted'] for r in records),
        rejected_count=sum(not r['accepted'] for r in records),descriptor_columns=list(records[0]['descriptors']),
        ranking=rules['ranking'],model_descriptor_fallback=False,performance_thresholds_invented=False))
    return reference(manifest_path)

def load(binding, candidate_ref):
    manifest = json.loads(resolve(binding).read_text())
    if manifest['candidate_file'] != candidate_ref: raise ValueError('screening candidate source differs')
    resolve(candidate_ref)
    resolve(manifest['policy'])
    if manifest['policy']['sha256'] != digest(POLICY_PATH): raise ValueError('active screening policy changed')
    if manifest['rdkit_version'] != rdBase.rdkitVersion: raise ValueError('RDKit version changed')
    for item in manifest['sources']: resolve(item)
    records = [json.loads(s) for s in resolve(manifest['descriptors']).read_text().splitlines()]
    if len(records)!=manifest['input_count'] or len({r['molecule_hash'] for r in records})!=len(records): raise ValueError('descriptor coverage invalid')
    if sum(r['accepted'] for r in records)!=manifest['accepted_count']: raise ValueError('accepted count mismatch')
    return {r['molecule_hash']:r for r in records}

def eligible_ids(campaign):
    if 'rdkit_screening' not in campaign: raise ValueError('RDKit screening missing: prepare a new campaign')
    return {k for k,r in load(campaign['rdkit_screening'],campaign['candidate_file']).items() if r['accepted']}

def enrich_rank(records, campaign):
    audit = load(campaign['rdkit_screening'],campaign['candidate_file'])
    expected={k for k,r in audit.items() if r['accepted']}
    keys=[r['molecule_hash'] for r in records]
    if len(keys)!=len(set(keys)) or set(keys)!=expected: raise ValueError('accepted candidate score coverage incomplete')
    result=[]
    for row in records:
        if not math.isfinite(float(row['cll_score'])): raise ValueError('nonfinite score')
        values=audit[row['molecule_hash']]['descriptors']
        clean={k:v for k,v in row.items() if k not in values and not k.startswith('rdkit_')}
        clean.update({'rdkit_'+k:v for k,v in values.items()})
        clean.update(descriptor_backend='rdkit',rdkit_filter_pass=True)
        result.append(clean)
    result.sort(key=lambda r:(-float(r['cll_score']),r['molecule_hash']))
    for i,r in enumerate(result,1):r['final_rank']=i
    return result

def finalize_csv(output,campaign):
    """Replace just-created run outputs after exact accepted-set validation."""
    output=Path(output)
    with (output/'all_candidates_cll.csv').open() as f: records=list(csv.DictReader(f))
    records=enrich_rank(records,campaign)
    if not records: raise ValueError('no candidates passed screening')
    for name,values in [('all_candidates_cll.csv',records),('top100_cll.csv',records[:100])]:
        path=output/name;tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
        tmp.replace(path)
    reportpath=output/'ranking.complete.json'
    if reportpath.exists():
        report=json.loads(reportpath.read_text())
        report.update(rdkit_screening=campaign['rdkit_screening'],descriptor_backend='rdkit',
            descriptor_thresholds_applied=True,candidate_count=len(records),
            all_candidates_csv=reference(output/'all_candidates_cll.csv'),top100_csv=reference(output/'top100_cll.csv'))
        publish(reportpath,report)
    return records

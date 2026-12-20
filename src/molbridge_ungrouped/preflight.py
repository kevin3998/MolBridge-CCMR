"""Small representation/adapter checks and full data-readiness audit."""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from .runtime import ROOT,CONFIG,config,publish,read,sha,verify_bindings,verify_cache
from .adapter import build_structured_molecular_adapter


def small(device):
    from .representation import load_representation,graph_from_smiles
    from ._stage1.stage1b_v2_optimized_batch import Stage1BV2OptimizedCollator
    c=config();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rawroot=ROOT/'stages/stage1b/data/stage1b_v2_optimized/zinc250k'
    m=read(rawroot/'manifest.json')
    records=torch.load(rawroot/m['shards']['validation'][0],map_location='cpu',weights_only=True)[:64]
    for r in records:r['corruption_available']=False
    col=Stage1BV2OptimizedCollator(torch.tensor(m['descriptor_train_mean']),torch.tensor(m['descriptor_train_std']))
    model=load_representation(c,device)
    b=col(records).to(device)
    with torch.inference_mode():
        actual=model.packet(b).float().cpu()
        reference_root=ROOT/'docs/results/section_2_2_molecular_representation/si/hierarchy_ablation/runs/ungrouped/seed_42/features/validation'
        ids=read(reference_root/'identities.json')[:64]
        assert all(r['canonical_smiles']==item['smiles'] for r,item in zip(records,ids))
        expected=torch.from_numpy(np.load(reference_root/'tokens.npy',mmap_mode='r')[:64].copy())
        maximum=float((actual-expected).abs().max())
        torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
        rebuilt=model.encode_graphs([graph_from_smiles(r['canonical_smiles'],r['molecule_id']) for r in records],device).cpu()
        rebuilt_error=float((actual-rebuilt).abs().max())
        torch.testing.assert_close(actual,rebuilt,atol=2e-5,rtol=2e-5)
    adapter=build_structured_molecular_adapter().eval()
    duplicate=build_structured_molecular_adapter().eval()
    assert sum(p.numel() for p in adapter.parameters())==5776896
    assert all(torch.equal(v,duplicate.state_dict()[k]) for k,v in adapter.state_dict().items())
    assert not any('level' in k for k in adapter.state_dict())
    x=actual[:2].clone();permutation=torch.randperm(16)
    torch.testing.assert_close(adapter(x[:,permutation]),adapter(x)[:,permutation])
    try:adapter(x,level_ids=torch.zeros(16,dtype=torch.long))
    except ValueError:pass
    else:raise AssertionError('Level IDs were accepted')
    adapter.train();loss=adapter(x).square().mean();loss.backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in adapter.parameters())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    publish(ROOT/c['preparation_root']/'small_preflight.json',{'status':'pass','representation_reference_max_abs_error':maximum,'rebuilt_graph_max_abs_error':rebuilt_error,'reference_molecules':64,'adapter_parameters':5776896,'adapter_same_seed_identical':True,'adapter_token_permutation_equivariant_eval':True,'level_ids_rejected':True,'frozen_representation':True,'formal_training_started':False})
    print('SMALL PREFLIGHT PASS',maximum,rebuilt_error,flush=True)


def data():
    from .runtime import load_legacy_package
    load_legacy_package()
    from molbridge_interns2_legacy.stage2.structured_runtime import load_structured_training_dataset,load_structured_development_dataset
    from molbridge_interns2.language_alignment.model_loader import load_tokenizer
    from molbridge_interns2.language_alignment.input_builder import build_structured_facts_input_builder
    c=config();verify_bindings(c);torch.set_num_threads(4)
    paths=[verify_cache(c,n) for n in ['zinc','chembl-training']]
    dev=verify_cache(c,'development');tokenizer=load_tokenizer(c['model']['model_root'])
    # Real tokenizer/template, allocation-free embedding stub for exact length audit.
    builder=build_structured_facts_input_builder(tokenizer=tokenizer,token_embedding=lambda ids:torch.zeros((len(ids),2048)),max_total_length=256)
    results=[];serialized={}
    for e in [0,1,2,'development']:
        dataset=load_structured_development_dataset(task_plan_manifest_path=ROOT/c['task_manifest'],cache_manifest_path=dev) if e=='development' else load_structured_training_dataset(task_plan_manifest_path=ROOT/c['task_manifest'],cache_manifest_paths=paths,epoch=e)
        lengths=Counter();types=Counter();max_length=0;preferences=0
        for i,r in enumerate(dataset.records):
            # Reuse the builder's actual template serialization, including answer and terminator.
            key=(dataset.questions[i],str(r['target']))
            if key not in serialized:
                prefix,suffix,answer=builder._text_segments(*key)
                serialized[key]=(len(prefix)+16+len(suffix)+len(answer)+1,len(answer))
            length,answer_length=serialized[key]
            assert length<=256,(e,i,length)
            assert 0<answer_length<=(96 if r.get('answer_type')=='caption' else 32)
            max_length=max(max_length,length);lengths[length]+=1;types[r['assigned_task_type']]+=1
            if r['preference_mask']:
                assert (r['molecule_hash'],1) in dataset._locations;preferences+=1
        results.append({'split':e,'records':len(dataset),'max_total_length':max_length,'task_counts':dict(types),'preference_records':preferences})
        print('DATA CHECK',results[-1],flush=True)
        del dataset
    publish(ROOT/c['preparation_root']/'data_preflight.json',{'status':'pass','config_sha256':sha(CONFIG),'splits':results,'cache_manifest_sha256':{n:sha(ROOT/c['cache_root']/n/'manifest.json') for n in ['zinc','chembl-training','development']},'formal_training_started':False})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['small','data']);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    if a.mode=='small':small(a.device)
    else:data()

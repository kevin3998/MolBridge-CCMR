"""One disposable real Intern-S2 optimizer step on completed new cache shards."""
import json
import os
import time
from collections import Counter
import torch
from .runtime import ROOT,CONFIG,config,publish,read,sha,verify_bindings,load_legacy_package
from .adapter import build_structured_molecular_adapter
from .train import LogitDeviceWrapper
from molbridge_interns2.language_alignment.model_loader import load_frozen_causal_lm,load_tokenizer
from molbridge_interns2.language_alignment.input_builder import build_structured_facts_input_builder


def main():
    import fla,causal_conv1d
    assert fla.__version__=='0.5.2' and causal_conv1d.__version__=='1.7.0'
    c=config();verify_bindings(c);torch.set_num_threads(4);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    prep=ROOT/c['preparation_root'];out=prep/'backward_preflight';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Preserve completed backward check')
    load_legacy_package()
    from molbridge_interns2_legacy.stage2.structured_runtime import StructuredFactsTaskCacheDataset,build_structured_facts_schedule
    from molbridge_interns2_legacy.stage2.hashing import canonical_json_sha256
    from molbridge_interns2_legacy.stage2.structured_task_artifacts import load_structured_task_epoch
    from molbridge_interns2_legacy.stage2.optimization import build_stage2_optimizer
    from molbridge_interns2_legacy.stage2 import ddp_training as tr
    paths=[];subset_shards={};available=set()
    for name in ['zinc','chembl-training']:
        root=ROOT/c['cache_root']/name;folder=out/name;folder.mkdir(exist_ok=True)
        lines=(root/'shards.jsonl').read_bytes().splitlines(keepends=True)
        shards=[json.loads(line) for line in lines if line.endswith(b'\n')][:12]
        assert len(shards)==12,'Wait for at least 12 complete batches'
        identities=[];counts=Counter()
        for item in shards:
            p=root/item['path'];assert sha(p)==item['sha256']
            target=folder/p.name
            if not target.exists():os.link(p,target)
            payload=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
            identities.extend((bytes(h).hex(),v) for h,v in zip(payload['molecule_hash'].tolist(),payload['variant_id'].tolist()))
            counts.update(item['variant_counts'])
        available.update(identities)
        old=read(ROOT/'stages/stage2/cache/structure-language-adapter-training'/name/'manifest.json')
        old.update(formal=False,representation='ungrouped',record_count=len(identities),molecule_count=counts['0'],variant_counts=dict(counts),identity_sha256=canonical_json_sha256(tuple(identities)),shards=[{k:v for k,v in s.items() if k!='batch_index'} for s in shards])
        old['provenance']['stage1b_sha256']=c['representation']['weights_sha256']
        publish(folder/'manifest.json',old);paths.append(folder/'manifest.json');subset_shards[name]=[s['sha256'] for s in shards]
    _,records=load_structured_task_epoch(ROOT/c['task_manifest'],epoch=0)
    groups={name:[] for name in ['binary','count','local','caption','preference']}
    for r in records:
        h=r['molecule_hash']
        if (h,0) in available and (not r['preference_mask'] or (h,1) in available):groups[r['assigned_task_type']].append(r)
    quotas={'binary':32,'count':32,'local':24,'caption':24,'preference':16}
    selected=[]
    for k,n in quotas.items():assert len(groups[k])>=n,(k,len(groups[k]));selected.extend(groups[k][:n])
    # Deterministic interleaving exercises all task types in mixed microbatches.
    selected=[selected[i] for i in torch.randperm(128).tolist()]
    dataset=StructuredFactsTaskCacheDataset(selected,cache_manifest_paths=paths,expected_roles=frozenset({'zinc_train','chembl_training'}),require_formal=False)
    tokenizer=load_tokenizer(c['model']['model_root'])
    model=load_frozen_causal_lm(c['model']['model_root'],device_map='balanced',max_memory={i:'38GiB' for i in range(torch.cuda.device_count())})
    device=model.get_input_embeddings().weight.device;backend=LogitDeviceWrapper(model,device)
    assert all(not p.requires_grad for p in backend.parameters()) and not model.training
    adapter=build_structured_molecular_adapter(seed=42).to(device=device,dtype=torch.bfloat16).train()
    builder=build_structured_facts_input_builder(tokenizer=tokenizer,token_embedding=model.get_input_embeddings(),max_total_length=256)
    optimizer=build_stage2_optimizer(adapter)
    original_loss=tr._record_language_loss_values;original_score=tr._assistant_sequence_scores
    tr._record_language_loss_values=lambda logits,labels,weights:original_loss(logits,labels.to(logits.device),weights)
    tr._assistant_sequence_scores=lambda logits,labels:original_score(logits,labels.to(logits.device))
    step=tr.PlannedOptimizerStep(optimizer_step_index=0,microbatches=tuple(tuple(tr.PlannedSample(dataset_index=i,sample_weight=1.) for i in range(start,start+32)) for start in range(0,128,32)),global_real_count=128)
    for i in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(i)
    started=time.time()
    report=tr.train_stage2_optimizer_step(step,dataset=dataset,adapter=adapter,model=backend,input_builder=builder,optimizer=optimizer,schedule=build_structured_facts_schedule(proxy=False),optimizer_step=1,world_size=1,language_loss_reduction='per_record_assistant_mean',preference_loss_coefficient=.5)
    torch.cuda.synchronize()
    assert report.nonfinite_count==0 and report.gradient_norm>0
    assert all(p.grad is None for p in backend.parameters())
    result={'status':'global_step_passed','config_sha256':sha(CONFIG),'representation_sha256':c['representation']['weights_sha256'],'cache_subset_shards':subset_shards,'task_counts':quotas,'real_records':128,'microbatch_size':32,'gradient_accumulation_steps':4,'loss':report.language_loss,'preference_loss':report.preference_loss,'gradient_norm':report.gradient_norm,'nonfinite_count':report.nonfinite_count,'frozen_llm_gradients_absent':True,'temporary_adapter_only':True,'formal_training_started':False,'seconds':time.time()-started,'peak_memory_mib':[round(torch.cuda.max_memory_allocated(i)/2**20) for i in range(torch.cuda.device_count())]}
    # Exercise official cached greedy inference twice with the disposable adapter.
    from molbridge_interns2.cached_generation import greedy_cached
    adapter.eval();replays=[]
    with torch.inference_mode():
        for i in [0,1]:
            sample=dataset[i];packet=adapter(sample.correct_tokens[None].to(device=device,dtype=torch.bfloat16))
            prompt=builder.build_generation_prompts(packet,questions=(sample.question,))
            a=greedy_cached(model,prompt,tokenizer=tokenizer,max_new_tokens=4)
            b=greedy_cached(model,prompt,tokenizer=tokenizer,max_new_tokens=4)
            assert a==b;replays.append({'molecule_hash':sample.molecule_hash,'max_new_tokens':4,'replay_equal':True})
    result['short_generation_smoke']=replays
    publish(out/'result.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()

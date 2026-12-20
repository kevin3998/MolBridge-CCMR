"""Resumable single-record, padding-free Intern-S2 development evaluation."""
import json, hashlib, time, math, argparse
from pathlib import Path
import torch
from safetensors.torch import load_file
from molbridge_interns2.train_five_task import ROOT, TASK_MANIFEST, load_legacy_package, sha256
from molbridge_interns2.language_alignment.model_loader import load_tokenizer,load_frozen_causal_lm
from molbridge_interns2.language_alignment.adapter import build_structured_molecular_adapter
from molbridge_interns2.language_alignment.input_builder import build_structured_facts_input_builder
load_legacy_package()
from molbridge_interns2_legacy.stage2.structured_runtime import load_structured_development_dataset
from molbridge_interns2_legacy.stage2 import seed42_evaluation as ev
from molbridge_interns2_legacy.stage2.structured_evaluation import compute_structured_generation_metrics
RUN=ROOT/'stages/stage2/checkpoints/structure-language-adapter/backends/interns2_preview_35b/runs/five_task_rdkit_v1_seed42'
OUT=RUN/'evaluation'

def publish(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)

# Avoid advancing recurrent state through masked padding. Recompute full prefix;
# same greedy policy and token caps, no KV-cache implementation assumptions.
def greedy(model,prompts,*,tokenizer,max_new_tokens):
 assert len(prompts.lengths)==1
 emb=prompts.inputs_embeds[:, :prompts.lengths[0]]
 tokens=[];terminated=False;end=tokenizer.convert_tokens_to_ids('<|im_end|>')
 for _ in range(max_new_tokens):
  z=model(inputs_embeds=emb,attention_mask=torch.ones(emb.shape[:2],device=emb.device,dtype=torch.long),position_ids=torch.arange(emb.shape[1],device=emb.device)[None],use_cache=False,return_dict=True)
  logits=z.logits[0,-1];assert torch.isfinite(logits).all()
  token=int(logits.argmax());del z
  if token==end:terminated=True;break
  tokens.append(token);layer=model.get_input_embeddings();n=layer(torch.tensor([[token]],device=layer.weight.device)).to(emb.device);emb=torch.cat([emb,n],dim=1)
 return [dict(text=tokenizer.decode(tokens,skip_special_tokens=False).strip(),token_ids=tokens,termination='im_end' if terminated else 'max_new_tokens')]
from molbridge_interns2.cached_generation import greedy_cached
ev.greedy_generate_from_embeds=greedy_cached
original_scores=ev._sequence_log_scores
ev._sequence_log_scores=lambda logits,labels:original_scores(logits,labels.to(logits.device))
class Subset:
 def __init__(self,data,i):self.data=data;self.i=i;self.records=[data.records[i]]
 def __len__(self):return 1
 def __getitem__(self,i):return self.data[self.i]

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--epochs',nargs='+',type=int,choices=[1,2,3],default=[1,2,3])
 args=parser.parse_args();epochs=tuple(args.epochs)
 if len(set(epochs))!=len(epochs):raise ValueError('duplicate epochs')
 OUT.mkdir(exist_ok=True)
 torch.set_num_threads(4);torch.manual_seed(42)
 policy=ROOT/'stages/stage2/selection/structure-language-adapter/interns2-five-task-v1/policy.json'
 for epoch in epochs:
  m=json.loads((RUN/f'epoch_{epoch:03d}.manifest.json').read_text())
  for key in ('checkpoint','adapter'):assert sha256(m[key+'_path'])==m[key+'_sha256']
  assert m['source']['selection_policy_sha256']==sha256(policy)
 data=load_structured_development_dataset(task_plan_manifest_path=TASK_MANIFEST,cache_manifest_path=ROOT/'stages/stage2/cache/structure-language-adapter-training/development/manifest.json')
 assert len(data)==20000
 modelroot=ROOT/'assets/models/Intern-S2-Preview';tok=load_tokenizer(modelroot)
 model=load_frozen_causal_lm(modelroot,device_map='balanced',max_memory={i:'38GiB' for i in range(torch.cuda.device_count())})
 device=model.get_input_embeddings().weight.device
 adapter=build_structured_molecular_adapter(output_dim=2048,mixer_depth=0,seed=42,input_dim=768,bottleneck_dim=2048).to(device=device,dtype=torch.bfloat16).eval()
 builder=build_structured_facts_input_builder(tokenizer=tok,token_embedding=model.get_input_embeddings())
 binding={'script_sha256':sha256(__file__),'task_manifest_sha256':sha256(TASK_MANIFEST),'policy_sha256':sha256(policy),'decoding':'single_record_official_hybrid_cache_last_logits', 'generation_source_sha256':sha256(Path(__file__).with_name('cached_generation.py')),'replay':'all_records','epochs':list(epochs)}
 bp=OUT/'campaign.json'
 if bp.exists():assert json.loads(bp.read_text())==binding
 else:publish(bp,binding)
 evidence=[]
 with torch.inference_mode():
  for epoch in epochs:
   adapter.load_state_dict(load_file(str(RUN/f'epoch_{epoch:03d}.safetensors'),device=str(device)),strict=True)
   folder=OUT/f'epoch_{epoch:03d}';folder.mkdir(exist_ok=True)
   path=folder/'records.jsonl';records=[]
   if path.exists():
    raw=path.read_bytes();lines=raw.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b'\n'):path.write_bytes(b''.join(lines[:-1]))
    records=[json.loads(s) for s in path.read_text().splitlines()]
    for i,r in enumerate(records):assert r['molecule_hash']==data.records[i]['molecule_hash']
   started=time.time();initial=len(records)
   with path.open('a',buffering=1) as handle:
    for i in range(initial,len(data)):
     subset=Subset(data,i)
     first=ev.generate_development_records(subset,adapter=adapter,model=model,input_builder=builder,batch_size=1)[0]
     replay=ev.generate_development_records(subset,adapter=adapter,model=model,input_builder=builder,batch_size=1)[0]
     assert first==replay,('non deterministic generation',epoch,i)
     sample=data[i];packet=adapter(sample.correct_tokens[None].to(device=device,dtype=torch.bfloat16))
     causal=builder.build(packet,questions=(sample.question,),answers=(sample.answer,),task_types=(sample.task_type,))
     z=model(inputs_embeds=causal.inputs_embeds,attention_mask=causal.attention_mask,position_ids=causal.position_ids,use_cache=False,return_dict=True)
     first['validation_language_loss']=-float(original_scores(z.logits,causal.labels.to(z.logits.device))[0]);del z
     assert math.isfinite(first['validation_language_loss'])
     handle.write(json.dumps(first,allow_nan=False)+'\n');records.append(first)
     if (i+1)%10==0:
      progress=dict(epoch=epoch,completed=i+1,total=20000,seconds_per_record=(time.time()-started)/(i+1-initial))
      publish(OUT/'progress.json',progress);print(json.dumps(progress),flush=True)
   metrics=compute_structured_generation_metrics(records,descriptor_training_standard_deviations={})
   metrics.pop('descriptor_macro_nmae',None)
   # Same frozen five-task macro as ChemDFM; descriptor is excluded.
   score=(metrics['binary_balanced_accuracy']+metrics['local_macro_f1']+metrics['count_exact_accuracy']+(metrics['caption_fact_precision']+metrics['caption_fact_recall'])/2+(metrics['preference_accuracy']+metrics['preference_auroc'])/2)/5
   metrics['validation_composite']=score
   result=dict(epoch=epoch,point_metrics=metrics,validation_composite=score,validation_language_loss=sum(x['validation_language_loss'] for x in records)/len(records),records_sha256=sha256(path),checkpoint_manifest_sha256=sha256(RUN/f'epoch_{epoch:03d}.manifest.json'),replay_passed=True)
   publish(folder/'evidence.json',result);evidence.append(result)
 winner=sorted(evidence,key=lambda x:(-x['validation_composite'],x['validation_language_loss'],x['epoch']))[0]
 publish(OUT/'checkpoint_selection.json',dict(status='fixed_checkpoint_evaluated' if len(epochs)==1 else 'selected',selected_epoch=winner['epoch'],selection_basis='user_specified_final_epoch' if len(epochs)==1 else 'development_macro_score',best_epoch_claimed=len(epochs)>1,metric_rule='main_adapter_five_task_macro_v2',epoch_results=evidence))
 registry=ROOT/'configs/language_alignment/model_variants.json'
 versions=json.loads(registry.read_text());versions['variants']['interns2_preview_35b'].update(status='trained_evaluated',evaluation_status='complete',evaluated_epochs=list(epochs),selection_status='user_fixed_final_epoch' if len(epochs)==1 else 'selected',selected_epoch=winner['epoch']);publish(registry,versions)
 print(json.dumps({'status':'evaluation_complete','selected_epoch':winner['epoch']}),flush=True)
if __name__=='__main__':main()

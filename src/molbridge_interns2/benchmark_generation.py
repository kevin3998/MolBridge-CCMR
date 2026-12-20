"""Matched baseline/cached end-to-end evaluation benchmark; no full evaluation."""
import time,json,collections,random
import torch
from safetensors.torch import load_file
from molbridge_interns2 import evaluate_five_task as e
from molbridge_interns2.cached_generation import greedy_cached
OUT=e.ROOT/'stages/stage2/artifacts/structure-language-adapter/interns2-five-task-v1/inference-benchmark'
OUT.mkdir(exist_ok=True)
def sync():
 for i in range(torch.cuda.device_count()):torch.cuda.synchronize(i)
@torch.inference_mode()
def evaluate(i,gen,data,adapter,model,builder):
 e.ev.greedy_generate_from_embeds=gen
 subset=e.Subset(data,i)
 a=e.ev.generate_development_records(subset,adapter=adapter,model=model,input_builder=builder,batch_size=1)[0]
 b=e.ev.generate_development_records(subset,adapter=adapter,model=model,input_builder=builder,batch_size=1)[0]
 assert a==b,('replay_mismatch',i)
 sample=data[i];device=next(adapter.parameters()).device
 packet=adapter(sample.correct_tokens[None].to(device=device,dtype=torch.bfloat16))
 c=builder.build(packet,questions=(sample.question,),answers=(sample.answer,),task_types=(sample.task_type,))
 z=model(inputs_embeds=c.inputs_embeds,attention_mask=c.attention_mask,position_ids=c.position_ids,use_cache=False,return_dict=True)
 loss=-float(e.original_scores(z.logits,c.labels.to(z.logits.device))[0]);return a,loss

def main():
 torch.set_num_threads(4);torch.manual_seed(42)
 data=e.load_structured_development_dataset(task_plan_manifest_path=e.TASK_MANIFEST,cache_manifest_path=e.ROOT/'stages/stage2/cache/structure-language-adapter-training/development/manifest.json')
 groups=collections.defaultdict(list)
 for i,r in enumerate(data.records):groups[r['assigned_task_type']].append(i)
 rng=random.Random(42);chosen={k:rng.sample(v,4) for k,v in sorted(groups.items())}
 e.publish(OUT/'design.json',dict(indices=chosen,counts={k:len(v) for k,v in groups.items()},checkpoint=e.sha256(e.RUN/'epoch_003.safetensors'),sample_count=20,scope='20 stratified pilot records; full evaluation includes replay and language loss'))
 tok=e.load_tokenizer(e.ROOT/'assets/models/Intern-S2-Preview')
 model=e.load_frozen_causal_lm(e.ROOT/'assets/models/Intern-S2-Preview',device_map='balanced',max_memory={i:'38GiB' for i in range(torch.cuda.device_count())})
 device=model.get_input_embeddings().weight.device
 adapter=e.build_structured_molecular_adapter(output_dim=2048,mixer_depth=0,seed=42,input_dim=768,bottleneck_dim=2048).to(device=device,dtype=torch.bfloat16).eval()
 adapter.load_state_dict(load_file(str(e.RUN/'epoch_003.safetensors'),device=str(device)))
 builder=e.build_structured_facts_input_builder(tokenizer=tok,token_embedding=model.get_input_embeddings())
 with torch.inference_mode():
  # Warm up both paths with a Binary record, excluding warmup from measurements.
  for gen in [e.greedy,greedy_cached]:evaluate(chosen['binary'][0],gen,data,adapter,model,builder)
  results=[]
  for task,ids in chosen.items():
   for j,i in enumerate(ids):
    values={};timing={}
    methods=[('baseline',e.greedy),('optimized',greedy_cached)]
    if j%2:methods.reverse()
    for name,gen in methods:
     sync();t=time.perf_counter();values[name]=evaluate(i,gen,data,adapter,model,builder);sync();timing[name]=time.perf_counter()-t
    a,la=values['baseline'];b,lb=values['optimized']
    row=dict(task=task,index=i,seconds=timing,token_equal=a['generation_token_ids']==b['generation_token_ids'],record_equal=a==b,loss_delta=abs(la-lb),baseline_output=a['raw_output'],optimized_output=b['raw_output'],tokens=len(a['generation_token_ids']))
    results.append(row);e.publish(OUT/'records.json',dict(records=results));print(json.dumps(row),flush=True)
  per={k:{m:sum(x['seconds'][m] for x in results if x['task']==k)/4 for m in ['baseline','optimized']} for k in chosen}
  totals={m:sum(len(groups[k])*per[k][m] for k in chosen) for m in ['baseline','optimized']}
  e.publish(OUT/'summary.json',dict(status='complete',records=20,all_token_equal=all(x['token_equal'] for x in results),all_record_equal=all(x['record_equal'] for x in results),per_task_seconds=per,estimated_epoch_hours={k:v/3600 for k,v in totals.items()},speedup=totals['baseline']/totals['optimized'],generation_source_sha256=e.sha256(e.Path(__file__).with_name('cached_generation.py'))))
if __name__=='__main__':main()

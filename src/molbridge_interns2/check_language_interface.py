"""Offline real-tokenizer and reduced official S2 architecture checks; no datasets."""
from pathlib import Path
from types import SimpleNamespace
import json
import torch
from transformers import AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from molbridge_interns2.language_alignment.model_loader import load_tokenizer, read_last_hidden, NON_THINKING_PREFIX
from molbridge_interns2.language_alignment.input_builder import ChatMLInputBuilder, build_preference_inputs
from molbridge_interns2.semantic_readout.contextual_counterfactual import Stage4InputBuilder, CausalReadoutInput, _read_last_hidden


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    root = Path(__file__).resolve().parents[2] / "assets/models/Intern-S2-Preview"
    tokenizer = load_tokenizer(root)
    def embedding(ids):
        return torch.sin(ids.float().unsqueeze(-1) + torch.arange(2048).to(ids.device)).float()
    soft = torch.randn(2,16,2048,requires_grad=True)
    builder = ChatMLInputBuilder(tokenizer=tokenizer, token_embedding=embedding)
    questions = ["Count oxygen atoms.", "Count nitrogen atoms in the supplied representation."]
    batch = builder.build(soft,questions=questions,answers=["2","0"],task_types=["count","count"])
    for row,(start,end) in enumerate(batch.molecular_spans):
        assert torch.equal(batch.inputs_embeds[row,start:end],soft[row])
        assert torch.all(batch.labels[row,start:end] == -100)
    prompts = builder.build_generation_prompts(soft,questions=questions)
    prefix,suffix,_ = builder._text_segments(questions[0],"")
    assert tokenizer.decode(suffix).endswith("assistant\n"+NON_THINKING_PREFIX)
    official = tokenizer.apply_chat_template([{"role":"system","content":builder.system_text},{"role":"user","content":"<|molbridge_packet|>\n"+questions[0]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    assert tokenizer.decode(prefix+suffix) == official.replace("<|molbridge_packet|>","")
    pair=build_preference_inputs(builder,soft,soft.flip(0),questions=questions,answers=["2","0"],task_types=["count","count"])
    assert torch.equal(pair.correct.labels,pair.corrupted.labels)

    c=AutoConfig.from_pretrained(root,local_files_only=True,trust_remote_code=True).text_config
    for k,v in dict(hidden_size=64,head_dim=16,num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=2,layer_types=["linear_attention","full_attention"],linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=16,linear_value_head_dim=16,num_experts=4,num_experts_per_tok=2,moe_intermediate_size=32,shared_expert_intermediate_size=32,vocab_size=128,mtp_num_hidden_layers=0).items(): setattr(c,k,v)
    c.rope_parameters=dict(rope_type="default",rope_theta=10000000,partial_rotary_factor=0.5,mrope_section=[1,1,2],mrope_interleaved=True)
    c._attn_implementation="eager"
    c._experts_implementation="eager"
    cls=get_class_from_dynamic_module("modeling_interns2_preview.InternS2PreviewTextModel",root,local_files_only=True)
    model=torch.nn.Module(); model.model=torch.nn.Module()
    model.model.language_model=cls(c); model.config=SimpleNamespace(text_config=c)
    model.requires_grad_(False); model.eval()
    hidden=read_last_hidden(model,inputs_embeds=prompts.inputs_embeds[:,:,:64],attention_mask=prompts.attention_mask,position_ids=prompts.position_ids)
    assert hidden.shape==(2,64) and torch.isfinite(hidden).all()
    hidden.square().sum().backward()
    assert soft.grad is not None and soft.grad.abs().sum()>0 and torch.isfinite(soft.grad).all()
    assert all(p.grad is None for p in model.parameters())

    stage4=Stage4InputBuilder(tokenizer=tokenizer,token_embedding=lambda ids: embedding(ids)[:,:64])
    causal=stage4._compose(prefix=torch.randn(3,64),reference=torch.randn(16,64),query_text="Prefer structural compatibility.",candidate_packet=None,view_payload={"test":"synthetic"})
    h=_read_last_hidden(model,causal)
    active=causal.attention_mask.bool()[0]
    compact=CausalReadoutInput(inputs_embeds=causal.inputs_embeds[:,active],attention_mask=torch.ones(1,int(active.sum()),dtype=torch.long),position_ids=causal.position_ids[:,active],readout_index=int(active.sum())-1,view_sha256=causal.view_sha256)
    assert torch.equal(h,_read_last_hidden(model,compact))
    noisy=causal.inputs_embeds.clone();noisy[:,~active]=torch.randn_like(noisy[:,~active])*100
    assert torch.equal(h,_read_last_hidden(model,CausalReadoutInput(noisy,causal.attention_mask,causal.position_ids,causal.readout_index,causal.view_sha256)))
    model.train()
    try: _read_last_hidden(model,causal)
    except RuntimeError: pass
    else: raise AssertionError("Training-mode model accepted")
    print(json.dumps({"status":"pass","tokenizer_length":len(tokenizer),"official_non_thinking_template_match":True,"molecular_spans_labels_preference":True,"reduced_official_architecture_hidden_shape":list(hidden.shape),"input_gradients":True,"frozen_weight_gradients":True,"masked_gap_invariance":True,"full_35b_weights_loaded":False}))


def gpu_smoke():
    from molbridge_interns2.language_alignment.model_loader import load_frozen_causal_lm
    root=Path(__file__).resolve().parents[2] / "assets/models/Intern-S2-Preview"
    torch.set_num_threads(4)
    tokenizer=load_tokenizer(root)
    model=load_frozen_causal_lm(root,max_memory={0:"42GiB",1:"42GiB","cpu":"0GiB"})
    embedding=model.get_input_embeddings()
    soft=torch.randn(1,16,2048,device=embedding.weight.device,dtype=embedding.weight.dtype)*0.01
    builder=ChatMLInputBuilder(tokenizer=tokenizer,token_embedding=embedding)
    batch=builder.build_generation_prompts(soft,questions=["Count oxygen atoms."])
    with torch.inference_mode():
        h=read_last_hidden(model,inputs_embeds=batch.inputs_embeds,attention_mask=batch.attention_mask,position_ids=batch.position_ids)
        h2=read_last_hidden(model,inputs_embeds=batch.inputs_embeds,attention_mask=batch.attention_mask,position_ids=batch.position_ids)
    assert h.shape==(1,2048) and torch.isfinite(h).all()
    assert torch.equal(h,h2)
    print(json.dumps({"status":"pass","full_35b_weights_loaded":True,"hidden_shape":list(h.shape),"finite":True,"repeat_exact":True,"frozen_eval":not model.training and all(not p.requires_grad for p in model.parameters()),"peak_allocated_bytes":[torch.cuda.max_memory_allocated(i) for i in range(2)]}),flush=True)


if __name__ == "__main__":
    import sys
    gpu_smoke() if "--gpu" in sys.argv else main()

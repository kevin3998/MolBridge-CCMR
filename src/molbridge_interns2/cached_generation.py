"""Padding-free greedy decoding using official hybrid recurrent/attention cache."""
import torch
import importlib
@torch.inference_mode()
def greedy_cached(model,prompts,*,tokenizer,max_new_tokens):
    if len(prompts.lengths)!=1 or not 0<max_new_tokens<=96:
        raise ValueError("single unpadded record and standard token cap required")
    length=prompts.lengths[0]
    if not bool(prompts.attention_mask[0,:length].all()):
        raise ValueError("masked gaps are not supported")
    emb=prompts.inputs_embeds[:,:length]
    positions=prompts.position_ids[:,:length]
    official = importlib.import_module(type(model).__module__).InternS2PreviewDynamicCache
    class CompatibleCache(official):
        def get_mask_sizes(self, query, layer_idx):
            count = query if isinstance(query, int) else query.shape[0]
            return count + self.get_seq_length(layer_idx), 0
    cache=CompatibleCache(model.config.text_config);tokens=[];terminated=False
    end=tokenizer.convert_tokens_to_ids('<|im_end|>')
    for step in range(max_new_tokens):
        out=model(inputs_embeds=emb,
            attention_mask=torch.ones((1,length+step),device=emb.device,dtype=torch.long),
            position_ids=positions,past_key_values=cache,
            cache_position=torch.arange(0,length,device=emb.device) if step==0 else torch.tensor([length+step-1],device=emb.device),
            use_cache=True,logits_to_keep=1,return_dict=True)
        cache=out.past_key_values
        if cache is None:raise RuntimeError("official hybrid cache missing")
        logits=out.logits[0,-1]
        if not bool(torch.isfinite(logits).all()):raise FloatingPointError("nonfinite logits")
        token=int(logits.argmax());del out
        if token==end:terminated=True;break
        tokens.append(token)
        layer=model.get_input_embeddings()
        emb=layer(torch.tensor([[token]],device=layer.weight.device))
        positions=prompts.position_ids[:,length-1:length]+step+1
    return [dict(text=tokenizer.decode(tokens,skip_special_tokens=False).strip(),token_ids=tokens,
                 termination='im_end' if terminated else 'max_new_tokens')]

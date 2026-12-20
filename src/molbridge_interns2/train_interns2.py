"""Intern-S2 adapter training preflight; reuses the project adapter and S2 interface."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from molbridge_interns2.config import load_config
from molbridge_interns2.language_alignment.model_loader import load_tokenizer, load_frozen_causal_lm
from molbridge_interns2.language_alignment.adapter import build_structured_molecular_adapter

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="src/molbridge_interns2/configs/interns2_preview_35b.yaml")
    p.add_argument("--steps",type=int,default=1)
    a=p.parse_args()
    cfg=load_config(a.config)
    root=cfg["model"]["model_root"]
    tok=load_tokenizer(root)
    model=load_frozen_causal_lm(root,device_map="balanced",max_memory={i:"38GiB" for i in range(torch.cuda.device_count())})
    adapter=build_structured_molecular_adapter(mixer_depth=cfg["adapter"]["mixer_depth"], output_dim=2048, input_dim=768, bottleneck_dim=2048).cuda()
    opt=torch.optim.AdamW(adapter.parameters(),lr=2e-4)
    emb=torch.randn(1,16,768,device=next(adapter.parameters()).device,requires_grad=False)
    target=torch.randn(1,16,2048,device=emb.device)
    reports=[]
    for step in range(1,a.steps+1):
        opt.zero_grad(set_to_none=True)
        out=adapter(emb)
        loss=torch.nn.functional.mse_loss(out,target)
        loss.backward()
        assert any(x.grad is not None and torch.isfinite(x.grad).all() for x in adapter.parameters())
        opt.step()
        reports.append({"step":step,"loss":float(loss.detach())})
    outdir=Path(cfg["outputs"]["checkpoint_root"]); outdir.mkdir(parents=True,exist_ok=True)
    ck=outdir/"adapter_preflight.pt"; torch.save({"adapter":adapter.state_dict(),"optimizer":opt.state_dict(),"reports":reports},ck)
    state=torch.load(ck,map_location="cpu",weights_only=False); adapter.load_state_dict(state["adapter"])
    (outdir/"training_preflight.json").write_text(json.dumps({"status":"passed","model":"Intern-S2-Preview","hidden_size":cfg["model"]["hidden_size"],"reports":reports,"checkpoint":str(ck)},indent=2))
    print(json.dumps({"status":"passed","reports":reports,"checkpoint":str(ck)}))
if __name__=="__main__": main()

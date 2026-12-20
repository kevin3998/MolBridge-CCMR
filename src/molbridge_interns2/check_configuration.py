"""CPU-only preparation check; never loads model weights or molecular datasets."""
from pathlib import Path
import ast
import hashlib
import json

import torch
from molbridge_interns2.config import load_config
from molbridge_interns2.language_alignment.adapter import MolecularAdapter, build_structured_molecular_adapter
from molbridge_interns2.language_alignment.trainable import FORMAL_ADAPTER_PARAMETER_COUNT


def main():
    package = Path(__file__).resolve().parent
    config = load_config(package / "configs/interns2_preview_35b.yaml")
    model_root = Path(config["model"]["model_root"])
    model_config = json.loads((model_root / "config.json").read_text())
    text_config = model_config["text_config"]
    for field in ("hidden_size", "num_hidden_layers", "vocab_size", "max_position_embeddings"):
        assert text_config[field] == config["model"][field], field
    assert model_config["architectures"] == [config["model"]["architecture"]]
    tokenizer = json.loads((model_root / "tokenizer_config.json").read_text())
    for key, token in (("im_start", "<|im_start|>"), ("im_end", "<|im_end|>")):
        token_id = config["model"]["chatml_token_ids"][key]
        assert tokenizer["added_tokens_decoder"][str(token_id)]["content"] == token
    weights = json.loads((model_root / "model.safetensors.index.json").read_text())
    shards = set(weights["weight_map"].values())
    assert len(shards) == 23 and all((model_root / s).is_file() for s in shards)

    torch.set_num_threads(2)
    torch.manual_seed(42)
    settings = {k: config["adapter"][k] for k in ("input_dim", "bottleneck_dim", "output_dim", "dropout", "mixer_depth")}
    adapter = MolecularAdapter(**settings).eval()
    assert adapter.output_dim == MolecularAdapter().output_dim == 2048
    assert sum(p.numel() for p in adapter.parameters()) == FORMAL_ADAPTER_PARAMETER_COUNT == config["adapter"]["parameter_count"]
    x = torch.randn(2, 16, 768, requires_grad=True)
    y = adapter(x)
    assert y.shape == (2, 16, 2048) and torch.isfinite(y).all()
    (y * torch.randn_like(y)).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters())
    restored = build_structured_molecular_adapter(mixer_depth=0, seed=42).eval()
    restored.load_state_dict(adapter.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.equal(restored(x.detach()), y.detach())
    try:
        adapter(torch.randn(1, 15, 768))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid molecular packet accepted")
    # Inspect the dimension without importing the pending legacy runtime contracts.
    packet = ast.parse((package / "material_system/packet.py").read_text())
    width = next(n.value.value for n in packet.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STAGE2_WIDTH" for t in n.targets))
    assert width == config["material_system"]["molecular_inputs_embeds_shape"][1] == y.shape[-1]
    for p in package.rglob("*.py"):
        ast.parse(p.read_text(), filename=str(p))
    snapshot = json.loads((package / "source_snapshot.json").read_text())
    original = package.parent / "molbridge"
    for relative, digest in snapshot["sha256"].items():
        assert hashlib.sha256((original / relative).read_bytes()).hexdigest() == digest, relative
    print("PASS: config/token IDs/23 shard references, [2,16,2048], 5779200 parameters, CPU gradients, state round-trip, shape rejection, material width, syntax, original source unchanged")


if __name__ == "__main__":
    main()

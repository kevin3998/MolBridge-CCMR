"""Load the project-local MolBridge Intern-S2 model and epoch 003 adapter."""

import json
import os
import sys
from datetime import datetime, timezone

import torch
import transformers
from safetensors.torch import load_file

from molbridge_interns2.language_alignment.adapter import build_structured_molecular_adapter
from molbridge_interns2.language_alignment.model_loader import load_frozen_causal_lm, load_tokenizer

from .packets import sha256


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def load_backend(root):
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose two Intern-S2 GPUs through CUDA_VISIBLE_DEVICES")
    model_dir = root / "assets/models"
    adapter_path = model_dir / "adapter/epoch_003.safetensors"
    sources = json.loads((root / "configs/frozen_backend.json").read_text())
    for record in sources.values():
        path = root / record["path"]
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Frozen backend fingerprint mismatch: {path}")
    tokenizer = load_tokenizer(model_dir / "Intern-S2-Preview")
    model = load_frozen_causal_lm(model_dir / "Intern-S2-Preview", device_map="balanced",
                                 max_memory=dict.fromkeys(range(2), "38GiB"))
    if set(map(str, model.hf_device_map.values())) - {"0", "1", "cuda:0", "cuda:1"}:
        raise RuntimeError("Unexpected backend offload")
    device = model.get_input_embeddings().weight.device
    adapter = build_structured_molecular_adapter(output_dim=2048, mixer_depth=0, seed=42,
                                                 input_dim=768, bottleneck_dim=2048)
    adapter = adapter.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    adapter.load_state_dict(load_file(str(adapter_path), device=str(device)), strict=True)
    return model, model.model.language_model, adapter, tokenizer, sources


def runtime_output(root, model, stage_started, load_seconds):
    for index in range(2):
        torch.cuda.synchronize(index)
    return {"started_at": stage_started, "finished_at": now(), "pid": os.getpid(),
            "python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "model_load_seconds": load_seconds,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "attention_implementation": model.config.text_config._attn_implementation,
            "device_map": {key: str(val) for key, val in model.hf_device_map.items()},
            "gpu": [{"name": torch.cuda.get_device_name(index),
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
                     "peak_reserved_bytes": torch.cuda.max_memory_reserved(index)} for index in range(2)]}

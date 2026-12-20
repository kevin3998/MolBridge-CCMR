"""Local S2 loading and text-only hidden readout; no generation in Stage 4."""
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from .trainable import freeze_causal_backend

NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"


def load_tokenizer(model_root: str | Path):
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(model_root).resolve()), local_files_only=True,
        trust_remote_code=True, padding_side="right",
    )
    for token, expected in (("<|im_start|>", 248045), ("<|im_end|>", 248046)):
        if tokenizer.convert_tokens_to_ids(token) != expected:
            raise ValueError(f"S2 tokenizer mismatch: {token}")
    if tokenizer.pad_token_id != 248044:
        raise ValueError("S2 padding token mismatch")
    return tokenizer


def load_frozen_causal_lm(model_root: str | Path, *, device_map="auto",
                          max_memory=None, model_loader=None) -> torch.nn.Module:
    # The published AutoModelForCausalLM class has no forward implementation.
    loader = model_loader or AutoModelForImageTextToText.from_pretrained
    model, info = loader(
        str(Path(model_root).resolve()), local_files_only=True,
        trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="eager", device_map=device_map,
        max_memory=max_memory, output_loading_info=True,
        experts_implementation="eager",
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Incomplete S2 weight loading: {info}")
    text = model.config.text_config
    if model.config.model_type != "intern_s2_preview" or text.hidden_size != 2048 or text.attention_dropout != 0:
        raise ValueError("Unexpected S2 model configuration")
    text.use_cache = False
    model.config.use_cache = False
    model.eval()
    return freeze_causal_backend(model)


def read_last_hidden(model, *, inputs_embeds, attention_mask, position_ids):
    """Read final normalized language states, preserving input gradients.

    Compact masked slots before recurrent/conv layers; preserve active position
    IDs. Process rows separately so padding cannot change recurrent state.
    Stage 4 callers supply inference_mode.
    """
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("S2 readout requires a frozen eval-mode model")
    shape = inputs_embeds.shape
    if len(shape) != 3 or shape[0] == 0 or shape[1] == 0 or shape[2] != model.config.text_config.hidden_size:
        raise ValueError("Invalid S2 embedding shape")
    if attention_mask.shape != shape[:2] or position_ids.shape != shape[:2]:
        raise ValueError("Mask/position shape mismatch")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("Mask must be binary")
    if position_ids.dtype != torch.long or not torch.isfinite(inputs_embeds).all():
        raise ValueError("Invalid positions or non-finite embeddings")
    language_model = model.model.language_model
    selected = []
    for row in range(shape[0]):
        active = attention_mask[row].bool()
        if not active.any():
            raise ValueError("Empty readout row")
        positions = position_ids[row, active]
        if positions[0] < 0 or torch.any(positions[1:] <= positions[:-1]):
            raise ValueError("Active positions must strictly increase")
        if positions[-1] >= model.config.text_config.max_position_embeddings:
            raise ValueError("Position exceeds S2 context")
        compact = inputs_embeds[row:row+1, active]
        output = language_model(
            inputs_embeds=compact,
            attention_mask=torch.ones(compact.shape[:2], dtype=torch.long, device=compact.device),
            position_ids=positions.unsqueeze(0), use_cache=False,
            output_hidden_states=True, return_dict=True,
        )
        final = output.last_hidden_state
        if final.shape != compact.shape or not torch.isfinite(final).all():
            raise ValueError("Invalid language hidden states")
        selected.append(final[0, -1].float())
    return torch.stack(selected)

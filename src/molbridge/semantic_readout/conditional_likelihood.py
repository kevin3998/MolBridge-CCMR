"""Teacher-forced conditional log-likelihood utilities for frozen causal LMs."""
from __future__ import annotations

import torch


def continuation_mean_logprob(model, tokenizer, token_embedding, prompts, continuation_text):
    """Return mean log P(continuation | prompt) per sample.

    Each prompt is ``(inputs_embeds, attention_mask)``.  Prompt tokens are
    excluded; logits at prompt_length - 1 predict the first continuation token.
    """
    ids = [tokenizer.encode(continuation_text, add_special_tokens=False) for _ in prompts]
    if any(not value for value in ids):
        raise ValueError("continuation tokenization is empty")
    prompt_lengths = [int(prompt.shape[0]) for prompt, _ in prompts]
    max_length = max(p + len(y) for p, y in zip(prompt_lengths, ids))
    width = prompts[0][0].shape[1]
    device = prompts[0][0].device
    model_dtype = getattr(token_embedding, "weight", prompts[0][0]).dtype
    inputs = prompts[0][0].to(model_dtype).new_zeros((len(prompts), max_length, width))
    attention = torch.zeros((len(prompts), max_length), dtype=torch.long, device=device)
    positions = torch.arange(max_length, device=device).expand(len(prompts), -1).clone()
    for i, ((prompt, prompt_mask), target_ids) in enumerate(zip(prompts, ids)):
        n = prompt.shape[0]
        inputs[i, :n] = prompt.to(model_dtype)
        attention[i, :n] = prompt_mask
        continuation = token_embedding(torch.tensor(target_ids, dtype=torch.long, device=device))
        inputs[i, n:n + len(target_ids)] = continuation.to(model_dtype)
        attention[i, n:n + len(target_ids)] = 1
    hidden = model.model(inputs_embeds=inputs, attention_mask=attention, position_ids=positions, use_cache=False, return_dict=True).last_hidden_state
    output = []
    for i, target_ids in enumerate(ids):
        start = prompt_lengths[i] - 1
        logits = model.lm_head(hidden[i, start:start + len(target_ids)]).float()
        token_logp = torch.log_softmax(logits, dim=-1).gather(-1, torch.tensor(target_ids, dtype=torch.long, device=device).unsqueeze(-1)).squeeze(-1)
        if not torch.isfinite(token_logp).all():
            raise FloatingPointError("non-finite continuation log probability")
        output.append(token_logp.mean())
    return torch.stack(output).float().cpu()

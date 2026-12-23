"""Construct a frozen-LLM target covector at the fixed-space origin."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .backend import load_backend, now, runtime_output, write_json
from .fixed_space import load_space
from .packets import sha256
from .prompts import compiled_inputs
from .wording_consensus import equal_weight_mean

from .scoring import FORMAT, sha256_bytes
# Preserve the historical import path for single-coordinate replay.
from .scoring import load_query as load_query, score_packets as score_packets


class FrozenTarget:
    def __init__(self, root):
        torch.set_num_threads(2)
        torch.manual_seed(20261208)
        self.started = now()
        tick = time.monotonic()
        self.model, self.body, self.adapter, self.tokenizer, self.sources = load_backend(root)
        self.model.requires_grad_(False)
        self.adapter.requires_grad_(False)
        self.load_seconds = time.monotonic() - tick

    def _condition(self, origin, prompt, *, dual=False):
        embed = self.model.get_input_embeddings()
        head = self.model.get_output_embeddings()
        device = embed.weight.device
        adapter_dtype = next(self.adapter.parameters()).dtype
        prefix_ids, suffix_ids, choices = prompt
        prefix = embed(torch.tensor(prefix_ids, device=device))
        suffix = embed(torch.tensor(suffix_ids, device=device))
        positive, negative = choices
        input_packet = torch.tensor(origin, device=device, dtype=torch.float32).unsqueeze(0)
        input_packet.requires_grad_(True)
        adapted = self.adapter(input_packet.to(device=device, dtype=adapter_dtype))[0]
        molecular = adapted.to(dtype=embed.weight.dtype)
        inputs = torch.cat((prefix, molecular, suffix), dim=0)[None]
        length = inputs.shape[1]
        hidden = self.body(
            inputs_embeds=inputs,
            attention_mask=torch.ones((1, length), dtype=torch.long, device=device),
            position_ids=torch.arange(length, device=device)[None],
            use_cache=False,
            return_dict=True,
        ).last_hidden_state[0, -1]
        logits = head(hidden.to(device=head.weight.device)).float()
        margin = logits[positive] - logits[negative]
        if dual:
            gx, gz = torch.autograd.grad(margin, (input_packet, adapted))
            if not all(torch.isfinite(t).all() for t in (margin, gx, gz)):
                raise RuntimeError("Nonfinite dual-coordinate derivative")
            return (margin.detach().float().item(), gx[0].float().cpu().numpy(),
                    gz.float().cpu().numpy())
        gradient = torch.autograd.grad(margin, input_packet, retain_graph=False)[0][0]
        if not torch.isfinite(margin) or not torch.isfinite(gradient).all():
            raise RuntimeError("The scene target produced a nonfinite margin or gradient")
        return margin.detach().float().item(), gradient.detach().float().cpu().numpy()

    @torch.inference_mode()
    def score_exact(self, packets, scenario):
        embed = self.model.get_input_embeddings()
        head = self.model.get_output_embeddings()
        device = embed.weight.device
        adapter_dtype = next(self.adapter.parameters()).dtype
        wordings = scenario["paraphrases"]
        result = np.empty((len(packets), len(wordings)), dtype=np.float64)
        for row, packet in enumerate(packets):
            for wording_index, wording in enumerate(wordings):
                plans = compiled_inputs(self.tokenizer, {
                    "context": wording["context"], "objective": scenario["objective"]})
                margins = []
                for prefix_ids, suffix_ids, (positive, negative) in plans:
                    prefix = embed(torch.tensor(prefix_ids, device=device))
                    suffix = embed(torch.tensor(suffix_ids, device=device))
                    molecule = self.adapter(torch.from_numpy(packet).unsqueeze(0).to(
                        device=device, dtype=adapter_dtype))[0].to(dtype=embed.weight.dtype)
                    inputs = torch.cat((prefix, molecule, suffix), dim=0)[None]
                    length = inputs.shape[1]
                    hidden = self.body(
                        inputs_embeds=inputs,
                        attention_mask=torch.ones((1, length), dtype=torch.long, device=device),
                        position_ids=torch.arange(length, device=device)[None],
                        use_cache=False, return_dict=True,
                    ).last_hidden_state[0, -1]
                    logits = head(hidden.to(device=head.weight.device)).float()
                    margins.append((logits[positive] - logits[negative]).item())
                result[row, wording_index] = np.mean(margins)
            print(f"Exact scene scores {row + 1}/{len(packets)}", flush=True)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite exact scene score")
        return result

    def construct(self, origin, scenario, *, retain_orders=False, dual=False):
        objective = scenario.get("objective")
        wordings = scenario.get("paraphrases")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("A fixed scientific objective is required")
        if not isinstance(wordings, list) or not wordings:
            raise ValueError("Provide the registered paraphrase consensus set")
        ids = [item.get("id") for item in wordings]
        if any(not isinstance(item, str) or not item.strip() for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("Paraphrase IDs must be unique nonempty strings")

        compiled = []
        for wording in wordings:
            prompt_spec = {"context": wording.get("context"), "objective": objective}
            plans = compiled_inputs(self.tokenizer, prompt_spec)
            if len({tuple(plan[0]) for plan in plans}) != 1:
                raise ValueError(f"Answer-order prompt prefixes differ for {wording['id']}")
            compiled.append(plans)

        spans = [[[len(left), len(left) + 16, len(left) + 16 + len(right)]
                  for left, right, _ in plans] for plans in compiled]
        position_shapes = {tuple(tuple(entry) for entry in pair) for pair in spans}
        if len(position_shapes) != 1:
            raise ValueError("Registered paraphrases must use matched token positions")
        token_sequences = [[tuple(plan[0] + plan[1]) for plan in plans] for plans in compiled]
        if len({tuple(item) for pair in token_sequences for item in pair}) != 2 * len(wordings):
            raise ValueError("Every registered wording must have a unique token sequence")

        adapted_orders = []
        order_gradients, order_margins = [], []
        gradients = []
        margins = []
        for wording_index, plans in enumerate(compiled):
            wording_gradients = []
            wording_margins = []
            for plan in plans:
                with torch.enable_grad():
                    if dual:
                        margin, gradient, gz = self._condition(origin, plan, dual=True)
                        adapted_orders.append(gz)
                    else:
                        margin, gradient = self._condition(origin, plan)
                wording_margins.append(margin)
                wording_gradients.append(gradient)
            if retain_orders or dual:
                order_gradients.append(wording_gradients)
                order_margins.append(wording_margins)
            gradients.append(equal_weight_mean(wording_gradients))
            margins.append(float(equal_weight_mean(wording_margins)))
            print(f"Target gradients {wording_index + 1}/{len(compiled)} paraphrases", flush=True)

        gradient = equal_weight_mean(gradients).astype(np.float32)
        mean_score = float(equal_weight_mean(margins))
        if not np.isfinite(gradient).all() or np.linalg.norm(gradient) == 0:
            raise RuntimeError("The scene target covector is invalid")
        return {
            **({"adapted_orders": np.stack(adapted_orders).reshape(len(ids), 2, 16, 2048)}
               if dual else {}),
            **({"orders": (np.stack(order_gradients), np.stack(order_margins))}
               if retain_orders or dual else {}),
            "origin": origin.copy(),
            "gradient": gradient,
            "intercept": mean_score,
            "paraphrase_margins": np.asarray(margins, dtype=np.float64),
            "wording_ids": ids,
            "prompt_spans_by_wording_and_order": spans,
            "mean_wording_prompt_tokens": [len(seq[0]) for seq in token_sequences],
            "wording_token_sha256": [
                sha256_bytes(np.asarray(seq, dtype=np.int64).tobytes()) for seq in token_sequences
            ],
        }


def save_query(path, query, scenario, space_meta, sources):
    origin_sha256 = sha256_bytes(query["origin"].tobytes())
    metadata = {
        "format": FORMAT,
        "scenario": scenario,
        "space_sha256": space_meta["space_sha256"],
        "space_molecule_count": space_meta["molecule_count"],
        "sources": sources,
        "construction": "First-order Taylor score of the frozen-LLM averaged suitability margin at the fixed full-space Stage 1 centroid",
        "formula": "mean_margin + sum(gradient * (packet - fixed_space_centroid))",
        "gradient_norm_l2": float(np.linalg.norm(query["gradient"].astype(np.float64))),
        "gradient_rms_per_coordinate": float(np.sqrt(np.mean(query["gradient"].astype(np.float64) ** 2))),
        "origin_centered_scoring": True,
        "origin_sha256": origin_sha256,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, origin=query["origin"], gradient=query["gradient"],
                            intercept=np.asarray(query["intercept"], dtype=np.float64),
                            metadata=json.dumps(metadata, ensure_ascii=False),
                            paraphrase_margins=query["paraphrase_margins"],
                            wording_ids=np.asarray(query["wording_ids"], dtype="U"),
                            prompt_spans=np.asarray(query["prompt_spans_by_wording_and_order"], dtype=np.int64),
                            wording_token_sha256=np.asarray(query["wording_token_sha256"], dtype="U"))
    temporary.replace(path)
    write_json(path.with_suffix(".json"), metadata)


def build_query(root, space_path, scenario_path, output):
    origin, space_meta = load_space(space_path)
    scenario = json.loads(scenario_path.read_text())
    target = FrozenTarget(root.resolve())
    query = target.construct(origin, scenario)
    save_query(output, query, scenario, space_meta, target.sources)
    write_json(output.with_name(output.stem + "-runtime.json"), {
        "space_file_sha256": sha256(space_path),
        "scenario_file_sha256": sha256(scenario_path),
        "model_load_seconds": target.load_seconds,
        "wording_count": len(query["wording_ids"]),
        "forward_count": len(query["wording_ids"]) * 2,
        "runtime": runtime_output(root.resolve(), target.model, target.started, target.load_seconds),
    })
    return query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--space", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_query(args.root, args.space, args.scenario, args.output)


if __name__ == "__main__":
    main()

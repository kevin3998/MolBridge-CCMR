"""Measure retrieval agreement for disjoint sets of objective wordings."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

from .fixed_space import load_space
from .packets import library_packets, matrix, sha256
from .scoring import score_packets


def extract(args):
    from .gradient_query import FrozenTarget
    scenario = json.loads(args.scenario.read_text())
    if len(scenario["paraphrases"]) != 32:
        raise ValueError("The disjoint-split protocol needs exactly 32 wordings")
    center, space = load_space(args.space)
    query = FrozenTarget(args.root.resolve()).construct(center, scenario, retain_orders=True)
    gradients, margins = query["orders"]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, gradients=gradients, margins=margins,
                        ids=query["wording_ids"], space_sha256=space["space_sha256"],
                        scenario_sha256=sha256(args.scenario))


def overlap_metrics(scores_a, scores_b, ids, top_k):
    ranked_a = rankdata(scores_a)
    ranked_b = rankdata(scores_b)
    order_a = np.lexsort((ids, -scores_a))
    order_b = np.lexsort((ids, -scores_b))
    out = {"spearman": float(np.corrcoef(ranked_a, ranked_b)[0, 1]),
           "kendall_tau_b": float(kendalltau(scores_a, scores_b, variant="b").statistic)}
    out.update({f"top_{k}": len(set(order_a[:k]).intersection(order_b[:k])) / k for k in top_k})
    return out


def summarize(records):
    return {metric: dict(zip(("p05", "median", "p95"), np.quantile(
        [row[metric] for row in records], [.05, .5, .95]).tolist()))
            for metric in records[0]}


def analyze(args):
    config = json.loads(args.protocol.read_text())
    center, space = load_space(args.space)
    with np.load(args.gradients, allow_pickle=False) as bank:
        gradients, margins = bank["gradients"], bank["margins"]
        if (bank["space_sha256"].item() != space["space_sha256"]
                or space["packet_manifest_sha256"] != sha256(args.manifest)
                or space["universe_sha256"] != sha256(args.universe)):
            raise ValueError("Molecular space mismatch")
        if (gradients.shape != (32, 2, 16, 768) or margins.shape != (32, 2)
                or len(set(bank["ids"].tolist())) != 32
                or not np.isfinite(gradients).all() or not np.isfinite(margins).all()):
            raise ValueError("Expected 32 distinct wordings and two answer orders")
    if max(config["top_k"]) > space["molecule_count"]:
        raise ValueError("Shortlist exceeds library size")
    per_wording = gradients.mean(axis=1, dtype=np.float64)
    per_margin = margins.mean(axis=1, dtype=np.float64)
    rng = np.random.default_rng(config["seed"])
    perm = np.stack([rng.permutation(32) for _ in range(config["random_partitions"])])
    fixed = np.arange(32)[None]
    partitions = np.concatenate((fixed, perm))
    sizes = config["sizes"]

    # Keep the original order-averaged FP64 mean and cast only the consensus to FP32.
    groups = [(pair[:k], pair[16:16+k]) for k in sizes for pair in partitions]
    combined = np.asarray([[per_wording[group].mean(axis=0) for group in pair]
                           for pair in groups], dtype=np.float32)
    intercepts = np.asarray([[per_margin[group].mean() for group in pair] for pair in groups])
    columns = combined.reshape(-1, center.size).T.astype(np.float64, order="F")
    norm = np.linalg.norm(columns, axis=0).reshape(-1, 2)
    if np.any(norm == 0):
        raise ValueError("Zero consensus gradient")
    vectors = combined.reshape(len(groups), 2, -1).astype(np.float64)
    cosines = np.einsum("ij,ij->i", vectors[:, 0], vectors[:, 1]) / np.prod(norm, axis=1)

    fixed_k16 = sizes.index(16) * len(partitions)
    candidates = space["molecule_count"]
    scores = np.empty((candidates, columns.shape[1]), dtype=np.float64, order="F")
    ids = np.empty(candidates, dtype="U64")
    offset = 0
    max_score_check = 0.0
    # Evaluate the same centered dot products as score_packets, batching scenarios as columns.
    for rows, packets in library_packets(args.manifest, args.universe):
        end = offset + len(rows)
        centered = matrix(packets).astype(np.float64) - center.ravel()
        scores[offset:end] = centered @ columns + intercepts.ravel()
        ids[offset:end] = [row["molecule_hash"] for row in rows]
        if offset == 0:
            for index in (0, fixed_k16, len(groups) - 1):
                for side in range(2):
                    reference = score_packets({"origin": center, "gradient": combined[index, side],
                                               "intercept": intercepts[index, side]}, packets)
                    error = np.max(np.abs(reference - scores[offset:end, index * 2 + side]))
                    max_score_check = max(max_score_check, float(error))
        offset = end
    if offset != candidates or len(set(ids)) != candidates or not np.isfinite(scores).all() or max_score_check > 1e-12:
        raise ValueError("Candidate coverage or production-score check failed")
    records = {}
    for k_index, size in enumerate(sizes):
        metrics = []
        for trial in range(len(partitions)):
            index = k_index * len(partitions) + trial
            stats = overlap_metrics(scores[:, index * 2], scores[:, index * 2 + 1], ids, config["top_k"])
            metrics.append({"query_cosine": float(cosines[index]), **stats})
        records[str(size)] = metrics
        print(f"K={size} metrics computed", flush=True)

    random = {size: summarize(rows[1:]) for size, rows in records.items()}
    gains = {}
    for small, large in zip(sizes, sizes[1:]):
        before, after = records[str(small)][1:], records[str(large)][1:]
        gains[f"{small}_to_{large}"] = summarize([
            {metric: y[metric] - x[metric] for metric in x} for x, y in zip(before, after)])
    k1, k16 = records["1"][1:], records["16"][1:]
    total_gain = summarize([{metric: y[metric] - x[metric] for metric in x} for x, y in zip(k1, k16)])
    tolerances = config["late_gain_tolerances"]
    plateau = all(gains[step][metric]["median"] <= tolerance
                  for step in ("4_to_8", "8_to_16") for metric, tolerance in tolerances.items())
    result = dict(random=random, paired_gains=gains, total_gain=total_gain, plateau=plateau,
                  fixed={k: rows[0] for k, rows in records.items()},
                  space_sha256=space["space_sha256"], protocol_sha256=sha256(args.protocol),
                  gradients_sha256=sha256(args.gradients))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    for func, params in [(extract, ("root", "space", "scenario", "output")),
                         (analyze, ("gradients", "space", "protocol", "manifest", "universe", "output"))]:
        command = actions.add_parser(func.__name__)
        command.set_defaults(func=func)
        for name in params:
            command.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.func(args)

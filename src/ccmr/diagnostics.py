"""Post-hoc projections and disjoint wording splits. Never used to select candidates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .dual import consensus, read_orders, standardize
from .library import Library, ordering
from .packets import sha256


def decompose(values, properties):
    """Regress on the five predicted endpoints and their quadratic terms."""
    p = np.column_stack([standardize(v) for v in properties.T])
    terms = [p[:, i] * p[:, j] for i in range(p.shape[1]) for j in range(i + 1)]
    design = np.column_stack([np.ones(len(p)), p, *terms])
    beta, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    projection = design @ beta
    return projection, values - projection


def projection_report(library, run, out):
    info = json.loads((run / "run.json").read_text())
    ranking = run / "ranking.csv"
    if (info["mode"] != "dual" or info["space"] != library.space
            or info["ranking_sha256"] != sha256(ranking)):
        raise ValueError("Expected a verified pure dual run")
    with ranking.open() as f:
        rows = list(csv.DictReader(f))
    v = {int(r["pubchem_cid"]): float(r["score"]) for r in rows}
    if len(rows) != len(library.cid) or set(v) != set(library.cid):
        raise ValueError("Projection requires the whole library (--top 0)")
    scores = np.array([v[c] for c in library.cid])
    fit, residual = decompose(scores, library.field.mu)
    with (out / "projection.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pubchem_cid", "score", "quadratic_fit", "residual"])
        w.writerows(zip(library.cid, scores, fit, residual))
    return dict(fraction_explained=float(1 - np.var(residual) / np.var(scores)),
                max_reconstruction_error=float(np.abs(fit + residual - scores).max()),
                input_ranking=info["ranking_sha256"])


def split_report(library, bank, out, root):
    folder = root / "scenarios/ncm811_li_high_voltage"
    protocol = json.loads((folder / "sensitivity/gradient_wordings_protocol.json").read_text())
    scene = json.loads((folder / "definition/ncm811_wordings_k32.json").read_text())
    x, z = read_orders(bank, scene, library.space, library.backend)
    if len(x) != 32:
        raise ValueError("Expected 32 distinct descriptions")
    rng = np.random.default_rng(protocol["seed"])
    permutations = [np.arange(32)] + [
        rng.permutation(32) for _ in range(protocol["random_partitions"])]
    # Cache each distinct subset once. Only library projections are vectorized.
    pairs = [(k, i, tuple(p[:k]), tuple(p[16:16+k]))
             for k in (1, 16) for i, p in enumerate(permutations)]
    groups = list(dict.fromkeys(g for _, _, a, b in pairs for g in (a, b)))
    X, Z = library.matrices()

    def project(matrix, orders):
        gradients = np.stack([consensus(orders[list(group)]) for group in groups])
        return matrix @ gradients.T

    raw, adapted = project(X, x), project(Z, z)
    top = {}
    for j, group in enumerate(groups):
        score = standardize(raw[:, j]) + standardize(adapted[:, j])
        top[group] = library.cid[ordering(library.cid, score)[:100]]
    result = {}
    with (out / "splits.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["K", "split_0_is_fixed", "shared100", "first_a", "first_b"])
        for k, i, a, b in pairs:
            common = len(set(top[a]) & set(top[b]))
            w.writerow([k, i, common, top[a][0], top[b][0]])
            if i:
                result.setdefault(k, []).append(common)
    return dict(median_overlap100={k: float(np.median(t)) for k, t in result.items()},
                protocol_seed=protocol["seed"], random_pairs=protocol["random_partitions"],
                bank=sha256(bank))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed full-library dual run")
    parser.add_argument("--bank", type=Path, help="32-wording bank for the split check")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run and not args.bank:
        parser.error("Supply --run, --bank or both")
    args.output.mkdir(parents=True)
    root = Path.cwd()
    library = Library(root)
    report = {}
    if args.run:
        report["projection"] = projection_report(library, args.run, args.output)
    if args.bank:
        report["splits"] = split_report(library, args.bank, args.output, root)
    data = json.dumps(report, indent=2) + "\n"
    (args.output / "diagnostics.json").write_text(data)
    print(data)


if __name__ == "__main__":
    main()

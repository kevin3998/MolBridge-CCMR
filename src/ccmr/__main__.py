"""Run dual-coordinate CCMR, explicit response probabilities or a mixed query."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .dual import DEFAULT_SCENE, consensus, extract, read_orders, score
from .interpret import validate_request
from .library import Library, ordering
from .packets import sha256
from .properties import mixed_score


def scenario(root, request, override, *, neutral=False):
    config = json.loads((root / "configs/ccmr_goals.json").read_text())
    goal = request["goal"]
    if override or (not neutral and goal == config["goals"]["C"]):
        scene = json.loads((override or root / DEFAULT_SCENE).read_text())
        scene["objective"] = goal
        return scene
    return dict(objective=goal, paraphrases=[
        dict(id=f"N{i:02}", context=c) for i, c in enumerate(config["contexts"], 1)])


def rank(library, scene, bank, code):
    columns = {}
    thresholds = {}
    if scene:
        x, z = read_orders(bank, scene, library.space, library.backend)
        a, b, dual = score(*library.matrices(), consensus(x), consensus(z))
        columns.update(packet=a, adapted=b, dual=dual)
        value = dual
    if code:
        joint, product, thresholds = library.field.query(code)
        columns.update(joint=joint, independent=product)
        value = mixed_score(dual, joint) if scene else joint
    return ordering(library.cid, value), value, columns, thresholds


def write_ranking(dest, library, selection, value, columns):
    with dest.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "pubchem_cid", "canonical_smiles", "score", "molecule_id", *columns])
        for n, j in enumerate(selection, 1):
            writer.writerow([n, library.cid[j], library.smiles[j], value[j], library.ids[j],
                             *(v[j] for v in columns.values())])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--text", help="Natural-language request parsed by local Qwen")
    source.add_argument("--request", type=Path, help="Saved JSON with goal and code")
    source.add_argument("--objective", help="Direct functional objective, without parsing")
    p.add_argument("--constraints", type=json.loads, help='Explicit JSON, e.g. {"I":[1,null]}')
    background = p.add_mutually_exclusive_group()
    background.add_argument("--scenario", type=Path, help="Override the context set. Alone, use its own goal.")
    background.add_argument("--neutral", action="store_true",
                            help="Use common cell descriptions for comparisons across objectives")
    p.add_argument("--bank", type=Path, help="Re-use matching dual derivatives, without Intern-S2")
    p.add_argument("--verify-index", action="store_true", help="Also hash the two large matrices")
    p.add_argument("--top", type=int, default=100, help="0 exports the entire fixed library")
    p.add_argument("--output", type=Path, required=True, help="New directory, never overwritten")
    args = p.parse_args()
    if args.top < 0 or args.output.exists():
        p.error("Select a nonnegative depth and a new output directory")
    if args.constraints is not None and (args.request or args.text is not None or not args.constraints):
        p.error("Use nonempty --constraints alone or with --objective")
    root = Path.cwd()
    out = args.output
    out.mkdir(parents=True)
    start = time.monotonic()
    if args.text is not None:
        subprocess.run([sys.executable, "-m", "ccmr.interpret", "--text", args.text,
                        "--output", str(out / "parsed.json")], check=True)
        request = json.loads((out / "parsed.json").read_text())
    elif args.request:
        request = json.loads(args.request.read_text())
    else:
        goal = args.objective
        if goal is None and not args.constraints:
            goal = json.loads((args.scenario or DEFAULT_SCENE).read_text())["objective"]
        request = dict(goal=goal, code=args.constraints or {})
    validate_request(request)
    code = request["code"]
    if request["goal"] is None and (args.scenario or args.neutral or args.bank):
        p.error("Explicit properties alone do not use a scenario or gradient bank")
    scene = scenario(root, request, args.scenario, neutral=args.neutral) if request["goal"] else None
    if scene and code:
        mode = "mixed-exploratory"
    else:
        mode = "dual" if scene else "properties"
    library = Library(root, check_large=args.verify_index)
    bank = None
    extraction = None
    if scene:
        bank = args.bank or out / "gradients.npz"
        if not args.bank:
            extract(root, scene, bank)
        with np.load(bank, allow_pickle=False) as saved:
            meta = json.loads(saved["metadata"].item())
            extraction = {key: meta.get(key) for key in ("format", "causal_conv1d", "runtime", "seconds")}
            extraction["wording_count"] = len(meta["scene"]["paraphrases"])
    tick = time.monotonic()
    ix, value, columns, thresholds = rank(library, scene, bank, code)
    rank_seconds = time.monotonic() - tick
    selected = ix[:args.top or len(ix)]
    write_ranking(out / "ranking.csv", library, selected, value, columns)
    report = dict(method="ccmr-round1-v1", mode=mode, request=request, scene=scene,
                  space=library.space, backend=library.backend, thresholds=thresholds,
                  index_manifest=sha256(root / "configs/ccmr_v2.sha256"),
                  bank_sha256=sha256(bank) if bank else None, replay=bool(args.bank),
                  extraction=extraction, parser_settings=sha256(root / "configs/ccmr_goals.json"),
                  tie_break="ascending PubChem CID", candidates=len(ix), exported=len(selected),
                  ranking_sha256=sha256(out / "ranking.csv"), rank_seconds=rank_seconds,
                  wall_seconds=time.monotonic() - start)
    if "F" in code:
        report["caution"] = "FSI affinity uses the GFN2 proxy. Its ordering is method-sensitive."
    (out / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{mode}: {len(selected)}/{len(ix)} rows. See {out / 'run.json'}")


if __name__ == "__main__":
    main()

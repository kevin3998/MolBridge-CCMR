from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def load_reference_ids(reference_jsonl: str | Path) -> List[str]:
    ids = []
    path = Path(reference_jsonl)
    if not path.exists():
        return ids
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            molecule_id = row.get("molecule_id") or row.get("candidate_id") or row.get("id")
            if molecule_id:
                ids.append(molecule_id)
    return ids


def evaluate_ranking(ranking_csv: str | Path, reference_jsonl: str | Path) -> Dict[str, object]:
    df = pd.read_csv(ranking_csv)
    refs = load_reference_ids(reference_jsonl)
    benchmarks = {}
    for ref in refs:
        hit = df[df["molecule_id"] == ref]
        if hit.empty:
            benchmarks[ref] = {"found": False}
            continue
        row = hit.iloc[0]
        rank = int(row["stage1_rank"])
        benchmarks[ref] = {
            "found": True,
            "rank": rank,
            "score": float(row["stage1_score"]),
            "top_percentile": float(row["top_percentile"]),
            "in_top_10": rank <= 10,
            "in_top_20": rank <= 20,
            "in_top_10_percent": float(row["top_percentile"]) <= 0.10,
        }
    return {"benchmarks": benchmarks, "top_20": df.head(20).to_dict(orient="records")}

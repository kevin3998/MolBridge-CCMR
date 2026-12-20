"""Rank an existing packet space with a scenario gradient query."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .fixed_space import load_space
from .scoring import load_query, score_packets
from .packets import library_packets, packet_archive, sha256


def write_ranked_csv(output, selected):
    """Write candidates in the supplied ranking order, starting at rank 1."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["rank", "score", "pubchem_cid", "canonical_smiles",
                         "molecule_id", "distance_to_fixed_origin_l2", "scaffold_hash"])
        for rank, (identity, score, radius, cid, smiles, scaffold) in enumerate(selected, 1):
            writer.writerow([rank, score, cid, smiles, identity, radius, scaffold])


def main(query_path, space_path, output, top, packet_manifest=None, universe=None, packets_path=None):
    if top < 1:
        raise ValueError("Expected positive top-k")
    if packets_path is not None:
        packets, identities = packet_archive(packets_path)
        rows = [(key, index) for index, key in enumerate(identities)]
        source = [(rows, packets)]
    else:
        if packet_manifest is None or universe is None:
            raise ValueError("Pass a packet archive or both library manifests")
        source = library_packets(packet_manifest, universe)

    query, metadata = load_query(query_path)
    center, space_meta = load_space(space_path)
    if (metadata["space_sha256"] != space_meta["space_sha256"]
            or not np.array_equal(center, query["origin"])):
        raise ValueError("Query and candidate packets do not use the same fixed molecular space")
    if packet_manifest is not None and (
            sha256(packet_manifest) != space_meta["packet_manifest_sha256"]
            or sha256(universe) != space_meta["universe_sha256"]):
        raise ValueError("Candidate source differs from the fixed molecular space manifest")

    ranked_rows = []
    count = 0
    for records, values in source:
        scores = score_packets(query, values)
        centered = values.astype(np.float64) - query["origin"].astype(np.float64)
        distance = np.linalg.norm(centered.reshape(len(values), -1), axis=1)
        count += len(records)
        if packets_path is not None:
            for (identity, index), score, radius in zip(records, scores, distance):
                ranked_rows.append((identity, float(score), float(radius), "", "", ""))
        else:
            for row, score, radius in zip(records, scores, distance):
                ranked_rows.append((row["molecule_hash"], float(score), float(radius), row["pubchem_cid"],
                                    row["canonical_smiles"], row.get("scaffold_hash", "")))
    if packet_manifest is not None and count != space_meta["molecule_count"]:
        raise ValueError("Candidate count differs from the fixed molecular space")
    selected = sorted(ranked_rows, key=lambda row: (-row[1], row[0]))[:top]
    write_ranked_csv(output, selected)
    print(f"Scored {count} fixed-space packets, returned {len(selected)}.", flush=True)
    print(f"space_sha256={space_meta['space_sha256']}", flush=True)
    print(f"query_sha256={sha256(query_path)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--space", type=Path, required=True)
    parser.add_argument("--packet-manifest", type=Path)
    parser.add_argument("--universe", type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--top", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.query, args.space, args.output, args.top,
         args.packet_manifest, args.universe, args.packets)

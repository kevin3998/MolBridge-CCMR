"""Build the one-time origin and identity manifest for the fixed Stage 1 space."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .packets import library_packets, sha256

FORMAT = "molbridge-stage1-fixed-space-v1"


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def prepare(packet_manifest, universe, output, reuse_existing=False):
    if output.exists() and reuse_existing:
        _, metadata = load_space(output)
        if (metadata["packet_manifest_sha256"] != sha256(packet_manifest)
                or metadata["universe_sha256"] != sha256(universe)):
            raise ValueError("Saved molecular space was built from different source files")
        print(f"Reusing fixed molecular space {metadata['space_sha256']}", flush=True)
        return
    count = 0
    total = np.zeros((16, 768), dtype=np.float64)
    identities = hashlib.sha256()
    seen = set()
    for rows, packets in library_packets(packet_manifest, universe):
        for row in rows:
            identity = row["molecule_hash"]
            if identity in seen:
                raise ValueError(f"Duplicate molecule identity: {identity}")
            seen.add(identity)
            identities.update(identity.encode("ascii"))
            identities.update(b"\n")
        total += packets.sum(axis=0, dtype=np.float64)
        count += len(rows)
    if count == 0:
        raise ValueError("The fixed molecular space is empty")
    center = (total / count).astype(np.float32)
    metadata = {
        "format": FORMAT,
        "molecule_count": count,
        "packet_shape": [16, 768],
        "packet_dtype": "float32",
        "coordinate_source": "Existing frozen Stage 1 candidate packets",
        "coordinate_transform": "Flatten the ordered 16x768 Stage 1 packet only for dot products",
        "origin": "Arithmetic mean of every molecule packet in the frozen candidate universe",
        "universe_sha256": sha256(universe),
        "packet_manifest_sha256": sha256(packet_manifest),
        "identity_sequence_sha256": identities.hexdigest(),
    }
    metadata["space_sha256"] = digest_bytes(
        center.tobytes() + json.dumps(metadata, sort_keys=True).encode("utf-8")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, center=center,
                            metadata=json.dumps(metadata, ensure_ascii=False))
    temporary.replace(output)
    print(json.dumps(metadata, indent=2), flush=True)


def load_space(path):
    with np.load(path, allow_pickle=False) as data:
        center = data["center"]
        metadata = json.loads(data["metadata"].item())
    if (metadata.get("format") != FORMAT or center.shape != (16, 768)
            or center.dtype != np.float32 or not np.isfinite(center).all()):
        raise ValueError("Invalid fixed Stage 1 space origin")
    expected = digest_bytes(
        center.tobytes() + json.dumps({k: v for k, v in metadata.items() if k != "space_sha256"},
                                      sort_keys=True).encode("utf-8")
    )
    if metadata.get("space_sha256") != expected:
        raise ValueError("Fixed molecular-space origin digest mismatch")
    return center, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-manifest", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    prepare(args.packet_manifest, args.universe, args.output, args.reuse_existing)


if __name__ == "__main__":
    main()

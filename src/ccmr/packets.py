"""Read frozen MolBridge packets and their candidate identities."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

PACKET_SHAPE = (16, 768)


def sha256(path):
    with Path(path).open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def matrix(packets):
    values = np.asarray(packets)
    if values.ndim != 3 or values.shape[1:] != PACKET_SHAPE or values.dtype != np.float32:
        raise ValueError("Expected Stage 1 FP32 packets of shape [N,16,768]")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite molecular packet")
    return values.reshape(len(values), -1)


def packet_archive(path):
    with np.load(path, allow_pickle=False) as data:
        packets = data["packets"]
        identities = data["ids"]
    matrix(packets)
    if identities.shape != (len(packets),) or identities.dtype.kind != "U" or len(set(identities)) != len(packets):
        raise ValueError("Expected unique Unicode molecule IDs aligned to packets")
    return packets, identities


def library_packets(manifest_path, universe_path):
    import torch

    with gzip.open(universe_path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    keep = {row["molecule_hash"]: row for row in rows}
    if len(keep) != len(rows):
        raise ValueError("Duplicate candidate identities")
    eligible = set(keep)
    manifest = json.loads(manifest_path.read_text())
    for shard in manifest["shards"]:
        path = manifest_path.parent / shard["path"]
        if sha256(path) != shard["sha256"]:
            raise ValueError(f"Packet digest mismatch in {path}")
        block = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        identities = [record.tobytes().hex() for record in block["molecule_hash"].numpy()]
        if len(identities) != len(block["tokens"]) or len(identities) != shard["record_count"]:
            raise ValueError(f"Invalid shard coverage in {path}")
        selected = []
        for i, identity in enumerate(identities):
            if identity in eligible:
                if identity not in keep:
                    raise ValueError(f"Duplicate eligible packet for {identity}")
                selected.append((i, keep.pop(identity)))
        if selected:
            indices, candidates = zip(*selected)
            yield candidates, block["tokens"][list(indices)].numpy()
    if keep:
        raise ValueError(f"Missing packets for {len(keep)} eligible candidates")

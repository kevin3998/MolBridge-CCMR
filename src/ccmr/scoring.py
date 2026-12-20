"""Load saved queries and score FP32 packets on CPU."""

import json

import numpy as np

FORMAT = "molbridge-stage1-frozen-llm-tangent-v1"


def sha256_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def load_query(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        query = {key: data[key] for key in ("origin", "gradient", "intercept")}
    if (metadata.get("format") != FORMAT or query["origin"].shape != (16, 768)
            or query["gradient"].shape != (16, 768) or not np.isfinite(query["gradient"]).all()
            or not np.isfinite(query["origin"]).all() or not np.isfinite(query["intercept"])):
        raise ValueError("Invalid frozen-LLM target query")
    # Early full-bank exports omitted the origin hash. Ranking also checks
    # the binary origin against the independently verified fixed space.
    origin_hash = metadata.get("origin_sha256")
    if origin_hash is None and metadata.get("wording_count") != 32:
        raise ValueError("Missing target query origin checksum")
    if origin_hash is not None and sha256_bytes(query["origin"].tobytes()) != origin_hash:
        raise ValueError("Target query origin checksum mismatch")
    return query, metadata


def score_packets(query, packets):
    values = np.asarray(packets)
    if values.ndim != 3 or values.shape[1:] != (16, 768) or values.dtype != np.float32:
        raise ValueError("Expected fixed Stage 1 FP32 packets with shape [N,16,768]")
    centered = values.astype(np.float64) - query["origin"].astype(np.float64)
    score = query["intercept"] + centered.reshape(len(values), -1) @ query["gradient"].astype(np.float64).reshape(-1)
    return score

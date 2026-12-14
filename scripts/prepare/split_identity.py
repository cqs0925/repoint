"""Recognize identical benchmark data rebuilt under different file paths."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .behave_records import parameter_digest
from .source_frame import sha256_file


def row_digest(dataset, record):
    if dataset == "BEHAVE":
        return parameter_digest(record)
    if dataset == "SLOPER4D":
        digest = hashlib.sha256()
        for key in ("point_cloud", "gt_pose", "gt_shape", "camLoc", "gt_joints3d"):
            value = np.ascontiguousarray(record[key])
            digest.update(key.encode() + str(value.dtype).encode() + str(value.shape).encode() + value.tobytes())
        return digest.hexdigest()
    raise ValueError(f"No saved-row identity for {dataset}")


def ordered_digest(row_hashes):
    digest = hashlib.sha256()
    for item in row_hashes:
        digest.update(bytes.fromhex(item))
    return digest.hexdigest()


def verify_reference_split(cache, split, original_source_sha256):
    """Verify released row order/content and all observed points with their metric frame."""
    dataset = cache.metadata["dataset"]
    info = cache.metadata["splits"][split]
    refs = json.loads(Path(__file__).with_name("reference_splits.json").read_text())
    known = refs.get(dataset, {}).get(split)
    if (not known or known["source_sha256"] != original_source_sha256
            or info["count"] != known["count"] or cache.metadata["num_points"] != known["num_points"]):
        return False
    source = Path(info["source_file"])
    if sha256_file(source) != info["source_sha256"]:
        raise ValueError(f"Source {dataset} {split} changed after data preparation")
    rows = np.load(source, allow_pickle=True)
    if rows.shape != (known["count"],):
        return False
    if ordered_digest(row_digest(dataset, row) for row in rows) != known["ordered_rows_sha256"]:
        return False
    for field, expected in known["array_sha256"].items():
        if sha256_file(Path(cache.root) / info[field + "_file"]) != expected:
            return False
    return True

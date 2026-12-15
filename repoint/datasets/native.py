"""Numeric, provenance checked clean/sensor caches for dataset-native bodies."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from repoint.formats import format_name
from repoint.models.native_body import BODY_COUNTS

PREPARED_NATIVE_FORMAT = "repoint_prepared_native_v1"


def is_native_cache_metadata(metadata):
    """Admit prepared native caches or explicitly declared synthetic native data."""
    if format_name(metadata.get("cache_format")) == PREPARED_NATIVE_FORMAT:
        return (metadata.get("sensor_origin") == "synthetic_from_gt_mesh"
                and metadata.get("body_model", {}).get("type") in BODY_COUNTS
                and metadata.get("body_model", {}).get("joint_definition") == "native_model_joints")
    return metadata.get("dataset") in ("SLOPER4D", "M4Human")


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


@dataclass
class NativeCache:
    root: Path
    metadata: dict
    points: np.ndarray
    radii: np.ndarray
    centers: np.ndarray
    indices: np.ndarray
    pose: np.ndarray
    betas: np.ndarray
    genders: np.ndarray
    sensor_points: np.ndarray
    sensor_radii: np.ndarray
    sensor_centers: np.ndarray
    vertex_indices: np.ndarray
    identity: dict
    split: str


def load_native_cache(root, split="test", *, hash_points=False):
    root = Path(root).expanduser().resolve()
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "complete" or not is_native_cache_metadata(metadata):
        raise ValueError("Expected a complete dataset-native clean cache")
    if metadata.get("model_family") == "schrodinger_bridge":
        raise ValueError("Regressor/evaluation inputs require the unpermuted clean cache")
    info = metadata["splits"][split]
    count, points_count = info["count"], metadata["num_points"]
    pose_count, vertex_count = BODY_COUNTS[metadata["body_model"]["type"].lower()]
    projection = metadata["body_model"].get("sampling_projection")
    if projection is not None:
        from repoint.modules.sampling_projection import load_sampling_projection
        load_sampling_projection(projection)
        if projection["input_vertex_count"] != vertex_count:
            raise ValueError("Sampling projection input topology differs from native body")
        vertex_count = projection["output_vertex_count"]
    field_names = {
        "points": "points_file", "radii": "radii_file", "centers": "centers_file",
        "indices": "source_indices_file", "pose": "pose_file", "betas": "betas_file",
        "genders": "genders_file", "sensor_points": "sensor_points_file",
        "sensor_radii": "sensor_radii_file", "sensor_centers": "sensor_centers_file",
    }
    shapes = {"points": (count, points_count, 3), "radii": (count,), "centers": (count, 3),
              "indices": (count,), "pose": (count, pose_count, 3), "betas": (count, 10),
              "genders": (count,), "sensor_points": (count, points_count, 3),
              "sensor_radii": (count,), "sensor_centers": (count, 3)}
    arrays, identity = {}, {"dataset": metadata["dataset"], "split": split,
                           "count": count, "full_test_count": count if split == "test" else None,
                           "num_points": points_count,
                           "cache_metadata_sha256": sha256_file(metadata_path),
                           "source_sha256": info["source_sha256"]}
    for name, field in field_names.items():
        path = root / info[field]
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.shape != shapes[name]:
            raise ValueError(f"Cache {name} shape {value.shape} != {shapes[name]}")
        if name in ("indices", "genders"):
            if value.dtype.kind not in "iu":
                raise ValueError(f"Cache {name} must be integer")
        elif value.dtype.kind != "f":
            raise ValueError(f"Cache {name} must be floating point")
        arrays[name] = value
        identity[name + "_file"] = str(path)
        if hash_points or name not in ("points", "sensor_points"):
            identity[name + "_sha256"] = sha256_file(path)
        else:
            identity[name + "_stamp"] = {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
    protocol = metadata.get('split_protocol', {})
    filtered_official = (metadata.get('dataset') == 'M4Human'
                         and protocol.get('scale') == 'p1' and protocol.get('scheme') == 's2'
                         and protocol.get('action_ids') == list(range(36, 51)))
    if filtered_official:
        positions = arrays['indices'].astype(np.int64)
        if np.any(positions < 0) or np.any(np.diff(positions) <= 0):
            raise ValueError('Preserve the unique increasing original p1/s2 source row positions')
    elif not np.array_equal(arrays["indices"], np.arange(count)):
        raise ValueError("Preserve complete split row order")
    if np.any((arrays["genders"] < 0) | (arrays["genders"] > 2)):
        raise ValueError("Invalid native gender metadata")
    for name in ("radii", "sensor_radii"):
        if not np.isfinite(arrays[name]).all() or np.any(arrays[name] <= 0):
            raise ValueError(f"Invalid {name}")
    vertex_path = root / metadata["sampling"]["vertex_indices_file"]
    vertex_indices = np.load(vertex_path, allow_pickle=False)
    if (vertex_indices.shape != (points_count,) or vertex_indices.dtype.kind not in "iu"
            or len(np.unique(vertex_indices)) != points_count or vertex_indices.min() < 0
            or vertex_indices.max() >= vertex_count
            or not np.array_equal(vertex_indices, metadata["sampling"]["vertex_indices"])):
        raise ValueError("Native vertex subset disagrees with metadata/topology")
    identity["vertex_indices_sha256"] = sha256_file(vertex_path)
    mapping_path = root / info["record_mapping_file"]
    identity["record_mapping_sha256"] = sha256_file(mapping_path)
    return NativeCache(root=root, metadata=metadata, vertex_indices=vertex_indices,
                       identity=identity, split=split, **arrays)


class CleanNativeTrainingDataset(Dataset):
    """Only train arrays are opened; test data never supplies selection feedback."""

    def __init__(self, cache_dir, train_params_path=None):
        if train_params_path is not None:
            raise ValueError("Native caches supply numeric pose/shape directly")
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache = load_native_cache(self.cache_dir, "train")
        self.metadata, self.vertex_indices = self.cache.metadata, self.cache.vertex_indices
        self.points = self.cache.points
        self.signature = {"source_sha256": self.cache.identity["source_sha256"],
                          "cache_metadata_sha256": self.cache.identity["cache_metadata_sha256"],
                          "count": len(self), "dataset": self.metadata["dataset"],
                          "vertex_indices": self.vertex_indices.tolist(),
                          "cache_identity": self.cache.identity}

    def __len__(self):
        return len(self.cache.points)

    def __getitem__(self, index):
        c = self.cache
        return {"points": torch.from_numpy(np.array(c.points[index], dtype=np.float32, copy=True)),
                "pose": torch.from_numpy(np.array(c.pose[index], dtype=np.float32, copy=True)),
                "betas": torch.from_numpy(np.array(c.betas[index], dtype=np.float32, copy=True)),
                "genders": torch.tensor(int(c.genders[index]), dtype=torch.int64),
                "radii_m": torch.tensor(float(c.radii[index]), dtype=torch.float32)}

    def __getstate__(self):
        state = dict(self.__dict__)
        state["cache"], state["points"] = None, None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.cache = load_native_cache(self.cache_dir, "train")
        self.points = self.cache.points


def validate_native_assets(body_config):
    for gender, asset in body_config["assets"].items():
        if sha256_file(asset["path"]) != asset["sha256"]:
            raise ValueError(f"Native {gender} body asset changed since preparation")

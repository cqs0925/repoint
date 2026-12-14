"""Paired clean/measured endpoints for point-cloud Schrödinger bridges.

The measured endpoint keeps its own point order. Matching changes only the
clean target permutation, retaining every clean point exactly once. Synthetic
holes are filled to the fixed model point count by repeating observed points;
missing clean points are never inserted into the source.
"""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from unipoint.datasets.points import PointCloudDataset, _load_array


@dataclass(frozen=True)
class CorruptionConfig:
    """Synthetic sensor corruption in the existing normalized coordinate frame.

    ``dropout`` independently removes points, ``occlusion`` removes a spatial
    cap, ``depth_jitter`` is Laplace noise along ``depth_axis``, and outliers
    receive uniform XYZ displacement. Fractions are in [0,1); scales are in
    normalized coordinate units. All zeros leave the input unchanged.
    """

    dropout: float = 0.20
    occlusion: float = 0.20
    depth_jitter: float = 0.015
    depth_axis: int = 2
    outlier_fraction: float = 0.02
    outlier_scale: float = 0.25

    def __post_init__(self):
        for name in ("dropout", "occlusion", "outlier_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        for name in ("depth_jitter", "outlier_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.depth_axis not in (0, 1, 2):
            raise ValueError("depth_axis must be 0, 1, or 2")


def _validate_points(points: torch.Tensor, name: str) -> None:
    if not isinstance(points, torch.Tensor) or points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"{name} must be a nonempty [N,3] tensor")
    if not points.is_floating_point() or not bool(torch.isfinite(points).all()):
        raise ValueError(f"{name} must contain finite floating-point coordinates")


def corrupt_points(clean: torch.Tensor, config: CorruptionConfig,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Create a fixed-size measured endpoint from only surviving observations.

    Random draws use the input device, so a supplied generator must use that
    device too. The coordinates are not centered or scaled again.
    """
    _validate_points(clean, "clean")
    if not isinstance(config, CorruptionConfig):
        raise TypeError("config must be a CorruptionConfig")
    count = len(clean)
    visible = torch.ones(count, dtype=torch.bool, device=clean.device)
    if config.occlusion:
        direction = torch.randn(3, device=clean.device, dtype=clean.dtype, generator=generator)
        projection = clean @ direction
        remove = min(count - 1, math.ceil(config.occlusion * count))
        if remove:
            visible[torch.argsort(projection)[:remove]] = False
    if config.dropout:
        keep = torch.rand(count, device=clean.device, generator=generator) >= config.dropout
        keep &= visible
        if not bool(keep.any()):
            # A source always contains at least one observed point.
            choices = visible.nonzero(as_tuple=False).flatten()
            selected = torch.randint(len(choices), (), device=clean.device, generator=generator)
            keep[choices[selected]] = True
        visible = keep
    observed = clean[visible].clone()
    if config.depth_jitter:
        uniform = torch.rand(len(observed), device=clean.device, dtype=clean.dtype,
                             generator=generator) - 0.5
        uniform = uniform.clamp(-0.5 + torch.finfo(clean.dtype).eps,
                                0.5 - torch.finfo(clean.dtype).eps)
        laplace = -uniform.sign() * torch.log1p(-2 * uniform.abs()) * config.depth_jitter
        observed[:, config.depth_axis] += laplace
    if config.outlier_fraction and config.outlier_scale:
        outliers = torch.rand(len(observed), device=clean.device, generator=generator) < config.outlier_fraction
        displacement = (torch.rand(observed.shape, device=clean.device, dtype=clean.dtype,
                                   generator=generator) * 2 - 1) * config.outlier_scale
        observed = observed + displacement * outliers[:, None]
    # Repeat only observed points, preserving their own order and corruption.
    indices = torch.arange(count, device=clean.device) % len(observed)
    source = observed[indices]
    if not bool(torch.isfinite(source).all()):
        raise ValueError("Corruption produced nonfinite coordinates; reduce the scales")
    return source


def balanced_target_permutation(clean: torch.Tensor | np.ndarray,
                                source: torch.Tensor | np.ndarray) -> np.ndarray:
    """Return clean indices matched one-to-one to the unchanged source rows."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    clean_array = clean.detach().cpu().numpy() if isinstance(clean, torch.Tensor) else np.asarray(clean)
    source_array = source.detach().cpu().numpy() if isinstance(source, torch.Tensor) else np.asarray(source)
    if (clean_array.ndim != 2 or clean_array.shape[-1] != 3 or not len(clean_array)
            or source_array.shape != clean_array.shape):
        raise ValueError("clean and source must have the same nonempty [N,3] shape")
    if (clean_array.dtype.kind not in "fiu" or source_array.dtype.kind not in "fiu"
            or not np.isfinite(clean_array).all() or not np.isfinite(source_array).all()):
        raise ValueError("clean and source must contain finite numeric coordinates")
    rows, columns = linear_sum_assignment(cdist(source_array, clean_array, metric="sqeuclidean"))
    permutation = np.empty(len(rows), dtype=np.int64)
    permutation[rows] = columns
    return permutation


def match_target_to_source(clean: torch.Tensor | np.ndarray,
                           source: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
    """Permute only the clean target, retaining its complete point coverage.

    Rows correspond to the unchanged source order. This operation never
    modifies, moves, or reorders the measured endpoint and is supervised
    training/target bookkeeping, never an inference input transform.
    """
    permutation = balanced_target_permutation(clean, source)
    if isinstance(clean, torch.Tensor):
        return clean[torch.from_numpy(permutation).to(clean.device)].clone()
    return np.array(np.asarray(clean)[permutation], copy=True)


def nearest_target_indices(clean: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Independent source-to-target 1-NN; target reuse is explicitly allowed.

    This opt-in ablation does not preserve target coverage. Ties select the
    first clean index. It is training-target bookkeeping, never an inference
    transform; the default Hungarian pairing above remains unchanged.
    """
    from scipy.spatial.distance import cdist

    clean, source = np.asarray(clean), np.asarray(source)
    for name, value in (("clean", clean), ("source", source)):
        if (value.ndim != 2 or value.shape[-1] != 3 or not len(value)
                or value.dtype.kind not in "fiu" or not np.isfinite(value).all()):
            raise ValueError(f"{name} must contain nonempty finite numeric [N,3] points")
    return cdist(source, clean, metric="sqeuclidean").argmin(axis=1).astype(np.int64)


class _WorkerPointCloudDataset(PointCloudDataset):
    """Keep large cache arrays memory mapped in each DataLoader process."""

    def __init__(self, path):
        super().__init__(path)
        self._count = super().__len__()
        self._pid = os.getpid()

    def __len__(self):
        return self._count

    def __getstate__(self):
        state = self.__dict__.copy()
        state["array"] = None
        state["_pid"] = None
        return state

    def __getitem__(self, index):
        if not self.files and (self.array is None or self._pid != os.getpid()):
            self.array = _load_array(self.path, mmap=True)
            self._pid = os.getpid()
        return super().__getitem__(index)


class PairedPointCloudDataset(Dataset):
    """Read aligned caches, or create reproducible synthetic measured endpoints.

    Paired targets must use the measured source center/radius frame and already
    be matched to source order. Bare array inputs explicitly declare this same
    coordinate contract; cache metadata must record source_frame_v1.
    With no source path, the default synthetic corruption is used. Explicit
    ``corruption_config`` also augments an existing measured source; in either
    synthetic mode the full clean target is matched after corruption. Random
    draws depend only on ``seed + index``, independent of workers/batch size.
    """

    def __init__(self, clean_path: str | Path, source_path: str | Path | None = None,
                 corruption_config: CorruptionConfig | None = None, *, seed: int = 23):
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if corruption_config is not None and not isinstance(corruption_config, CorruptionConfig):
            raise TypeError("corruption_config must be a CorruptionConfig or None")
        self.clean_path = Path(clean_path)
        self.source_path = Path(source_path) if source_path is not None else None
        metadata_path = self.clean_path.parent / "metadata.json"
        if self.source_path is not None and metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("status") != "complete" or metadata.get("coordinate_protocol") != "source_frame_v1":
                raise ValueError("Paired bridge cache requires completed source_frame_v1 coordinates")
            root = metadata_path.parent
            if not any((root / split["points_file"]).resolve() == self.clean_path.resolve()
                       and (root / split["source_points_file"]).resolve() == self.source_path.resolve()
                       for split in metadata.get("splits", {}).values()
                       if "points_file" in split and "source_points_file" in split):
                raise ValueError("Paired endpoint paths differ from the coordinate manifest")
        self.clean_dataset = _WorkerPointCloudDataset(self.clean_path)
        self.source_dataset = _WorkerPointCloudDataset(self.source_path) if self.source_path is not None else None
        self.path, self.files = self.clean_dataset.path, self.clean_dataset.files
        self.num_points, self.seed = self.clean_dataset.num_points, seed
        self.corruption_config = (corruption_config if corruption_config is not None
                                  else CorruptionConfig() if source_path is None else None)
        if self.source_dataset is not None:
            if len(self.source_dataset) != len(self.clean_dataset) or self.source_dataset.num_points != self.num_points:
                raise ValueError("Clean and source datasets must have identical [S,N,3] shapes")
            if self.files and self.source_dataset.files:
                if [file.name for file in self.files] != [file.name for file in self.source_dataset.files]:
                    raise ValueError("Paired directories must contain the same cloud filenames")

    def __len__(self):
        return len(self.clean_dataset)

    def __getitem__(self, index):
        clean = self.clean_dataset[index]
        source = self.source_dataset[index] if self.source_dataset is not None else clean
        if self.corruption_config is not None:
            generator = torch.Generator(device="cpu").manual_seed((self.seed + int(index)) % (2**63 - 1))
            source = corrupt_points(source, self.corruption_config, generator)
            clean = match_target_to_source(clean, source)
        return {"clean": clean, "source": source}


def sensor_endpoint(record: dict, source_file: str | Path, source_index: int,
                    num_points: int, seed: int = 23) -> tuple[np.ndarray, float, np.ndarray, dict]:
    """Load/resample BEHAVE input exactly like ``original_sensor_cloud``.

    Only finite nonzero measured points determine input center/radius. The
    source body fitting parameters are never used to construct this endpoint.
    """
    if num_points <= 0 or source_index < 0 or seed < 0:
        raise ValueError("num_points must be positive; source_index and seed must be nonnegative")
    source_file = Path(source_file).expanduser().resolve()
    if "point_cloud" in record:
        value = record["point_cloud"]
        provenance = {"source_index": int(source_index), "embedded_in_source_parameters": True}
    else:
        raw = str(record["data_dir"]).replace("\\", "/").replace("../../SHMR/", "")
        path = Path(raw)
        sshmr_root = source_file.parents[3] if len(source_file.parents) > 3 else source_file.parent
        candidates = [path] if path.is_absolute() else [sshmr_root / path, sshmr_root / "data" / path,
                                                       source_file.parent / path]
        if "/BEHAVE/processed/" in raw:
            candidates.insert(0, source_file.parent / raw.split("/BEHAVE/processed/", 1)[1])
        resolved = next((candidate for candidate in candidates if candidate.is_file()), None)
        if resolved is None:
            raise FileNotFoundError(f"Original sensor cloud is missing at source index {source_index}: {raw}")
        payload_bytes = resolved.read_bytes()
        payload = pickle.loads(payload_bytes, encoding="bytes")
        value = payload.get("point_cloud", payload.get(b"point_cloud")) if isinstance(payload, dict) else payload
        provenance = {"source_index": int(source_index), "path": str(resolved.resolve()),
                      "sha256": hashlib.sha256(payload_bytes).hexdigest()}
    cloud = torch.as_tensor(value, dtype=torch.float32).detach().cpu().numpy()
    if cloud.ndim == 3 and cloud.shape[0] == 1:
        cloud = cloud[0]
    if cloud.ndim != 2:
        raise ValueError(f"Sensor cloud {source_index} must have shape [N,3] or [3,N]")
    if cloud.shape[-1] == 3:
        pass
    elif cloud.shape[0] == 3:
        cloud = cloud.T
    else:
        raise ValueError(f"Invalid sensor coordinate shape {cloud.shape} at {source_index}")
    valid = np.isfinite(cloud).all(axis=1) & (np.abs(cloud).sum(axis=1) > 1e-6)
    measured = cloud[valid].astype(np.float64)
    if not len(measured):
        raise ValueError(f"Sensor cloud {source_index} contains no finite, nonzero points")
    center = measured.mean(axis=0)
    radius = float(np.linalg.norm(measured - center, axis=1).max())
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"Sensor cloud {source_index} has zero or non-finite radius")
    normalized = (measured - center) / radius
    if len(normalized) > num_points:
        selected = np.random.default_rng(seed + int(source_index)).choice(len(normalized), num_points, replace=False)
    else:
        selected = np.arange(num_points) % len(normalized)
    provenance.update(original_point_count=len(cloud), valid_point_count=int(valid.sum()),
                      discarded_invalid_points=int((~valid).sum()), input_radius_m=radius,
                      input_center_m=center.tolist(),
                      point_selection="deterministic subset without replacement, or cyclic repetition when short")
    return normalized[selected].astype(np.float32), radius, center, provenance

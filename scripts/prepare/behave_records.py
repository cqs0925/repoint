"""Read SS-HMR BEHAVE fits and recover full translated SMPL-H meshes."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .source_frame import sha256_file

VERTEX_COUNT = 6890
PARAMETER_SHAPES = {"gt_pose": (156,), "gt_shape": (10,), "camLoc": (3,)}


def read_records(path):
    """Validate all saved fitting parameters, without opening any data_dir."""
    path = Path(path)
    records = np.load(path, allow_pickle=True)
    if records.ndim != 1 or not len(records):
        raise ValueError(f"{path}: expected a nonempty one-dimensional record array")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{path}[{index}]: expected a parameter dictionary")
        if record.get("gender") not in ("male", "female"):
            raise ValueError(f"{path}[{index}]: gender must be male or female")
        for field, shape in PARAMETER_SHAPES.items():
            if field not in record:
                raise ValueError(f"{path}[{index}]: missing {field}")
            values = np.asarray(record[field])
            if values.shape != shape or values.dtype.kind not in "fiu":
                raise ValueError(
                    f"{path}[{index}]: {field} must be a numeric {shape}, got {values.shape}"
                )
            if not np.isfinite(values).all():
                raise ValueError(f"{path}[{index}]: {field} contains nonfinite parameters")
            with np.errstate(over="ignore"):
                finite_float32 = np.isfinite(values.astype(np.float32)).all()
            if not finite_float32:
                raise ValueError(f"{path}[{index}]: {field} overflows float32")
    return records


def parameter_digest(record):
    """Identify exact parameter contents, including shape and original dtype."""
    digest = hashlib.sha256(str(record["gender"]).encode("utf-8") + b"\0")
    for field in PARAMETER_SHAPES:
        value = np.ascontiguousarray(record[field])
        digest.update(field.encode("ascii") + b"\0")
        digest.update(value.dtype.str.encode("ascii") + b"\0")
        digest.update(json.dumps(value.shape).encode("ascii") + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


def inspect_records(records, source_path):
    """Record source identity and keep a one-to-one output/source index map."""
    source_path = Path(source_path).expanduser().resolve()
    manifests = []
    for index, record in enumerate(records):
        data_dir = str(record.get("data_dir", "")).replace("\\", "/")
        manifests.append({
            "cache_index": index,
            "source_index": index,
            "source_data_dir": data_dir,
            "gender": str(record["gender"]),
            "parameter_sha256": parameter_digest(record),
        })
    parameters = Counter(item["parameter_sha256"] for item in manifests)
    source_frames = {str(Path(item["source_data_dir"]).parent)
                     for item in manifests if item["source_data_dir"]}
    source_sequences = {str(Path(item["source_data_dir"]).parent.parent)
                        for item in manifests if item["source_data_dir"]}
    return {
        "source_file": str(source_path),
        "source_sha256": sha256_file(source_path),
        "count": len(records),
        "gender_counts": dict(Counter(str(record["gender"]) for record in records)),
        "parameter_shapes": {key: list(value) for key, value in PARAMETER_SHAPES.items()},
        "unique_parameter_count": len(parameters),
        "parameter_multiplicities": {str(key): value for key, value in
                                     sorted(Counter(parameters.values()).items())},
        "source_frame_count": len(source_frames),
        "source_sequence_count": len(source_sequences),
        "record_order": "unchanged source NPY order; cache_index equals source_index",
        "records_removed": 0,
        "duplicate_parameter_records_preserved": True,
    }, manifests


def normalize_vertices(vertices, vertex_indices):
    """Use the entire fitted body for normalization, then select clean points."""
    vertices = np.asarray(vertices)
    if (vertices.ndim != 3 or vertices.shape[-1] != 3
            or not vertices.shape[0] or not vertices.shape[1]
            or vertices.dtype.kind not in "fiu" or not np.isfinite(vertices).all()):
        raise ValueError("vertices must be finite numeric [B,V,3] with B,V > 0")
    indices = np.asarray(vertex_indices)
    if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() >= vertices.shape[1]
            or len(np.unique(indices)) != len(indices)):
        raise ValueError("vertex_indices must be unique valid integer vertex indices")
    precise = vertices.astype(np.float64)
    centers = precise.mean(axis=1)
    centered = precise - centers[:, None, :]
    radii = np.linalg.norm(centered, axis=-1).max(axis=1)
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("fitted body must have a positive finite normalization radius")
    points = (centered[:, indices, :] / radii[:, None, None]).astype(np.float32)
    if not np.isfinite(points).all():
        raise ValueError("normalized clean points contain nonfinite coordinates")
    return points, centers, radii


def create_vertex_reconstructor(body_model_root, device="cpu", num_threads=1):
    """Build the same SMPL-H configuration as SS-HMR's BehaveBodies."""
    import torch
    from smplx import SMPLH

    torch.set_num_threads(num_threads)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable on this compute node")
    root = Path(body_model_root)
    models = {
        gender: SMPLH(
            model_path=str(root / f"SMPLH_{gender}.pkl"),
            gender=gender,
            num_betas=10,
            use_pca=False,
            flat_hand_mean=True,
        ).eval().requires_grad_(False).to(device)
        for gender in ("male", "female")
    }
    if not np.array_equal(models["male"].faces, models["female"].faces):
        raise ValueError("Male and female SMPL-H model topology differs")
    for model in models.values():
        if tuple(model.v_template.shape) != (VERTEX_COUNT, 3):
            raise ValueError(f"Expected SMPL-H with {VERTEX_COUNT} vertices")

    def reconstruct(records):
        result = np.empty((len(records), VERTEX_COUNT, 3), dtype=np.float32)
        with torch.inference_mode():
            for gender, model in models.items():
                ids = np.asarray([i for i, record in enumerate(records)
                                  if record["gender"] == gender], dtype=np.int64)
                if not len(ids):
                    continue
                def tensor(field):
                    values = np.stack([records[i][field] for i in ids]).astype(np.float32)
                    return torch.from_numpy(values).to(device)

                pose, betas, translation = tensor("gt_pose"), tensor("gt_shape"), tensor("camLoc")
                body = model(
                    global_orient=pose[:, :3],
                    body_pose=pose[:, 3:66],
                    left_hand_pose=pose[:, 66:111],
                    right_hand_pose=pose[:, 111:156],
                    betas=betas,
                    transl=translation,
                    return_verts=True,
                )
                result[ids] = body.vertices.detach().cpu().numpy()
        return result

    return reconstruct

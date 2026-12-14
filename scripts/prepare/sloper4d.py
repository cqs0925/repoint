"""Prepare SLOPER4D from the SS-HMR saved split and its male SMPL fits."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from unipoint.models.native_body import NativeBodyDecoder
from unipoint.modules.body_sampling import native_body_fps, sample_input_indices
from .cache import asset, open_split, parser_for, publish
from .source_frame import atomic_json

FIELDS = {"point_cloud": (1024, 3), "gt_pose": (72,), "gt_shape": (10,),
          "camLoc": (3,), "gt_joints3d": (24, 3)}
COUNTS = {"train": 22840, "test": 9788}
ROTATION = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def measured(cloud, row, count):
    cloud = np.asarray(cloud, dtype=np.float64)
    valid = np.flatnonzero(np.abs(cloud).sum(axis=1) > 1e-6)
    if len(valid) < 2 or not np.isfinite(cloud).all():
        raise ValueError(f"Invalid saved measurement at row {row}")
    observed = cloud[valid]
    center = observed.mean(0)
    radius = float(np.linalg.norm(observed - center, axis=1).max())
    if radius <= 0:
        raise ValueError(f"Degenerate saved measurement at row {row}")
    order = sample_input_indices(observed, count, method="body_uniform", seed=23, source_index=row)
    ids = valid[order]
    return ((cloud[ids] - center) / radius).astype(np.float32), center, radius, ids


def body_model(male_smpl):
    desc = asset(male_smpl)
    return dict(type="smpl", root=str(Path(desc["path"]).parent), genders=["male"], assets={"male": desc},
                target_frame_transform=ROTATION.tolist(), pose_joint_count=24, vertex_count=6890,
                joint_indices=list(range(24)), joint_definition="native_model_joints",
                pose_representation="input_axis_angle", num_betas=10)


def build(root, args, sources, body, sampling, selected):
    decoder = NativeBodyDecoder(body).to(args.device).requires_grad_(False).eval()
    np.save(root / "vertex_indices.npy", selected, allow_pickle=False)
    meta = dict(format_version=4, dataset="SLOPER4D", body_model=body, sampling=sampling,
                num_points=len(selected), splits={}, split_protocol={
                    "protocol_id": "sshmr_saved_sloper4d_v1", "sequence_disjoint": False,
                    "record_identity_rule": "source file hash, split and row index", "sources": sources})
    for split, desc in sources.items():
        rows = np.load(desc["path"], allow_pickle=True)
        if rows.shape != (COUNTS[split],):
            raise ValueError(f"Expected {COUNTS[split]} saved {split} rows, found {rows.shape}")
        info, arrays = open_split(root, split, len(rows), len(selected), {
            "pose": (np.float32, (24, 3)), "betas": (np.float32, (10,)),
            "trans": (np.float32, (3,)), "genders": (np.int64, ()),
            "sshmr_gt_joints": (np.float32, (24, 3))})
        info.update(source_file=desc["path"], source_sha256=desc["sha256"])
        mapping = []
        arrays["source_indices"][:] = np.arange(len(rows))
        arrays["genders"][:] = 0
        for first in range(0, len(rows), args.batch_size):
            last = min(first + args.batch_size, len(rows))
            for row in range(first, last):
                record = rows[row]
                digest = hashlib.sha256()
                for key, shape in FIELDS.items():
                    value = np.ascontiguousarray(record[key])
                    if value.shape != shape or not np.isfinite(value).all():
                        raise ValueError(f"Invalid saved {key} at {split}/{row}")
                    digest.update(key.encode() + str(value.dtype).encode() + str(shape).encode() + value.tobytes())
                mapping.append(dict(source_index=row, cache_index=row, record_sha256=digest.hexdigest()))
                arrays["pose"][row] = record["gt_pose"].reshape(24, 3)
                arrays["betas"][row] = record["gt_shape"]
                arrays["trans"][row] = record["camLoc"]
                arrays["sshmr_gt_joints"][row] = record["gt_joints3d"]
                sensor = measured(record["point_cloud"], row, len(selected))
                for key, value in zip(("sensor_points", "sensor_centers", "sensor_radii", "sensor_input_indices"), sensor):
                    arrays[key][row] = value
            sl = slice(first, last)
            with torch.inference_mode():
                decoded = decoder.from_parameters(*(torch.tensor(arrays[key][sl], device=args.device)
                                                  for key in ("pose", "betas", "genders")))
            verts = decoded["raw_vertices"].cpu().numpy().astype(np.float64)
            trans = arrays["trans"][sl].astype(np.float64) @ ROTATION.T
            centers = verts.mean(1)
            centered = verts - centers[:, None]
            radii = np.linalg.norm(centered, axis=2).max(1)
            arrays["points"][sl] = (centered[:, selected] / radii[:, None, None]).astype(np.float32)
            arrays["centers"][sl], arrays["radii"][sl] = centers + trans, radii
            joints = decoded["raw_joints"].cpu().numpy().astype(np.float64) + trans[:, None]
            if np.max(np.abs(joints - arrays["sshmr_gt_joints"][sl])) > 2e-4:
                raise ValueError(f"Male SMPL decode disagrees with saved SS-HMR joints at {split}/{first}")
        atomic_json(root / info["record_mapping_file"], mapping)
        meta["splits"][split] = info
    return meta


def main(argv=None):
    parser = parser_for("sloper4d", 2000, __doc__)
    parser.add_argument("--male-smpl", required=True, type=Path, help="Male SMPL v1.1 pickle used for SS-HMR fits")
    args = parser.parse_args(argv)
    body = body_model(args.male_smpl)
    selected, _, _, sampling = native_body_fps(body, args.num_points, neutral_asset=args.neutral_smpl)
    sources = {s: asset(args.input / f"n{s}_data.npy") for s in COUNTS}
    identity = dict(sources=sources, body=body, sampling=sampling)
    publish(args, identity, lambda root: build(root, args, sources, body, sampling, selected))


if __name__ == "__main__":
    main()

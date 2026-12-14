"""Prepare temporally fused M4Human P3/S2 radar and center-frame body targets."""
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from unipoint.modules.body_sampling import native_body_fps, sample_input_indices
from unipoint.modules.sampling_projection import load_sampling_projection, project_numpy
from unipoint.modules.sensor_filtering import filter_with_sparse_fallback
from unipoint.modules.temporal_points import fuse_measured_frames, temporal_window_plan
from .cache import asset, open_split, parser_for, publish
from .radar_records import (BodyReconstructor, FEMALE_SUBJECTS, M4Source, PROTOCOL, body_manifest,
                            calibrate_parameters, read_official_indices, unpack_ndarray)
from .source_frame import atomic_json

COUNTS = {"train": 74140, "val": 5104, "test": 19938}


def measured(frames, source_index, count):
    fused = fuse_measured_frames(frames)
    filtered, _, _ = filter_with_sparse_fallback(fused.points)
    center, radius = filtered.normalization_center_m, filtered.normalization_radius_m
    normalized = (filtered.points - center) / radius
    ids = sample_input_indices(normalized, count, method="body_uniform", seed=23, source_index=source_index)
    uncropped = filtered.unique_input_indices[filtered.keep_mask][ids]
    return normalized[ids].astype(np.float32), center, radius, fused.raw_indices[uncropped], fused.frame_ids[uncropped]


def build(root, args, source, index_file, native_body, projection, selected, sampling):
    indicators, audit, positions = read_official_indices(index_file["path"], return_source_indices=True)
    body = BodyReconstructor(native_body, args.device)
    ids, weights = load_sampling_projection(projection)
    np.save(root / "vertex_indices.npy", selected, allow_pickle=False)
    np_ids = np.arange(10475)
    meta = dict(format_version=4, dataset="M4Human", num_points=len(selected), sampling=sampling,
                body_model=dict(native_body, sampling_projection=projection),
                source_manifest={"index_file": index_file, "split_audit": audit},
                split_protocol={"scale": "p1", "scheme": "s2", "action_ids": list(range(36, 51)),
                                "protocol_id": PROTOCOL["protocol_id"], "subjects": PROTOCOL["subjects"]},
                temporal_fusion={"protocol": "centered_native_frames_v1", "center_stride": 2, "offsets": [-1, 0, 1],
                                 "baseline_counts": {s: PROTOCOL["expected_valid_frames"][s] for s in COUNTS}},
                splits={})
    for split, table in indicators.items():
        centers, windows = temporal_window_plan(table)
        if len(centers) != COUNTS[split]:
            raise ValueError(f"Unexpected {split} center-frame count {len(centers)}")
        info, arrays = open_split(root, split, len(centers), len(selected), {
            "pose": (np.float32, (55, 3)), "betas": (np.float32, (10,)),
            "genders": (np.int64, ()), "translations": (np.float64, (3,)),
            "indicators": (np.int64, (3,)), "baseline_cache_indices": (np.int64, ()),
            "temporal_window_rows": (np.int64, (3,)), "temporal_window_frame_ids": (np.int64, (3,)),
            "sensor_input_frame_ids": (np.int64, (len(selected),))})
        info["source_sha256"] = index_file["sha256"]
        arrays["source_indices"][:] = positions[split][centers]
        arrays["indicators"][:] = table[centers]
        arrays["baseline_cache_indices"][:] = centers
        arrays["temporal_window_rows"][:] = windows
        arrays["temporal_window_frame_ids"][:] = np.where(windows >= 0, table[np.maximum(windows, 0), 2], -1)
        mapping = []
        for first in range(0, len(centers), args.batch_size):
            last = min(first + args.batch_size, len(centers))
            with source.envs["radar_pc"].begin() as tx:
                for row in range(first, last):
                    center = centers[row]
                    indicator = table[center]
                    _, params, calibration = source.read(indicator)
                    orientation, pose, betas, translation = calibrate_parameters(params, calibration)
                    gender = int(indicator[0] in FEMALE_SUBJECTS)
                    arrays["pose"][row] = body.effective_pose(orientation, pose, gender)
                    arrays["betas"][row], arrays["genders"][row], arrays["translations"][row] = betas, gender, translation
                    frames = [(int(table[i, 2]), unpack_ndarray(tx.get(str(table[i].tolist()).encode())))
                              for i in windows[row] if i >= 0]
                    sensor = measured(frames, int(positions[split][center]), len(selected))
                    for key, value in zip(("sensor_points", "sensor_centers", "sensor_radii",
                                           "sensor_input_indices", "sensor_input_frame_ids"), sensor):
                        arrays[key][row] = value
                    mapping.append(dict(cache_index=row, source_index=int(positions[split][center]), indicator=indicator.tolist()))
            sl = slice(first, last)
            norm, center, radius = body.reconstruct(*(arrays[key][sl] for key in ("pose", "betas", "genders", "translations")), np_ids)
            vertices = norm.astype(np.float64) * radius[:, None, None] + center[:, None]
            target = project_numpy(vertices, ids[selected], weights[selected])
            arrays["points"][sl] = ((target - center[:, None]) / radius[:, None, None]).astype(np.float32)
            arrays["centers"][sl], arrays["radii"][sl] = center, radius
        atomic_json(root / info["record_mapping_file"], mapping)
        meta["splits"][split] = info
    return meta


def main(argv=None):
    parser = parser_for("m4human", 500, __doc__)
    parser.add_argument("--body-model-root", required=True, type=Path, help="Directory of SMPLX_{MALE,FEMALE,NEUTRAL}.npz")
    parser.add_argument("--projection", required=True, type=Path, help="Numeric SMPL-X to SMPL NPZ from scripts.prepare.projection")
    args = parser.parse_args(argv)
    native = body_manifest(args.body_model_root)
    neutral = asset(args.neutral_smpl)
    selected, _, _, sampling = native_body_fps({"type": "smpl", "assets": {"neutral": neutral}},
                                               args.num_points, neutral_asset=args.neutral_smpl)
    projection_file = asset(args.projection)
    projection = json.loads(Path(projection_file["path"]).with_name("metadata.json").read_text())
    if (projection["sha256"] != projection_file["sha256"] or projection["input_vertex_count"] != 10475
            or projection["output_vertex_count"] != 6890 or not projection.get("source_sha256")):
        raise ValueError("Projection metadata must match the converted numeric SMPL-X to SMPL map")
    projection["path"] = projection_file["path"]
    index_file = asset(args.input / "indeces.pkl.gz")
    with closing(M4Source(args.input)) as source:
        identity = dict(source=source.manifest(), index=index_file, body=native, projection=projection, sampling=sampling)
        publish(args, identity, lambda root: build(root, args, source, index_file, native, projection, selected, sampling))


if __name__ == "__main__":
    main()

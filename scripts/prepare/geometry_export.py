"""Export metric pre-sampling observations and complete fitted meshes from trusted local assets."""
import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import pickle
import tempfile

import numpy as np
import torch

from .behave_records import create_vertex_reconstructor
from .radar_records import (BodyReconstructor, FEMALE_SUBJECTS, M4Source, body_manifest,
                            calibrate_parameters, read_official_indices, unpack_ndarray)
from .sloper4d import body_model as sloper_body_model
from .source_frame import atomic_json, sha256_file
from repoint.models.native_body import NativeBodyDecoder
from repoint.modules.sampling_projection import load_sampling_projection, project_numpy
from repoint.modules.sensor_filtering import filter_with_sparse_fallback
from repoint.modules.temporal_points import fuse_measured_frames, temporal_window_plan


# These serialized descriptions are part of the released geometry metadata checksum.
PROTOCOL = {
    "behave": "One upstream SS-HMR depth view, valid rows in stored order, before RePoint sampling. The upstream generator capped the support at 1024.",
    "sloper4d": "The upstream SS-HMR retained/fused LiDAR measurement, zero padding removed in stored order. The upstream generator capped the support at 1024.",
    "m4human": "P3 actions 36-50, S2; available t-1,t,t+1 radar frames, center stride 2, calibrated height shift and density/body filter before FPS. GT is the center frame.",
}
VERTICES = 6890
# Rounding metric observations before normalization can change FPS tie breaks.
OBSERVED_DTYPES = {"behave": np.dtype("<f4"), "sloper4d": np.dtype("<f8"), "m4human": np.dtype("<f8")}


def verified_path(path, expected):
    path = Path(path).expanduser().resolve()
    if sha256_file(path) != expected:
        raise ValueError(f"File identity differs from the clean cache: {path}")
    return path


def array(root, info, name):
    return np.load(root / info[name + "_file"], mmap_mode="r", allow_pickle=False)


def source_records(info, input_root):
    original = Path(info["source_file"])
    path = (input_root / original.name) if input_root else original
    if info.get("source_sha256"):
        verified_path(path, info["source_sha256"])
    rows = np.load(path, allow_pickle=True)
    if rows.ndim != 1 or not len(rows) or (info.get("count") is not None and len(rows) != info["count"]):
        raise ValueError(f"Upstream row count differs for {path}")
    return rows, path


def behave_observation(record, source):
    name = str(record.get("data_dir", "")).replace("\\", "/")
    identity = {}
    if name:
        parts = Path(name).parts
        if len(parts) >= 3:
            identity.update(sequence=parts[-3], timestamp=parts[-2], saved_view=Path(parts[-1]).stem)
    if "point_cloud" in record:
        value = record["point_cloud"]
    else:
        parts = Path(name).parts
        candidates = [source.parent / Path(*parts[-3:]), source.parent / name, Path(name)]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing upstream sensor pickle for {identity}")
        with path.open("rb") as f:
            value = pickle.load(f, encoding="bytes")
        if isinstance(value, dict):
            value = value.get("point_cloud", value.get(b"point_cloud"))
    xyz = torch.as_tensor(value).detach().cpu().numpy()
    if xyz.ndim == 3 and xyz.shape[0] == 1:
        xyz = xyz[0]
    if xyz.ndim != 2:
        raise ValueError("Invalid BEHAVE sensor point shape")
    if xyz.shape[-1] != 3:
        xyz = xyz.T
    if xyz.shape[-1] != 3:
        raise ValueError("Expected BEHAVE XYZ coordinates")
    valid = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 1e-6)
    return xyz[valid], identity


def radar_observation(transaction, indicator, window):
    subject, action, center = (int(i) for i in indicator)
    window = [int(frame) for frame in window if frame >= 0]
    frames = [(frame, unpack_ndarray(transaction.get(str([subject, action, frame]).encode()))) for frame in window]
    filtered, _, _ = filter_with_sparse_fallback(fuse_measured_frames(frames).points)
    return filtered.points, dict(subject=subject, action=action, frame=center, window_frame_ids=window)


def split_readers(stack, args, root, info, model, projection, m4source):
    dataset = args.dataset
    if dataset != "m4human":
        rows, path = source_records(info, args.input)
        source_indices = np.arange(len(rows))
        if root and not np.array_equal(array(root, info, "source_indices"), source_indices):
            raise ValueError("SS-HMR rows must preserve the archived split order")
        if dataset == "behave":
            def observe(row):
                return behave_observation(rows[row], path)

            def meshes(start, end):
                return model(rows[start:end])
            return source_indices, observe, meshes

        def observe(row):
            xyz = np.asarray(rows[row]["point_cloud"])
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
                raise ValueError(f"Invalid SLOPER4D observation at row {row}")
            return xyz[np.abs(xyz).sum(1) > 1e-6], {}

        def parameters(start, end):
            group = rows[start:end]
            return (np.stack([r["gt_pose"] for r in group]).reshape(-1, 24, 3),
                    np.stack([r["gt_shape"] for r in group]), np.zeros(len(group), np.int64),
                    np.stack([r["camLoc"] for r in group]))
    else:
        transaction = stack.enter_context(m4source.envs["radar_pc"].begin())
        if root:
            source_indices, indicators, windows = (array(root, info, k) for k in (
                "source_indices", "indicators", "temporal_window_frame_ids"))
        else:
            source_indices, indicators, windows = (info[k] for k in (
                "source_indices", "indicators", "temporal_window_frame_ids"))

        def observe(row):
            return radar_observation(transaction, indicators[row], windows[row])

        if root:
            arrays = [array(root, info, k) for k in ("pose", "betas", "genders", "translations")]
            def parameters(start, end):
                return [x[start:end] for x in arrays]
        else:
            def parameters(start, end):
                result = []
                for indicator in indicators[start:end]:
                    _, annotated, calibration = m4source.read(indicator)
                    orientation, pose, shape, trans = calibrate_parameters(annotated, calibration)
                    gender = int(indicator[0] in FEMALE_SUBJECTS)
                    result.append((model.effective_pose(orientation, pose, gender), shape, gender, trans))
                return [np.stack(column) for column in zip(*result)]

    decoder = model.decoder if dataset == "m4human" else model
    rotation = decoder.frame_transform.detach().cpu().numpy().astype(np.float64)
    def meshes(start, end):
        pose, betas, genders, translations = parameters(start, end)
        with torch.inference_mode():
            decoded = decoder.from_parameters(*(torch.tensor(x, device=args.device) for x in (pose, betas, genders)))
        vertices = decoded["raw_vertices"].cpu().numpy().astype(np.float64)
        vertices += (translations.astype(np.float64) @ rotation.T)[:, None, :]
        return project_numpy(vertices, *projection) if projection is not None else vertices
    return source_indices, observe, meshes


def write_split(dest, root, info, args, source_indices, observe, meshes, selected):
    count = len(source_indices)
    dest.mkdir()
    if root:
        sampled, centers, radii = (array(root, info, k) for k in ("points", "centers", "radii"))
        sensor_centers, sensor_radii = (array(root, info, k) for k in ("sensor_centers", "sensor_radii"))
    verts = np.lib.format.open_memmap(dest / "vertices.npy", mode="w+", dtype="<f4", shape=(count, VERTICES, 3))
    observed_dtype = OBSERVED_DTYPES[args.dataset]
    offsets = np.zeros(count + 1, dtype="<i8")
    peak_mesh_error = 0.
    peak_sensor_error = 0.
    # Reserve a real NPY header before streaming the variable-length rows. Its
    # size is checked again before the final shape is written over the header.
    def header(f, n):
        np.lib.format.write_array_header_2_0(f, dict(descr=observed_dtype.str, fortran_order=False, shape=(n, 3)))
        return f.tell()
    with (dest / "source_xyz.npy").open("w+b") as xyz_out, (dest / "records.jsonl").open("w") as records:
        first_byte = header(xyz_out, 0)
        for start in range(0, count, args.batch_size):
            end = min(start + args.batch_size, count)
            body = np.asarray(meshes(start, end), dtype="<f4")
            if body.shape != (end-start, VERTICES, 3) or not np.isfinite(body).all():
                raise ValueError(f"Invalid mesh batch at {dest.name}/{start}")
            if root:
                expected = sampled[start:end] * radii[start:end, None, None] + centers[start:end, None, :]
                err = float(np.max(np.abs(body[:, selected] - expected)))
                peak_mesh_error = max(peak_mesh_error, err)
                if err > 2e-4:
                    raise ValueError(f"{dest.name}/{start}: decoded GT differs from archived vertices by {err:g} m")
            verts[start:end] = body
            for row in range(start, end):
                xyz, identity = observe(row)
                cloud = np.ascontiguousarray(xyz, dtype=observed_dtype)
                if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 2 or not np.isfinite(cloud).all():
                    raise ValueError(f"Invalid metric XYZ at {dest.name}/{row}")
                if root:
                    metric = cloud.astype(np.float64, copy=False)
                    center = metric.mean(0)
                    radius = np.linalg.norm(metric - center, axis=1).max()
                    err = max(float(np.max(np.abs(center-sensor_centers[row]))), float(abs(radius-sensor_radii[row])))
                    peak_sensor_error = max(peak_sensor_error, err)
                    if err > 2e-4:
                        raise ValueError(f"{dest.name}/{row}: observation frame differs from archived frame by {err:g} m")
                xyz_out.write(cloud.tobytes())
                offsets[row + 1] = offsets[row] + len(cloud)
                records.write(json.dumps(dict(source_index=int(source_indices[row]), **identity), separators=(",", ":")) + "\n")
            if start == 0 or end == count or end // 4096 > start // 4096:
                print(f"{args.dataset}/{dest.name}: {end}/{count}", flush=True)
        if xyz_out.tell() != first_byte + int(offsets[-1]) * 3 * observed_dtype.itemsize:
            raise ValueError("Unexpected length of the observation stream")
        xyz_out.seek(0)
        if header(xyz_out, int(offsets[-1])) != first_byte:
            raise ValueError("Unable to finalize the NPY header without moving its payload")
    verts.flush()
    np.save(dest / "source_offsets.npy", offsets, allow_pickle=False)
    per_frame = np.diff(offsets)
    result = dict(count=count, source_points=int(offsets[-1]), min_source_points=int(per_frame.min()),
                  max_source_points=int(per_frame.max()))
    if root:
        result.update(max_sampled_mesh_error_m=peak_mesh_error, max_sensor_frame_error_m=peak_sensor_error)
    return result


def upstream_metadata(args):
    if args.input is None or args.body_model_root is None or args.neutral_smpl is None:
        raise ValueError("Direct export requires --input, --body-model-root and --neutral-smpl")
    if args.dataset == "m4human":
        if args.projection is None:
            raise ValueError("M4Human requires --projection (the converted NPZ and its metadata.json)")
        config = body_manifest(args.body_model_root)
        descriptor = json.loads(args.projection.with_name("metadata.json").read_text())
        if (descriptor.get("input_vertex_count"), descriptor.get("output_vertex_count")) != (10475, 6890):
            raise ValueError("Expected an SMPL-X to SMPL correspondence")
        config["sampling_projection"] = dict(descriptor, path=str(args.projection))
        index = args.input / "indeces.pkl.gz"
        tables, _, positions = read_official_indices(index, return_source_indices=True)
        splits = {}
        for split, table in tables.items():
            centers, windows = temporal_window_plan(table)
            frame_ids = np.where(windows >= 0, table[np.maximum(windows, 0), 2], -1)
            splits[split] = dict(source_indices=positions[split][centers], indicators=table[centers],
                                 temporal_window_frame_ids=frame_ids)
        source_manifest = {"index_file": {"path": str(index), "sha256": sha256_file(index)}}
    else:
        if args.dataset == "sloper4d":
            config = sloper_body_model(args.body_model_root / "basicmodel_m_lbs_10_207_0_v1.1.0.pkl")
        else:
            config = {"assets": {}}
            for gender in ("male", "female"):
                path = args.body_model_root / f"SMPLH_{gender}.pkl"
                config["assets"][gender] = {"path": str(path), "sha256": sha256_file(path)}
        prefix = "n" if args.dataset == "sloper4d" else ""
        splits = {s: {"source_file": str(args.input / f"{prefix}{s}_data.npy")} for s in ("train", "test")}
        source_manifest = {}
    return dict(body_model=config, sampling={"template_asset": str(args.neutral_smpl),
                "template_asset_sha256": sha256_file(args.neutral_smpl)}, source_manifest=source_manifest, splits=splits)


def export(args):
    cache = args.cache_dir.expanduser().resolve() if args.cache_dir else None
    if cache:
        meta = json.loads((cache / "metadata.json").read_text())
        if meta.get("status") != "complete" or meta["dataset"].lower() != args.dataset:
            raise ValueError("Expected a complete clean cache for the requested dataset")
    else:
        meta = upstream_metadata(args)
    target = args.output.expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"Select a new output directory: {target}")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    target.parent.mkdir(parents=True, exist_ok=True)
    body = dict(meta["body_model"])
    assets = {}
    for gender, item in body["assets"].items():
        original = Path(item["path"])
        path = args.body_model_root / original.name if args.body_model_root else original
        assets[gender] = dict(item, path=str(verified_path(path, item["sha256"])))
    body["assets"] = assets
    sampling = meta["sampling"]
    template = verified_path(args.neutral_smpl or sampling["template_asset"], sampling["template_asset_sha256"])
    with template.open("rb") as fh:
        faces = np.array(pickle.load(fh, encoding="latin1")["f"], dtype="<i4", copy=True)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() != 0 or faces.max() != VERTICES-1:
        raise ValueError("Expected triangular faces on the 6890-vertex SMPL topology")
    selected = np.load(cache / "vertex_indices.npy", allow_pickle=False) if cache else None
    projection = None
    if args.dataset == "m4human":
        descriptor = dict(body.pop("sampling_projection"))
        if args.projection:
            descriptor["path"] = str(args.projection)
        projection = load_sampling_projection(descriptor)
    if args.dataset == "behave":
        model = create_vertex_reconstructor(Path(assets["male"]["path"]).parent, args.device)
    elif args.dataset == "m4human":
        model = BodyReconstructor(body, args.device)
    else:
        model = NativeBodyDecoder(body).to(args.device).requires_grad_(False).eval()
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=target.parent, prefix=target.name + "-build-") as tmp:
        m4source = None
        if args.dataset == "m4human":
            index = meta["source_manifest"]["index_file"]
            upstream = args.input or Path(index["path"]).parent
            verified_path(upstream / "indeces.pkl.gz", index["sha256"])
            m4source = stack.enter_context(closing(M4Source(upstream)))
        stage = Path(tmp) / "geometry"
        stage.mkdir()
        np.save(stage / "faces.npy", faces, allow_pickle=False)
        metadata = dict(format="repoint-observation-mesh-v1", dataset=args.dataset, units="m",
                        observed_dtype=OBSERVED_DTYPES[args.dataset].name,
                        topology="SMPL-6890", vertex_count=VERTICES, face_count=len(faces),
                        coordinate_frame="Archived measurement frame, in meters, before per-frame normalization.",
                        observation_protocol=PROTOCOL[args.dataset], splits={})
        for split, info in meta["splits"].items():
            if split not in ("train", "val", "test"):
                raise ValueError(f"Unexpected split {split}")
            with ExitStack() as scope:
                ids, observe, meshes = split_readers(scope, args, cache, info, model, projection, m4source)
                metadata["splits"][split] = write_split(stage/split, cache, info, args, ids, observe, meshes, selected)
        atomic_json(stage / "metadata.json", metadata)
        stage.rename(target)
    print(f"Exported {target}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(PROTOCOL))
    parser.add_argument("--cache-dir", type=Path, help="Optional completed legacy clean/ to verify all output against the historical run")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the portable geometry dataset")
    parser.add_argument("--input", type=Path, help="Upstream SS-HMR records directory or M4Human rf3dpose_all directory")
    parser.add_argument("--body-model-root", type=Path, help="Override local directory of the original licensed gendered model files")
    parser.add_argument("--neutral-smpl", type=Path, help="Relocated neutral SMPL v1.1 pickle for the triangle topology")
    parser.add_argument("--projection", type=Path, help="Relocated numeric SMPL-X-to-SMPL projection (M4Human)")
    parser.add_argument("--device", default="cpu", help="Body-decoding device (cpu or cuda)")
    parser.add_argument("--batch-size", type=int, default=32)
    export(parser.parse_args(argv))


if __name__ == "__main__":
    main()

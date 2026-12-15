"""Build 300- and 1,000-point compact training caches from split, decoded SMPL sequences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from repoint.datasets.cached_views import validate_cached_views
from repoint.datasets.mixed_cached_views import FORMAT as MIXED_FORMAT, RULE
from repoint.modules.body_fps_observation import generate_body_candidate_view
from repoint.modules.body_sampling import farthest_point_order, sha256_file
from repoint.modules.point_count_pair_storage import pair_dtype
from repoint.modules.pointcloud_degradation import config_digest
from repoint.modules.pose_array_degradation import generate_pose_array
from repoint.modules.synthetic_pair_storage import FORMAT
from repoint.modules.synthetic_sensor_preview import outward_vertex_normals


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def write_json(path, obj):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def stamp(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def read_sequences(manifest):
    rows = json.loads(manifest.read_text())["sequences"]
    sequences, seen_ids, groups, meshes = [], set(), {}, set()
    for row in rows:
        sequence_id, split = row["sequence_id"], row["split"]
        group = row["group_id"]
        if not all(isinstance(v, str) and v for v in (group, sequence_id)) or sequence_id in seen_ids:
            raise ValueError(f"Invalid or duplicate sequence ID: {sequence_id}")
        if split not in SPLITS or groups.setdefault(group, split) != split:
            raise ValueError(f"Invalid or overlapping split for {group}")
        seen_ids.add(sequence_id)
        paths = {k: (manifest.parent / row[k]).resolve()
                 for k in ("vertices", "root_orient", "frame_ids") if k in row}
        if paths["vertices"] in meshes:
            raise ValueError("Each vertices file must represent one unique sequence")
        meshes.add(paths["vertices"])
        vertices, orient = load_array(paths["vertices"]), load_array(paths["root_orient"])
        if (vertices.ndim != 3 or vertices.shape[1:] != (6890, 3) or orient.shape != (len(vertices), 3)
                or vertices.dtype.kind != "f" or orient.dtype.kind != "f"):
            raise ValueError(f"Expected float vertices [F,6890,3] and root_orient [F,3] in {sequence_id}")
        ids = load_array(paths["frame_ids"]) if "frame_ids" in paths else np.arange(len(vertices))
        if (ids.shape != (len(vertices),) or ids.dtype.kind not in "iu" or not len(ids)
                or ids[0] < 0 or np.any(ids[1:] <= ids[:-1])):
            raise ValueError(f"Expected strictly increasing nonnegative integer frame IDs in {sequence_id}")
        selected = int(np.count_nonzero(ids % 2 == 0))
        if not selected:
            continue
        sequences.append(dict(id=sequence_id, group=group, split=split, paths=paths, count=selected,
                              stamps={k:stamp(p) for k,p in paths.items()}))
    if not sequences or len(sequences) > 65536:
        raise ValueError("Expected 1 to 65536 nonempty sequences per cache")
    return sequences


def read_body(path):
    # The user supplies the neutral SMPL release from a trusted source.
    with path.open("rb") as f:
        model = pickle.load(f, encoding="latin1")
    template = np.asarray(model["v_template"], dtype=np.float64)
    weights = np.asarray(model["weights"])
    faces = np.asarray(model["f"], dtype=np.int32)
    if (template.shape != (6890, 3) or weights.shape != (6890, 24)
            or not np.isfinite(template).all() or not np.isfinite(weights).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= 6890):
        raise ValueError("Expected a neutral SMPL model with its original 6890-vertex topology")
    labels = weights.argmax(1)
    candidates = farthest_point_order(template, 2048, candidate_indices=np.flatnonzero(labels < 22), seed=17)
    return faces, labels, candidates, model["J_regressor"]


def extend_view(observed, anchors, prefix, seed, center, radius, target_m):
    """The N1000 schedule preserves the original N300 selections and cycles observed rows."""
    remaining = np.setdiff1d(np.arange(len(observed)), prefix, assume_unique=True)
    seed_bytes = hashlib.sha256(f"{seed}:point_count_extension_v1".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
    order = np.resize(np.r_[prefix, rng.permutation(remaining)], len(target_m))
    source = ((observed[order] - center) / radius).astype(np.float32)
    target = ((target_m.astype(np.float64) - center) / radius).astype(np.float32)
    _, perm = linear_sum_assignment(cdist(source.astype(np.float64), target.astype(np.float64), "sqeuclidean"))
    return source, target[perm], anchors[order], perm


def generate_pair(row, mode, mesh, body, front, joints, normals, sequence, frame, options):
    faces, labels, candidates, _ = body
    n = row["inputs"].shape[1]
    target_m = mesh[candidates[:n]].astype(np.float32)
    for view in range(4):
        if mode == "random_xyz":
            v = generate_body_candidate_view(mesh, faces, front, target_m[:300], sequence, frame, view,
                                             options, candidates, normals, noise_direction="random_xyz")
            retained, selected = v["retained"], v["selected"]
            anchors = v["visible_ids"][retained]
            raw = v["noisy"][retained]
            lookup = np.full(len(v["visible_ids"]), -1, dtype=np.int64)
            lookup[retained] = np.arange(len(retained))
            prefix = lookup[selected]
            masked = v["mask_center_local_id"]
            row["views"][view] = (v["seed"], v["retry_id"], v["camera"]["azimuth_deg"],
                v["camera"]["downward_pitch_deg"], v["mean_m"], v["std_m"], v["lengths_m"].mean(),
                v["lengths_m"].std(), len(v["visible_ids"]), len(retained), v["occlusion_enabled"],
                -1 if masked is None else v["visible_ids"][masked])
        else:
            v = generate_pose_array(mesh, target_m[:300], joints, labels, candidates, front, sequence, frame, view, options)
            # The historical extension reads its raw pose-array sidecar stored as float32.
            raw = v["raw_points"].astype(np.float32).astype(np.float64)
            anchors, prefix = v["anchor_vertex_ids"], v["selected"]
            stats = row["views"][view]
            stats["seed"] = v["seed"]
            stats["visible_count"] = stats["retained_count"] = len(raw)
            stats["mask_center_vertex"] = -1
        ep = v["endpoints"]
        row["centers"][view], row["radii"][view] = ep["center"], ep["radius"]
        if n == 300:
            values = ep["source"], ep["target"], anchors[prefix], ep["target_permutation"]
        else:
            values = extend_view(raw, anchors, prefix, v["seed"], ep["center"], ep["radius"], target_m)
        for key, value in zip(("inputs", "targets", "source_vertex_ids", "target_permutation"), values):
            row[key][view] = value


def generate_sequence(sequence_number, *, stage, modes, body, n, configs):
    number, sequence = sequence_number
    filename = f"shards/seq_{number:05d}.npy"
    marker = stage / f"done_{number:05d}.json"
    if marker.is_file():
        done = json.loads(marker.read_text())
        if all((loc / filename).is_file() and stamp(loc / filename) == done[mode] for mode,loc in modes.items()):
            return
    paths = sequence["paths"]
    if {k:stamp(p) for k,p in paths.items()} != sequence["stamps"]:
        raise ValueError(f"Input sequence changed: {sequence['id']}")
    vertices, rotations = load_array(paths["vertices"]), load_array(paths["root_orient"])
    ids = load_array(paths["frame_ids"]) if "frame_ids" in paths else np.arange(len(vertices))
    arrays = {mode:np.lib.format.open_memmap(loc / filename, mode="w+", dtype=pair_dtype(n),
                                             shape=(sequence["count"],)) for mode,loc in modes.items()}
    for j, src in enumerate(np.flatnonzero(ids % 2 == 0)):
        mesh = np.asarray(vertices[src], dtype=np.float64)
        if not np.isfinite(mesh).all() or not np.isfinite(rotations[src]).all():
            raise ValueError(f"Nonfinite frame {sequence['id']} / {ids[src]}")
        front = Rotation.from_rotvec(rotations[src]).apply([0., 0., 1.])
        normals = outward_vertex_normals(mesh, body[0])
        joints = np.asarray(body[3].dot(mesh)) if "pose_array" in modes else None
        for mode, arr in arrays.items():
            row = arr[j]
            row["record"] = (src, src, number, int(ids[src]), SPLITS.index(sequence["split"]))
            row["source_shard"] = number
            generate_pair(row, mode, mesh, body, front, joints, normals, sequence["id"], int(ids[src]), configs[mode])
    for arr in arrays.values():
        arr.flush()
    write_json(marker, {mode:stamp(loc / filename) for mode,loc in modes.items()})


def start_worker(stage, modes, body, n, configs):
    # The shared template and joint regressor are transferred once per process.
    global _worker
    _worker = partial(generate_sequence, stage=stage, modes=modes, body=body, n=n, configs=configs)


def process_sequence(sequence_number):
    _worker(sequence_number)


def publish_components(stage, sequences, modes, configs, identity, n, candidate_ids):
    rows = []
    splits, counts = {}, {}
    offset = 0
    for split in SPLITS:
        count = 0
        for i, seq in enumerate(sequences):
            if seq["split"] != split:
                continue
            indices = np.empty((seq["count"], 2), dtype=np.uint32)
            indices[:, 0], indices[:, 1] = i, np.arange(seq["count"])
            rows.append(indices)
            count += len(indices)
        splits[split] = {"offset":offset, "count":count, "index_file":"index.npy"}
        counts[split] = count
        offset += count
    index = np.concatenate(rows)
    components = []
    for mode, loc in modes.items():
        np.save(loc / "index.npy", index, allow_pickle=False)
        datasets = []
        for i, seq in enumerate(sequences):
            file = f"shards/seq_{i:05d}.npy"
            datasets.append(dict(name=seq["id"], group=seq["group"], file=file, count=seq["count"],
                                 stamp=stamp(loc / file)))
        config = dict(configs[mode], num_points=n, temporal_stride=2, cached_views_per_frame=4)
        metadata = dict(format=FORMAT, status="complete", scope="full", coordinate_protocol="source_frame_v1",
                        num_points=n, config=config, counts=counts, splits=splits, datasets=datasets,
                        target_vertex_indices=candidate_ids[:n].tolist(), index_sha256=sha256_file(loc / "index.npy"),
                        identity_sha256=config_digest([identity,mode]))
        write_json(loc / "metadata.json", metadata)
        components.append(dict(name=mode, root=mode, metadata_sha256=sha256_file(loc / "metadata.json")))
    if n == 1000:
        mixed_splits, offset = {}, 0
        for split in SPLITS:
            count = counts[split] * (1 if split == "train" else 2)
            mixed_splits[split] = {"offset":offset, "count":count}
            offset += count
        write_json(stage / "metadata.json", dict(format=MIXED_FORMAT, status="complete", scope="full",
            num_points=n, coordinate_protocol="source_frame_v1", weights=[0.5,0.5], selection=RULE,
            components=components, frame_counts=counts, counts={k:v["count"] for k,v in mixed_splits.items()},
            splits=mixed_splits, identity_sha256=config_digest([identity,components])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=("synthetic_300", "synthetic_1000"), required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON with one record per pre-split sequence")
    parser.add_argument("--neutral-smpl", type=Path, required=True, help="Trusted licensed neutral SMPL model pickle")
    parser.add_argument("--output", type=Path, help="Defaults to data/pretrain/<recipe>")
    parser.add_argument("--workers", type=int, default=1, help="Independent sequence workers")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = (args.output or ROOT / "data/pretrain" / args.recipe).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + ".working")
    lock = output.with_name("." + output.name + ".lock")
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        n = 300 if args.recipe == "synthetic_300" else 1000
        sequences = read_sequences(args.manifest.resolve())
        counts = {s:sum(row["count"] for row in sequences if row["split"] == s) for s in SPLITS}
        if not counts["train"] or not counts["val"] or n == 1000 and counts["train"] % 2:
            parser.error("Need nonempty train and val splits; the 1,000-point recipe requires an even number of training frames after stride")
        modes = {"random_xyz":stage} if n == 300 else {k:stage/k for k in ("random_xyz","pose_array")}
        configs = {mode:json.loads((ROOT / "configs/pretrain" / (mode+".json")).read_text()) for mode in modes}
        identity = config_digest(dict(recipe=args.recipe, manifest=sha256_file(args.manifest), asset=sha256_file(args.neutral_smpl),
            inputs=[row["stamps"] for row in sequences], config=configs,
            generator={p.name:sha256_file(p) for p in [
                Path(__file__), ROOT / "repoint/modules/body_fps_observation.py",
                ROOT / "repoint/modules/pose_array_degradation.py", ROOT / "repoint/modules/pointcloud_degradation.py",
                ROOT / "repoint/modules/body_sampling.py", ROOT / "repoint/modules/synthetic_sensor_preview.py",
                ROOT / "repoint/datasets/sensor_simulation.py"]}))
        if output.exists():
            if not (output/"preparation.json").is_file() or json.loads((output/"preparation.json").read_text())["identity"] != identity:
                parser.error("Output already exists with another identity; choose a new directory")
            validate_cached_views(output)
            print(output / "metadata.json")
            return
        stage.mkdir(exist_ok=True)
        plan = stage / "preparation.json"
        if plan.exists() and json.loads(plan.read_text())["identity"] != identity:
            parser.error("Partial cache belongs to another preparation; choose a new output directory")
        write_json(plan, dict(identity=identity, recipe=args.recipe, selected_frames=counts))
        for loc in modes.values():
            (loc / "shards").mkdir(parents=True, exist_ok=True)
        body = read_body(args.neutral_smpl)
        if args.workers == 1:
            for task in enumerate(sequences):
                generate_sequence(task, stage=stage, modes=modes, body=body, n=n, configs=configs)
        else:
            from multiprocessing import get_context
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                     initializer=start_worker, initargs=(stage, modes, body, n, configs)) as pool:
                for _ in pool.map(process_sequence, enumerate(sequences), chunksize=1):
                    pass
        publish_components(stage, sequences, modes, configs, identity, n, body[2])
        validate_cached_views(stage)
        for marker in stage.glob("done_*.json"):
            marker.unlink()
        stage.rename(output)
        print(output / "metadata.json")


if __name__ == "__main__":
    main()

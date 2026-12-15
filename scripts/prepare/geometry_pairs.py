"""Sample metric observations and complete SMPL meshes into paired Bridge training arrays."""
import argparse
import fcntl
from functools import partial
import json
import multiprocessing
from pathlib import Path
import tempfile

import numpy as np
import torch

from unipoint.datasets.paired import balanced_target_permutation, sensor_endpoint
from unipoint.datasets.target_matching import random_target_permutation, sinkhorn_barycentric_target
from unipoint.modules.body_sampling import _array_sha256, native_body_fps, sample_input_indices
from .matching import RANDOM_SEED, SINKHORN
from .source_frame import COORDINATE_PROTOCOL, atomic_json, sha256_file


DATASETS = {"behave": ("BEHAVE", 1000), "sloper4d": ("SLOPER4D", 2000), "m4human": ("M4Human", 500)}
TARGET_SEED = 17
MATCHING_METHODS = {"hungarian": "scipy.optimize.linear_sum_assignment",
                    "random_permutation": "fixed_seed_random_permutation",
                    "sinkhorn_ot": "balanced_log_domain_sinkhorn_barycentric"}


def template_indices(args, count):
    if args.vertex_indices is not None:
        ids = np.load(args.vertex_indices, allow_pickle=False)
        if (ids.shape != (count,) or ids.dtype.kind not in "iu" or np.any(ids >= 6890)
                or np.any(ids < 0) or len(np.unique(ids)) != count):
            raise ValueError(f"--vertex-indices must contain {count} distinct SMPL vertex IDs in [0, 6890)")
        return ids.astype(np.int64), {"method": "provided_vertex_indices",
                                     "input_sha256": sha256_file(args.vertex_indices)}
    fps_count = count if args.target_sampling == "fps" else 1
    ids, _, eligible, sampling = native_body_fps({"type": "smpl", "assets": {}}, fps_count,
                                                 seed=TARGET_SEED, neutral_asset=args.neutral_smpl)
    if args.target_sampling == "random":
        candidates = np.flatnonzero(eligible)
        if count > len(candidates):
            raise ValueError(f"Requested {count} target points from {len(candidates)} eligible body vertices")
        ids = np.random.default_rng(TARGET_SEED).permutation(candidates)[:count]
    return ids, {"method": args.target_sampling, "seed": TARGET_SEED,
                 "mask_rule": sampling["mask_rule"], "eligible_vertex_count": sampling["eligible_vertex_count"],
                 "template_asset_sha256": sampling["template_asset_sha256"],
                 "topology_sha256": sampling["topology_sha256"]}


def sample_observation(cloud, dataset, source_index, count, method):
    """Keep source sampling independent of the body and target matching."""
    if not np.isfinite(cloud).all():
        raise ValueError("Observation contains nonfinite coordinates")
    if dataset == "behave":
        # The reference Bridge recipe first draws a 1,024-point normalized support.
        # sensor_endpoint also handles cyclic repeats and the historical per-row seed.
        support, radius, center, _ = sensor_endpoint({"point_cloud": cloud.copy()}, ".", source_index, 1024)
        selected = sample_input_indices(support, count, method=method, seed=23, source_index=source_index)
        return support[selected], center, radius
    xyz = cloud.astype(np.float64, copy=False)
    if dataset == "sloper4d":
        xyz = xyz[np.abs(xyz).sum(axis=1) > 1e-6]
    if len(xyz) < 2:
        raise ValueError("An observation needs at least two valid points")
    center = xyz.mean(axis=0)
    radius = float(np.linalg.norm(xyz - center, axis=1).max())
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Observation has a degenerate normalization radius")
    normalized = (xyz - center) / radius
    # SLOPER4D selects FPS in metric space; M4Human selects on normalized radar.
    support = xyz if dataset == "sloper4d" else normalized
    selected = sample_input_indices(support, count, method=method, seed=23, source_index=source_index)
    return normalized[selected].astype(np.float32), center, radius


def match_points(target, source, mode, split, row, device):
    if mode == "sinkhorn_ot":
        source_batch = torch.from_numpy(source[None]).to(device)
        target_batch = torch.from_numpy(target[None]).to(device)
        matched, _ = sinkhorn_barycentric_target(source_batch, target_batch, **SINKHORN)
        return matched[0].cpu().numpy(), None
    if mode == "random_permutation":
        offset = 0 if split == "train" else 1_000_000_000
        order = random_target_permutation(len(source), RANDOM_SEED + offset + row)
    else:
        order = balanced_target_permutation(target, source)
    return target[order], order


def read_split(directory, count):
    def load(name):
        return np.load(directory / name, mmap_mode="r", allow_pickle=False)
    points = load("source_xyz.npy")
    offsets = load("source_offsets.npy")
    meshes = load("vertices.npy")
    if points.dtype not in (np.float32, np.float64) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{directory}: source_xyz.npy must be float32 or float64 [total_points,3]")
    if (offsets.dtype != np.int64 or offsets.shape != (count + 1,) or offsets[0] != 0
            or offsets[-1] != len(points) or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError(f"{directory}: offsets must partition source_xyz.npy into {count} nonempty observations")
    if meshes.dtype != np.float32 or meshes.shape != (count, 6890, 3):
        raise ValueError(f"{directory}: vertices.npy must be float32 [{count},6890,3] in SMPL vertex order")
    return points, offsets, meshes


def read_record_indices(directory, split, frames):
    indices = np.empty(frames, dtype=np.int64)
    with (directory / "records.jsonl").open() as records:
        for row in range(frames):
            line = records.readline()
            if not line:
                raise ValueError(f"{split}: records.jsonl ends at row {row}, expected {frames} records")
            record = json.loads(line)
            index = record.get("source_index") if isinstance(record, dict) else None
            if type(index) is not int or index < 0:
                raise ValueError(f"{split}/{row}: expected a nonnegative integer source_index")
            indices[row] = index
        if records.readline():
            raise ValueError(f"{split}: records.jsonl contains more than {frames} records")
    return indices


def write_pair_rows(args, dataset, split, ids, indices, points, offsets, meshes, source_out,
                    target_out, centers, radii, permutation_out, block):
    method = "body_uniform" if args.input_sampling == "fps" else "uniform_vertex"
    for row in range(*block):
        if not np.isfinite(meshes[row]).all():
            raise ValueError(f"{split}/{row}: nonfinite mesh vertices")
        source, center, radius = sample_observation(points[offsets[row]:offsets[row + 1]], dataset,
                                                    int(indices[row]), len(ids), method)
        target = ((meshes[row, ids].astype(np.float64) - center) / radius).astype(np.float32)
        if not np.isfinite(target).all():
            raise ValueError(f"{split}/{row}: normalized target overflows float32")
        target_out[row], order = match_points(target, source, args.matching, split, row, args.device)
        if permutation_out is not None:
            permutation_out[row] = order
        source_out[row], centers[row], radii[row] = source, center, radius


_pair_worker = None


def set_pair_worker(compute):
    global _pair_worker
    _pair_worker = compute


def run_pair_block(block):
    _pair_worker(block)


def write_split(args, input_root, stage, dataset, split, frames, ids):
    directory = input_root / split
    points, offsets, meshes = read_split(directory, frames)
    info = {"count": frames, "points_shape": [frames, len(ids), 3]}

    def output(field, suffix, shape, dtype):
        info[field] = f"{split}_{suffix}.npy"
        return np.lib.format.open_memmap(stage / info[field], mode="w+", dtype=dtype, shape=(frames, *shape))

    source_out = output("source_points_file", "source", (len(ids), 3), np.float32)
    target_out = output("points_file", "points", (len(ids), 3), np.float32)
    centers = output("sensor_centers_file", "sensor_centers", (3,), np.float64)
    radii = output("sensor_radii_file", "sensor_radii", (), np.float64)
    permutation_out = None
    if args.matching != "sinkhorn_ot":
        permutation_out = output("target_permutations_file", "target_permutations", (len(ids),), np.int64)
    indices = read_record_indices(directory, split, frames)
    block_size = min(16, (frames + args.workers - 1) // args.workers)
    blocks = [(i, min(i + block_size, frames)) for i in range(0, frames, block_size)]
    compute = partial(write_pair_rows, args, dataset, split, ids, indices, points, offsets, meshes,
                      source_out, target_out, centers, radii, permutation_out)
    # Sinkhorn uses PyTorch's device/thread pool; keep that execution in the
    # parent. CPU Hungarian/random workers share existing memory-mapped arrays,
    # write disjoint rows and retain the historical per-row seeds.
    if args.workers > 1 and args.matching != "sinkhorn_ot" and len(blocks) > 1:
        with multiprocessing.get_context("fork").Pool(min(len(blocks), args.workers),
                                                      initializer=set_pair_worker, initargs=(compute,)) as pool:
            for _ in pool.imap_unordered(run_pair_block, blocks):
                pass
    else:
        for block in blocks:
            compute(block)
    for array in (source_out, target_out, centers, radii, permutation_out):
        if array is not None:
            array.flush()
    hashes = {name: sha256_file(stage / name) for key, name in info.items() if key.endswith("_file")}
    return info, {"count": frames, "files_sha256": hashes, "records_sha256": sha256_file(directory / "records.jsonl")}


def build(args):
    root, destination = args.input.resolve(), args.output.resolve()
    if root == destination or root in destination.parents or destination in root.parents:
        raise ValueError("Choose separate, non-overlapping input and output directories")
    meta = json.loads((root / "metadata.json").read_text())
    dataset = meta.get("dataset")
    if meta.get("format") != "repoint-observation-mesh-v1" or meta.get("units") != "m" or dataset not in DATASETS:
        raise ValueError("Expected a metric repoint-observation-mesh-v1 package for behave, sloper4d or m4human")
    if args.dataset and args.dataset != dataset:
        raise ValueError(f"Requested dataset {args.dataset} differs from the input package ({dataset})")
    splits = meta.get("splits")
    if not isinstance(splits, dict) or not splits or set(splits) - {"train", "val", "test"}:
        raise ValueError("Expected one or more train, val or test splits in metadata.json")
    for split, desc in splits.items():
        if not isinstance(desc, dict) or type(desc.get("count")) is not int or desc["count"] < 1:
            raise ValueError(f"{split}: expected a positive record count")
    count = DATASETS[dataset][1] if args.num_points is None else args.num_points
    if not 1 <= count <= 6890:
        raise ValueError("Point count must be between 1 and 6890")
    faces = np.load(root / "faces.npy", mmap_mode="r", allow_pickle=False)
    if (faces.dtype.kind not in "iu" or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or np.any(faces < 0) or np.any(faces >= 6890)):
        raise ValueError("faces.npy must contain integer triangles indexing the SMPL vertices")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            raise FileExistsError(f"Choose a new Bridge output directory: {destination}")
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".geometry-pairs-") as tmp:
            stage = Path(tmp) / "bridge"
            stage.mkdir()
            ids, sampling = template_indices(args, count)
            if args.neutral_smpl and _array_sha256(faces.astype(np.int64)) != sampling["topology_sha256"]:
                raise ValueError("The neutral sampling template must share the geometry package's ordered mesh topology")
            np.save(stage / "vertex_indices.npy", ids, allow_pickle=False)
            sampling.update(vertex_indices_file="vertex_indices.npy", same_indices_for_every_record=True)
            matching = {"method": MATCHING_METHODS[args.matching], "inference_matching": False,
                        "bijection": args.matching != "sinkhorn_ot"}
            if args.matching == "sinkhorn_ot":
                matching.update(SINKHORN)
            if args.matching == "random_permutation":
                matching["seed"] = RANDOM_SEED
            manifest = {"format": "repoint-geometry-bridge-v1", "status": "complete",
                        "dataset": DATASETS[dataset][0], "num_points": count,
                        "coordinate_protocol": COORDINATE_PROTOCOL, "model_family": "schrodinger_bridge",
                        "normalization": {"name": "measured_center_max_radius", "unit": "meters"},
                        "source_sampling": {"method": args.input_sampling, "seed": 23},
                        "sampling": sampling, "target_matching": matching, "splits": {},
                        "geometry_metadata_sha256": sha256_file(root / "metadata.json"),
                        "validation_file": "validation.json"}
            validation = {"status": "complete", "vertex_indices_sha256": sha256_file(stage / "vertex_indices.npy"),
                          "faces_sha256": sha256_file(root / "faces.npy"), "splits": {}}
            for split, desc in splits.items():
                manifest["splits"][split], validation["splits"][split] = write_split(
                    args, root, stage, dataset, split, desc["count"], ids)
            atomic_json(stage / "validation.json", validation)
            manifest["validation_sha256"] = sha256_file(stage / "validation.json")
            atomic_json(stage / "metadata.json", manifest)
            stage.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Stage-one geometry package containing metadata.json")
    parser.add_argument("--output", type=Path, required=True, help="New Bridge cache, e.g. data/behave/bridge")
    parser.add_argument("--dataset", choices=DATASETS, help="Check the dataset recorded in the package")
    parser.add_argument("--num-points", type=int, help="Points per endpoint (BEHAVE 1000, SLOPER4D 2000, M4Human 500)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--neutral-smpl", type=Path, help="Licensed neutral SMPL template for fixed body FPS")
    group.add_argument("--vertex-indices", type=Path, help="NPY vector of exactly N distinct preselected SMPL vertex IDs")
    parser.add_argument("--input-sampling", choices=("fps", "random"), default="fps",
                        help="Measured-point sampling method (default: fps)")
    parser.add_argument("--target-sampling", choices=("fps", "random"), default="fps",
                        help="Select fixed IDs once on eligible neutral SMPL vertices (default: fps; seed 17)")
    parser.add_argument("--matching", choices=MATCHING_METHODS, default="hungarian", help="Target matching method")
    parser.add_argument("--device", default="cpu", help="PyTorch device for soft Sinkhorn matching")
    parser.add_argument("--workers", type=int, default=1,
                        help="CPU workers for Hungarian/random pairs; Sinkhorn uses one device process")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.vertex_indices is not None and args.target_sampling != "fps":
        parser.error("--target-sampling random requires --neutral-smpl; --vertex-indices already fixes the targets")
    build(args)


if __name__ == "__main__":
    main()

"""Rebuild the released regressor/evaluation cache from packaged geometry and fitted-body labels."""
import argparse
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

from .geometry_pairs import read_split, sample_observation
from .source_frame import atomic_json, sha256_file
from repoint.datasets.paired import sensor_endpoint


REFERENCE_FILE = Path(__file__).with_name("reference_benchmarks.json")
_WORKER = None


def require_digest(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"{path}: content differs from the released benchmark")
    return path


def read_labels(archive, reference, stage):
    require_digest(archive, reference["labels_sha256"])
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(reference["label_files"]):
            raise ValueError("Label package files differ from the benchmark manifest")
        for name, digest in reference["label_files"].items():
            if Path(name).name != name:
                raise ValueError(f"Invalid label filename: {name}")
            path = stage / name
            with z.open(name) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            require_digest(path, digest)
    return json.loads((stage / "descriptor.json").read_text())


def localize_body(body, root, projection):
    root = root.expanduser().resolve()
    body["root"] = str(root)
    for asset in body["assets"].values():
        path = root / asset.pop("name")
        asset["path"] = str(require_digest(path, asset["sha256"]))
    if "sampling_projection" in body:
        if projection is None:
            raise ValueError("M4Human requires --projection pointing at the converted SMPL-X to SMPL numeric NPZ")
        desc = body["sampling_projection"]
        desc["path"] = str(require_digest(projection.expanduser().resolve(), desc["sha256"]))
    elif projection is not None:
        raise ValueError("--projection applies only to M4Human")


def setup_worker(dataset, directory, stage, info, ids):
    global _WORKER
    n = info["count"]
    points, offsets, vertices = read_split(directory, n)
    names = ["centers", "radii", "source_indices", "sensor_centers", "sensor_radii", "points"]
    if dataset != "behave":
        names.append("sensor_points")
    arrays = {}
    for name in names:
        mode = "r+" if name in ("sensor_centers", "sensor_radii", "sensor_points", "points") else "r"
        arrays[name] = np.load(stage / info[name + "_file"], mmap_mode=mode, allow_pickle=False)
    _WORKER = dataset, points, offsets, vertices, ids, arrays


def generate_chunk(bounds):
    dataset, xyz, offsets, vertices, ids, arrays = _WORKER
    first, last = bounds
    # M4Human's mesh in the geometry archive is on the common SMPL topology. Its reference
    # clean center/radius, however, were computed on the native SMPL-X body.
    center = arrays["centers"][first:last]
    radius = arrays["radii"][first:last]
    target = (vertices[first:last][:, ids].astype(np.float64) - center[:, None]) / radius[:, None, None]
    if not np.isfinite(target).all() or (radius <= 0).any():
        raise ValueError(f"Invalid clean body coordinates at rows {first}:{last}")
    arrays["points"][first:last] = target.astype(np.float32)
    for i in range(first, last):
        cloud = xyz[offsets[i]:offsets[i + 1]]
        index = int(arrays["source_indices"][i])
        if dataset == "behave":
            # At test time BEHAVE draws directly from the full valid support
            # using the requested seed; the evaluator reads the geometry archive for this.
            _, measured_radius, measured_center, _ = sensor_endpoint(
                {"point_cloud": np.array(cloud, copy=True)}, ".", index, len(ids))
        else:
            source, measured_center, measured_radius = sample_observation(
                cloud, dataset, index, len(ids), "body_uniform")
            arrays["sensor_points"][i] = source
        arrays["sensor_centers"][i] = measured_center
        arrays["sensor_radii"][i] = measured_radius
    return last - first


def generate_split(dataset, geometry, stage, info, split, ids, workers):
    count, points = info["count"], len(ids)
    specs = {"points": (np.float32, (count, points, 3)),
             "sensor_centers": (np.float64, (count, 3)), "sensor_radii": (np.float64, (count,))}
    if dataset != "behave":
        specs["sensor_points"] = (np.float32, (count, points, 3))
    for key, (dtype, shape) in specs.items():
        name = f"{split}_{key}.npy"
        info[key + "_file"] = name
        np.lib.format.open_memmap(stage / name, mode="w+", dtype=dtype, shape=shape).flush()
    info["points_shape"] = [count, points, 3]
    directory = geometry / split
    source_indices = np.load(stage / info["source_indices_file"], mmap_mode="r", allow_pickle=False)
    with (directory / "records.jsonl").open() as stream:
        for i, index in enumerate(source_indices):
            if json.loads(stream.readline()).get("source_index") != int(index):
                raise ValueError(f"{split}/{i}: observation and fit refer to different records")
        if len(source_indices) != count or stream.readline():
            raise ValueError(f"{split}: geometry and fit counts disagree")
    worker_args = (dataset, directory, stage, info, ids)
    bounds = [(i, min(i + 64, count)) for i in range(0, count, 64)]
    if workers == 1:
        setup_worker(*worker_args)
        completed = sum(map(generate_chunk, bounds))
        global _WORKER
        _WORKER = None
    else:
        with multiprocessing.get_context("fork").Pool(workers, initializer=setup_worker, initargs=worker_args) as pool:
            completed = sum(pool.imap_unordered(generate_chunk, bounds))
    if completed != count:
        raise RuntimeError(f"Only {completed} of {count} rows generated")
    print(f"{dataset}/{split}: {completed} benchmark rows", flush=True)


def prepare(args):
    root, destination = args.geometry.expanduser().resolve(), args.output.expanduser().resolve()
    if root == destination or root in destination.parents or destination in root.parents:
        raise ValueError("Choose separate, non-overlapping geometry and clean directories")
    geom = json.loads((root / "metadata.json").read_text())
    dataset = geom["dataset"]
    if geom["format"] != "repoint-observation-mesh-v1" or geom["units"] != "m":
        raise ValueError("Expected a metric repoint geometry package")
    reference = json.loads(REFERENCE_FILE.read_text())[dataset]
    splits = set(geom["splits"] if args.splits is None else args.splits)
    if not splits or not splits <= set(geom["splits"]):
        raise ValueError(f"Available {dataset} splits: {', '.join(geom['splits'])}")
    if args.workers < 1:
        raise ValueError("Worker count must be positive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            raise FileExistsError(f"Choose a new clean cache output directory: {destination}")
        for name, digest in reference["geometry_files"].items():
            if "/" not in name or name.split("/")[0] in splits:
                require_digest(root / name, digest)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "clean"
            stage.mkdir()
            desc = read_labels(args.labels, reference, stage)
            if desc["format"] != "repoint-benchmark-v1" or desc["dataset"].lower() != dataset:
                raise ValueError("Label sidecar and packaged geometry disagree")
            localize_body(desc["body_model"], args.body_model_root, args.projection)
            ids = np.load(stage / "vertex_indices.npy", allow_pickle=False)
            if (ids.shape != (desc["num_points"],) or ids.dtype.kind not in "iu" or np.unique(ids).size != len(ids)
                    or ids.min() < 0 or ids.max() >= 6890):
                raise ValueError("Invalid reference target vertex indices")
            meta = {key: desc[key] for key in ("dataset", "num_points", "body_model", "splits",
                                                "source_manifest", "split_protocol", "temporal_fusion") if key in desc}
            meta.update(format_version=4, full_dataset=True, status="complete", prepared_splits=sorted(splits),
                        sampling={"vertex_indices_file": "vertex_indices.npy", "vertex_indices": ids.tolist()},
                        benchmark_reference={"format": desc["format"], "labels_sha256": reference["labels_sha256"],
                                             "geometry_metadata_sha256": reference["geometry_files"]["metadata.json"]})
            for split, info in meta["splits"].items():
                if info["count"] != geom["splits"][split]["count"]:
                    raise ValueError(f"{split}: observed record count differs from benchmark labels")
                if dataset == "behave":
                    directory = root / split
                    info["stage1_observations"] = {
                        key + "_file": os.path.relpath(directory / name, destination)
                        for key, name in (("xyz", "source_xyz.npy"), ("offsets", "source_offsets.npy"))}
                    fits = info["fits_file"]
                    info["source_file"] = fits
                    info["source_sha256"] = reference["label_files"][fits]
                else:
                    info["source_sha256"] = info["reference_source_sha256"]
                if split in splits:
                    generate_split(dataset, root, stage, info, split, ids, args.workers)
            atomic_json(stage / "metadata.json", meta)
            stage.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare", help="Build a clean/ cache for released checkpoints")
    for name in ("geometry", "labels", "body-model-root", "output"):
        build.add_argument("--" + name, required=True, type=Path)
    build.add_argument("--projection", type=Path, help="Licensed M4Human topology transfer (numeric NPZ)")
    build.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                       help="Materialize only these point arrays. Default: all available splits.")
    build.add_argument("--workers", type=int, default=4, help="CPU processes for reference measurement sampling")
    prepare(parser.parse_args(argv))


if __name__ == "__main__":
    main()

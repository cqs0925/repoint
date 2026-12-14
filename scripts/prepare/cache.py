"""Write clean caches and publish verified source-frame Bridge caches."""

import argparse
import copy
import fcntl
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .source_frame import atomic_json, prepare_source_frame_cache, sha256_file


def parser_for(dataset, count, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", required=True, type=Path, help="Directory containing the upstream dataset files")
    parser.add_argument("--neutral-smpl", required=True, type=Path, help="Neutral 6,890-vertex SMPL v1.1 pickle for fixed body FPS")
    parser.add_argument("--output", default=Path("data") / dataset, type=Path, help="Destination for clean/ and bridge/")
    parser.add_argument("--num-points", type=int, default=count, help=f"Input and target point count (default {count})")
    parser.add_argument("--batch-size", type=int, default=64, help="Body decoder batch size")
    parser.add_argument("--workers", type=int, default=4, help="CPU workers for Hungarian matching")
    parser.add_argument("--device", default="cuda", help="PyTorch body decoder device")
    return parser


def asset(path):
    path = Path(path).expanduser().resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def open_split(root, split, count, num_points, extra_specs=None):
    """Create mmap-backed arrays and their metadata file names."""
    specs = {
        "points": (np.float32, (num_points, 3)),
        "sensor_points": (np.float32, (num_points, 3)),
        "centers": (np.float64, (3,)), "radii": (np.float64, ()),
        "sensor_centers": (np.float64, (3,)), "sensor_radii": (np.float64, ()),
        "sensor_input_indices": (np.int64, (num_points,)), "source_indices": (np.int64, ()),
    }
    specs.update(extra_specs or {})
    info = {"count": count, "points_shape": [count, num_points, 3],
            "record_mapping_file": f"{split}_records.json"}
    arrays = {}
    for key, (dtype, shape) in specs.items():
        name = f"{split}_{key}.npy"
        info[key + "_file"] = name
        arrays[key] = np.lib.format.open_memmap(
            root / name, mode="w+", dtype=dtype, shape=(count, *shape))
    return info, arrays


def publish(args, identity, build):
    if min(args.num_points, args.workers, args.batch_size) < 1:
        raise ValueError("Point count, workers, and batch size must all be positive")
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    clean, paired = root / "clean", root / "paired"
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if clean.exists():
            metadata = json.loads((clean / "metadata.json").read_text())
            if metadata.get("preparation_inputs") != identity or metadata.get("status") != "complete":
                raise ValueError("Destination contains a different clean cache. Select another --output.")
        else:
            with tempfile.TemporaryDirectory(dir=root, prefix="prepare-") as tmp:
                stage = Path(tmp) / "clean"
                stage.mkdir()
                metadata = build(stage)
                metadata.update(preparation_inputs=identity, status="complete", full_dataset=True)
                atomic_json(stage / "metadata.json", metadata)
                stage.rename(clean)
        # The converter consumes a paired-cache descriptor and keeps measured rows
        # bitwise. Hard links make this staging step independent of dataset size.
        if not paired.exists():
            with tempfile.TemporaryDirectory(dir=root, prefix="prepare-") as tmp:
                stage = Path(tmp) / "paired"
                stage.mkdir()
                paired_meta = copy.deepcopy(metadata)
                os.link(clean / "vertex_indices.npy", stage / "vertex_indices.npy")
                for split, info in paired_meta["splits"].items():
                    sensor = info.pop("sensor_points_file")
                    info["source_points_file"] = f"{split}_source.npy"
                    info["source_points_shape"] = info["points_shape"]
                    os.link(clean / sensor, stage / info["source_points_file"])
                    for key, name in info.items():
                        if key.endswith("_file") and key not in {"source_file", "source_points_file"}:
                            os.link(clean / name, stage / name)
                paired_meta.update(source_clean_cache=str(clean),
                                   source_clean_metadata_sha256=sha256_file(clean / "metadata.json"),
                                   model_family="schrodinger_bridge")
                atomic_json(stage / "metadata.json", paired_meta)
                stage.rename(paired)
        prepare_source_frame_cache(clean, paired, root / "bridge", workers=args.workers, chunk_size=128)

"""Build the BEHAVE random-permutation or soft Sinkhorn target ablation."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from unipoint.datasets.target_matching import random_target_permutation, sinkhorn_barycentric_target
from .source_frame import atomic_json, sha256_file

RANDOM_SEED = 170023
SINKHORN = {"epsilon": 0.05, "iterations": 32}


def canonical_targets(target, permutation):
    """Undo the Hungarian row order to recover the original target vertex order."""
    order = np.argsort(permutation, axis=1)
    expected = np.broadcast_to(np.arange(target.shape[1]), permutation.shape)
    if not np.array_equal(np.take_along_axis(permutation, order, axis=1), expected):
        raise ValueError("Parent target assignment contains duplicate or missing vertices")
    return np.take_along_axis(target, order[:, :, None], axis=1)


def derive(parent, output, mode, device, batch_size):
    meta = json.loads((parent / "metadata.json").read_text())
    if (meta.get("dataset") != "BEHAVE" or meta.get("status") != "complete"
            or meta.get("coordinate_protocol") != "source_frame_v1"
            or meta.get("target_matching", {}).get("method") != "scipy.optimize.linear_sum_assignment"):
        raise ValueError("Parent must be a complete source-frame BEHAVE Hungarian Bridge cache")
    if output == parent or parent in output.parents or output in parent.parents:
        raise ValueError("Use a destination separate from the parent cache")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / (output.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(f"Select a new ablation directory: {output}")
        with tempfile.TemporaryDirectory(dir=output.parent, prefix="matching-") as tmp:
            stage = Path(tmp) / "cache"
            stage.mkdir()
            result = copy.deepcopy(meta)
            for key in ("completed_chunks", "elapsed_seconds", "chunk_size", "source_frame_conversion",
                        "preparation_fingerprint", "preparation_inputs"):
                result.pop(key, None)
            result["target_matching"] = (
                dict(method="fixed_seed_random_permutation", seed=RANDOM_SEED, bijection=True)
                if mode == "random_permutation" else
                dict(method="balanced_log_domain_sinkhorn_barycentric", **SINKHORN, bijection=False))
            result["target_matching"]["inference_matching"] = False
            result["target_definition"] = ("Source-frame clean points with a random bijection"
                                           if mode == "random_permutation" else
                                           "Row-conditional barycenters of a soft transport plan in the source frame")
            result["matching_ablation"] = dict(mode=mode, parent_cache=str(parent),
                                               parent_metadata_sha256=sha256_file(parent / "metadata.json"))
            result["validation_file"] = "validation.json"
            validation = {"status": "complete", "mode": mode, "splits": {}}
            filenames = {meta["sampling"]["vertex_indices_file"]}
            if "source_manifest_file" in meta:
                filenames.add(meta["source_manifest_file"])
            for split, info in result["splits"].items():
                original = meta["splits"][split]
                filenames.update(name for key, name in original.items()
                                 if key.endswith("_file") and key not in ("source_file", "points_file", "target_permutations_file"))
                source = np.load(parent / original["source_points_file"], mmap_mode="r")
                target = np.load(parent / original["points_file"], mmap_mode="r")
                perm = np.load(parent / original["target_permutations_file"], mmap_mode="r")
                if target.shape != source.shape or perm.shape != source.shape[:2]:
                    raise ValueError(f"Inconsistent parent {split} shapes")
                n = source.shape[1]
                out = np.lib.format.open_memmap(stage / info["points_file"], mode="w+", dtype=np.float32, shape=target.shape)
                if mode == "random_permutation":
                    ids = np.lib.format.open_memmap(stage / info["target_permutations_file"], mode="w+", dtype=np.int64, shape=perm.shape)
                else:
                    info.pop("target_permutations_file")
                for start in range(0, len(source), batch_size):
                    stop = min(start + batch_size, len(source))
                    canonical = canonical_targets(target[start:stop], perm[start:stop])
                    if mode == "random_permutation":
                        offset = 0 if split == "train" else 1_000_000_000
                        for i in range(start, stop):
                            order = random_target_permutation(n, RANDOM_SEED + offset + i)
                            ids[i] = order
                            out[i] = canonical[i - start, order]
                    else:
                        source_batch = torch.tensor(source[start:stop], device=device)
                        target_batch = torch.tensor(canonical, device=device)
                        matched, _ = sinkhorn_barycentric_target(source_batch, target_batch, **SINKHORN)
                        out[start:stop] = matched.cpu().numpy()
                    if not np.isfinite(out[start:stop]).all():
                        raise ValueError(f"Nonfinite {split} targets at row {start}")
                out.flush()
                if mode == "random_permutation":
                    ids.flush()
                validation["splits"][split] = dict(count=len(out), target_sha256=sha256_file(stage / info["points_file"]),
                                                     source_sha256=sha256_file(parent / info["source_points_file"]))
            for name in filenames:
                filename = Path(name)
                if filename.is_absolute() or ".." in filename.parts:
                    raise ValueError(f"Expected cache-local reference: {name}")
                (stage / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(parent / name, stage / name)
            for split, info in result["splits"].items():
                if sha256_file(stage / info["source_points_file"]) != validation["splits"][split]["source_sha256"]:
                    raise ValueError("Measured source changed during copying")
            atomic_json(stage / "validation.json", validation)
            atomic_json(stage / "metadata.json", result)
            stage.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("data/behave/bridge"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("random_permutation", "sinkhorn_ot"), required=True)
    parser.add_argument("--device", default="cuda", help="Sinkhorn device")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    derive(args.parent.resolve(), args.output.resolve(), args.mode, args.device, args.batch_size)


if __name__ == "__main__":
    main()

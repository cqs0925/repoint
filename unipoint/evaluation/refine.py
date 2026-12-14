"""Fit a body to each restored cloud saved by the public test command."""

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from unipoint.datasets.native import load_native_cache, validate_native_assets
from unipoint.evaluation.behave import METRIC_NAMES, atomic_json, load_test_cache, sha256_file
from unipoint.evaluation.body_metrics import body_errors
from unipoint.models.native_body import NativeBodyDecoder
from unipoint.models.smplh_regressor import SMPLHDecoder
from unipoint.modules.chamfer_fitting import (
    ChamferFittingConfig, MaxMixtureBodyPrior, fit_chamfer_body, regressor_chamfer_initialization,
)


DEFAULT_LR = {"behave": 5e-4, "sloper4d": 2e-4, "m4human": 1e-4}
PARAMETERS = ("pose_axis_angle", "betas", "trans", "scale", "normalization_center_m", "normalization_scale_m")


def read_json(path):
    return json.loads(path.read_text())


def tensor(array, device):
    return torch.from_numpy(np.array(array, copy=True)).to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DEFAULT_LR, required=True)
    for key in ("evaluation-dir", "cache-dir", "pose-prior", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, help="Override the dataset's reference learning rate")
    parser.add_argument("--nn-chunk-size", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    raw = args.evaluation_dir.resolve()
    cache_root = args.cache_dir.resolve()
    out = args.output_dir.resolve()
    if any(out == p or p in out.parents for p in (cache_root, raw)):
        parser.error("Use a separate output directory for refinement")
    config = ChamferFittingConfig(iterations=args.iterations, nn_chunk_size=args.nn_chunk_size, bidir=1,
                                  learning_rate=DEFAULT_LR[args.dataset] if args.learning_rate is None else args.learning_rate)
    identity = read_json(raw / "evaluation_identity.json")
    summary = read_json(raw / "summary.json")
    raw_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    condition = f"original_{identity['steps']}"
    count = summary["samples"]
    if (summary["status"] != "complete" or summary["identity_sha256"] != raw_sha
            or condition not in summary["conditions"] or count != identity["samples"]
            or identity["endpoint_frame"] != "source_frame_v1"):
        raise ValueError("Provide a completed, matching evaluation (full test or debug subset)")
    behave = args.dataset == "behave"
    cache = load_test_cache(cache_root) if behave else load_native_cache(cache_root, "test", hash_points=True)
    if (cache.metadata["dataset"].lower() != args.dataset
            or identity["cache_metadata_sha256"] != cache.identity["cache_metadata_sha256"]
            or not 1 <= count <= len(cache.indices)):
        raise ValueError("Evaluation and clean cache differ")
    device = torch.device(args.device)
    body = cache.metadata["body_model"]
    validate_native_assets(body)
    decoder = SMPLHDecoder(body["root"]) if behave else NativeBodyDecoder(body)
    decoder.to(device).eval().requires_grad_(False)
    prior = MaxMixtureBodyPrior(args.pose_prior, pose_dim=69 if args.dataset == "sloper4d" else 63)
    prior.to(device).eval().requires_grad_(False)
    npoints = cache.metadata["num_points"]
    joints = 52 if behave else decoder.num_pose_joints
    shapes = {"source_indices": (count,), "sensor_radii": (count,), "sensor_centers": (count, 3),
              "predicted_points": (count, npoints, 3), "pred_pose6d": (count, joints, 6),
              "pred_betas": (count, 10), "per_sample_metrics": (count, len(METRIC_NAMES))}
    arrays, hashes = {}, {}
    for key, shape in shapes.items():
        folder = raw if key in ("source_indices", "sensor_radii", "sensor_centers") else raw / condition
        file = folder / (key + ".npy")
        arrays[key] = np.load(file, allow_pickle=False, mmap_mode="r")
        if arrays[key].shape != shape:
            raise ValueError(f"Unexpected dimensions for {key}")
        hashes[key] = sha256_file(file)
    if not np.array_equal(arrays["source_indices"], cache.indices[:count]):
        raise ValueError("Saved row order differs from the clean cache")
    before = dict(zip(METRIC_NAMES, arrays["per_sample_metrics"].mean(axis=0)))
    if any(not np.isclose(before[k], summary["conditions"][condition]["mean"][k]) for k in METRIC_NAMES):
        raise ValueError("Saved pre-refinement metrics differ from the evaluation summary")
    out.mkdir(parents=True, exist_ok=True)
    run = {"dataset": args.dataset, "evaluation_identity_sha256": raw_sha, "condition": condition,
           "input_arrays_sha256": hashes, "pose_prior_sha256": sha256_file(args.pose_prior),
           "samples": count, "batch_size": args.batch_size, "fitting": asdict(config)}
    ids = tensor(cache.vertex_indices, device).long()
    with (out / ".refine.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = out / "identity.json"
        if marker.exists() and read_json(marker) != run:
            raise ValueError("Refinement output belongs to a different set of inputs or settings")
        atomic_json(marker, run)
        parts = out / "batches"
        parts.mkdir(exist_ok=True)
        totals = np.zeros(len(METRIC_NAMES), dtype=np.float64)
        for start in range(0, count, args.batch_size):
            stop = min(start + args.batch_size, count)
            rows = slice(start, stop)
            batch_file = parts / f"{start:07d}-{stop:07d}.npz"
            if not batch_file.exists():
                radius = arrays["sensor_radii"][rows, None, None]
                origin = arrays["sensor_centers"][rows]
                xyz = np.asarray(arrays["predicted_points"][rows], dtype=np.float64) * radius
                if behave:
                    xyz += origin[:, None]
                    origin = np.zeros_like(origin)
                points = tensor(xyz, device).float()
                genders = ([r["gender"] for r in cache.records[rows]] if behave
                           else tensor(cache.genders[rows], device).long())
                init = regressor_chamfer_initialization(points, tensor(arrays["pred_pose6d"][rows], device),
                    tensor(arrays["pred_betas"][rows], device), genders, decoder, ids)
                fitted = fit_chamfer_body(points, genders, decoder, prior, config, initial_parameters=init)
                with torch.no_grad():
                    if behave:
                        poses = np.stack([r["gt_pose"] for r in cache.records[rows]])
                        betas = np.stack([r["gt_shape"] for r in cache.records[rows]])
                    else:
                        poses, betas = cache.pose[rows], cache.betas[rows]
                    gt = decoder.from_parameters(tensor(poses, device).float(), tensor(betas, device).float(), genders)
                    errs = body_errors(fitted["vertices"], fitted["joints"], gt["raw_vertices"],
                                       gt["raw_joints"], expected_joints=None)
                metrics = np.stack([errs[k].cpu().numpy() for k in METRIC_NAMES], axis=1)
                batch = {k: fitted[k].cpu().numpy() for k in PARAMETERS}
                tmp = batch_file.with_suffix(".partial.npz")
                np.savez(tmp, source_indices=cache.indices[rows], metrics=metrics, input_origin_m=origin, **batch)
                tmp.replace(batch_file)
            with np.load(batch_file, allow_pickle=False) as saved:
                if (not np.array_equal(saved["source_indices"], cache.indices[rows])
                        or saved["metrics"].shape != (stop - start, len(METRIC_NAMES))
                        or not np.isfinite(saved["metrics"]).all()):
                    raise ValueError(f"Invalid refinement batch {batch_file}")
                totals += saved["metrics"].sum(axis=0, dtype=np.float64)
        result = {"status": "complete", "full_test": summary["full_test"], "samples": count, "condition": condition,
                  "metric_columns": list(METRIC_NAMES), "before": before, "after": dict(zip(METRIC_NAMES, totals / count))}
        atomic_json(out / "summary.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

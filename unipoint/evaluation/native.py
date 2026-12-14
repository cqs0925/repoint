"""Full unseen sensor -> bridge -> frozen native-body regressor evaluation.

Source-frame checkpoints reconstruct physical prediction size from the restored
cloud and the decoder's same fixed vertex subset. GT never constructs sensor
inference inputs.
Per-condition batch cursors survive scheduler time limits without recomputing
already committed rows. Debug runs are explicitly ineligible for final bundles.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

from unipoint.evaluation.body_metrics import body_errors
from unipoint.evaluation.cache_identity import validate_native_body, validate_regressor_cache
from unipoint.modules.geometry import SOURCE_FRAME_V1, bridge_endpoint_frame, prepare_regressor_cloud, body_from_cloud, source_frame_metric_protocol, regressor_input_normalization, regressor_evaluation_cloud
from unipoint.evaluation.behave import METRIC_NAMES, atomic_json, validate_completed_artifacts
from unipoint.models.native_body import NativeBodyDecoder, build_native_regressor
from unipoint.datasets.native import load_native_cache, sha256_file, validate_native_assets
from unipoint.models.factory import denoiser_from_checkpoint, process_type


def validate_native_training_budgets(cache_metadata, reg_checkpoint, uni_checkpoint):
    """Full tests require completion of the actual saved training budgets."""
    validate_completed_artifacts(uni_checkpoint, reg_checkpoint)


class NativeConditionWriter:
    def __init__(self, root, name, samples, points, pose_joints, identity_sha):
        self.name, self.samples, self.identity_sha = name, samples, identity_sha
        self.final, self.partial = root / name, root / ("." + name + ".partial")
        self.completed, self.cursor, self.arrays = False, 0, {}
        if self.final.exists():
            self.result = json.loads((self.final / "metrics.json").read_text())
            if self.result["identity_sha256"] != identity_sha or self.result["samples"] != samples:
                raise ValueError("Existing condition belongs to different evaluation")
            self.completed, self.cursor = True, samples
            return
        signature = {"identity_sha256": identity_sha, "samples": samples, "pose_joints": pose_joints}
        resume = self.partial.exists()
        if resume:
            if json.loads((self.partial / "identity.json").read_text()) != signature:
                raise ValueError("Partial condition belongs to different evaluation")
            self.cursor = json.loads((self.partial / "progress.json").read_text())["completed_samples"]
        else:
            self.partial.mkdir()
            atomic_json(self.partial / "identity.json", signature)
            atomic_json(self.partial / "progress.json", {"completed_samples": 0})
        shapes = {"per_sample_metrics": (samples, 3), "pred_pose6d": (samples, pose_joints, 6),
                  "pred_betas": (samples, 10)}
        if name != "clean":
            shapes["predicted_points"] = (samples, points, 3)
        for key, shape in shapes.items():
            path = self.partial / (key + ".npy")
            self.arrays[key] = (np.load(path, allow_pickle=False, mmap_mode="r+") if resume else
                               np.lib.format.open_memmap(path, mode="w+", shape=shape,
                                    dtype=np.float64 if key == "per_sample_metrics" else np.float32))
            if self.arrays[key].shape != shape:
                raise ValueError("Partial evaluation array shape changed")

    def write(self, first, last, prediction, cloud, metrics):
        if first != self.cursor:
            raise ValueError("Condition writes must preserve full split order")
        values = torch.stack([metrics[name] for name in METRIC_NAMES], dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise RuntimeError("Non-finite native body metrics")
        self.arrays["per_sample_metrics"][first:last] = values
        self.arrays["pred_pose6d"][first:last] = prediction["pose6d"].float().cpu().numpy()
        self.arrays["pred_betas"][first:last] = prediction["betas"].float().cpu().numpy()
        if "predicted_points" in self.arrays:
            self.arrays["predicted_points"][first:last] = cloud.float().cpu().numpy()
        # Flush arrays before advancing the atomic cursor. An interrupted batch
        # is overwritten on resume, never counted twice or excluded.
        for value in self.arrays.values():
            value.flush()
        self.cursor = last
        atomic_json(self.partial / "progress.json", {"completed_samples": last})

    def finish(self, description):
        if self.completed:
            return self.result
        if self.cursor != self.samples:
            raise ValueError("Cannot publish partial full-test metrics")
        values = self.arrays["per_sample_metrics"]
        if not np.isfinite(values).all():
            raise ValueError("Invalid completed metric array")
        result = {"condition": self.name, "samples": self.samples,
                  "identity_sha256": self.identity_sha, **description,
                  "mean": {key: float(values[:, i].mean(dtype=np.float64)) for i, key in enumerate(METRIC_NAMES)},
                  "median": {key: float(np.median(values[:, i])) for i, key in enumerate(METRIC_NAMES)},
                  "files": {key: str(self.final / (key + ".npy")) for key in self.arrays}}
        for value in self.arrays.values():
            value.flush()
            value._mmap.close()
        self.arrays.clear()
        atomic_json(self.partial / "metrics.json", result)
        os.replace(self.partial, self.final)
        self.result, self.completed = result, True
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--regressor-checkpoint", required=True)
    parser.add_argument("--unipoint-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--method", choices=("ddpm",), default="ddpm")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--bridge-predictions-archive", type=Path, help="Reuse verified full-test clouds from an existing evaluation archive")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.steps < 1 or args.seed < 0 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("Invalid sample, batch, step count or seed")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Run production evaluation on an allocated GPU")
    cache = load_native_cache(args.cache_dir, "test", hash_points=True)
    samples = len(cache.points) if args.max_samples is None else args.max_samples
    if samples > len(cache.points):
        parser.error("max samples exceeds test count")
    output = Path(args.output_dir).expanduser().resolve()
    if args.max_samples is not None:
        output /= f"debug_first_{samples:06d}"
    output.mkdir(parents=True, exist_ok=True)
    started, pause = time.monotonic(), {"signal": None}
    for signum in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(signum, lambda number, _: pause.update(signal=signal.Signals(number).name))
    reg_path, uni_path = (Path(path).expanduser().resolve() for path in
                          (args.regressor_checkpoint, args.unipoint_checkpoint))
    reg_artifact = torch.load(reg_path, map_location="cpu", weights_only=True)
    reg_checkpoint = reg_artifact.get("native_regressor", reg_artifact)
    uni_checkpoint = torch.load(uni_path, map_location="cpu", weights_only=True)
    if process_type(uni_checkpoint) != "schrodinger_bridge":
        raise ValueError("Native workflow requires a bridge checkpoint")
    bridge_endpoint_frame(uni_checkpoint)
    regressor_policy = regressor_input_normalization(reg_checkpoint)
    validate_regressor_cache(reg_checkpoint, cache)
    validate_native_body(reg_checkpoint["body_model"], cache.metadata["body_model"])
    if uni_checkpoint["num_points"] != cache.metadata["num_points"]:
        raise ValueError("Bridge and cache point counts differ")
    if args.max_samples is None and (reg_checkpoint.get("status") != "completed" or uni_checkpoint.get("completed") is not True
                                    or cache.metadata.get("full_dataset") is not True):
        raise ValueError("Full-test results require completed full-data training")
    if args.max_samples is None:
        validate_native_training_budgets(cache.metadata, reg_checkpoint, uni_checkpoint)
    validate_native_assets(cache.metadata["body_model"])
    decoder = NativeBodyDecoder(cache.metadata["body_model"]).to(device).eval().requires_grad_(False)
    regressor = build_native_regressor(reg_checkpoint).to(device).eval().requires_grad_(False)
    archived_bridge, replay_provenance = None, None
    if args.bridge_predictions_archive is not None:
        from unipoint.evaluation.archived_bridge import load_archived_bridge
        archived_bridge, replay_provenance = load_archived_bridge(
            args.bridge_predictions_archive, cache, sha256_file(uni_path), args.steps, args.seed)
        denoiser = None
    else:
        denoiser = denoiser_from_checkpoint(uni_checkpoint).to(device).eval().requires_grad_(False)
    use_amp = args.precision == "bf16" and device.type == "cuda"
    protocol = {
        "name": "native_source_frame_cloud_size_pelvis_aligned_v2", "dataset": cache.metadata["dataset"],
        "body_model": cache.metadata["body_model"]["type"],
        "split": cache.metadata.get("split_protocol", cache.metadata.get("split", {})),
        "joints": cache.metadata["body_model"]["joint_indices"],
        "joint_definition": cache.metadata["body_model"].get("joint_definition", "native_kinematic_joints"),
        "vertices": decoder.num_vertices, "model_type": "schrodinger_bridge",
        "mpjpe": "Mean Euclidean joint error in mm; each body's own pelvis translation removed",
        "mve": "Mean corresponding full-mesh vertex error in mm; each body's own pelvis removed",
        "pa_mpjpe": "Per-record proper SO(3) similarity alignment; reflection forbidden",
        "known_metadata": ["gender"], "regressor_frozen": True,
        "original_input_source": "original-sensor", "original_extra_gaussian_noise": False,
        "source_matching_at_inference": False, "precision": "bf16" if use_amp else "fp32",
    }
    protocol.update(source_frame_metric_protocol(regressor_policy))
    protocol["clean_condition"] = (
        ("Frozen regressor on own-cloud-normalized clean input; body physical size recovered "
             if regressor_policy == "own_cloud" else
             "Frozen regressor on unchanged prepared clean canonical input; body physical size recovered ") +
        "from known clean input with the same predicted vertex-subset rule as sensor conditions"
    )
    if cache.metadata.get("sensor_origin") == "synthetic_from_gt_mesh":
        protocol.update(original_input_source="synthetic_from_gt_mesh",
                        sensor_simulation=cache.metadata.get("sensor_simulation", {}),
                        gt_used_for_sensor_simulation=True,
                        source_matching_at_inference=False)
    identity = {**cache.identity, "samples": samples, "model_type": "schrodinger_bridge",
                "regressor_checkpoint": str(reg_path), "regressor_checkpoint_sha256": sha256_file(reg_path),
                "unipoint_checkpoint": str(uni_path), "unipoint_checkpoint_sha256": sha256_file(uni_path),
                "body_assets": cache.metadata["body_model"]["assets"], "seed": args.seed,
                "steps": args.steps, "method": args.method, "protocol": protocol}
    identity.update(endpoint_frame=SOURCE_FRAME_V1,
                    physical_size_protocol=protocol["physical_size_protocol"])
    if cache.metadata.get("raw_input_sampling"):
        identity["cached_sensor_sampling"] = {
            "raw_input_sampling": cache.metadata["raw_input_sampling"],
            "target_sampling_policy": cache.metadata["sampling"]["sampling_policy"]}
    if regressor_policy == "own_cloud":
        identity["regressor_input_normalization"] = regressor_policy
    if replay_provenance is not None:
        identity["reused_bridge_predictions"] = replay_provenance
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity_path = output / "evaluation_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Evaluation output belongs to different inputs/settings")
    atomic_json(identity_path, identity)
    for name, value in (("source_indices", cache.indices), ("sensor_radii", cache.sensor_radii),
                        ("sensor_centers", cache.sensor_centers)):
        np.save(output / (name + ".npy"), value[:samples], allow_pickle=False)
    results = {}
    vertex_ids = torch.as_tensor(cache.vertex_indices, device=device, dtype=torch.long)
    max_point_error, max_radius_error = 0.0, 0.0
    for name in ("clean", "original_input", f"original_{args.steps}"):
        writer = NativeConditionWriter(output, name, samples, cache.metadata["num_points"],
                                       decoder.num_pose_joints, identity_sha)
        while writer.cursor < samples:
            if pause["signal"]:
                atomic_json(output / "status_bridge.json", {"status": "paused", "signal": pause["signal"],
                            "condition": name, "completed_samples": writer.cursor, "samples": samples})
                return 75
            first, last = writer.cursor, min(writer.cursor + args.batch_size, samples)
            def tensor(values, dtype=torch.float32):
                return torch.from_numpy(np.array(values[first:last], copy=True)).to(device=device, dtype=dtype)
            clean, source = tensor(cache.points), tensor(cache.sensor_points)
            genders, pose, betas = tensor(cache.genders, torch.long), tensor(cache.pose), tensor(cache.betas)
            gt_radius = tensor(cache.radii, torch.float64)[:, None, None]
            input_radius = gt_radius if name == "clean" else tensor(cache.sensor_radii, torch.float64)[:, None, None]
            with torch.no_grad():
                target = decoder.from_parameters(pose, betas, genders)
                point_error = float((target["vertices"][:, vertex_ids] - clean).abs().max())
                radius_error = float((target["radius"].double() - gt_radius.flatten()).abs().max())
                max_point_error, max_radius_error = max(max_point_error, point_error), max(max_radius_error, radius_error)
                if point_error > 5e-5 or radius_error > 5e-5:
                    raise ValueError(f"Native decoder does not reproduce cached GT: {point_error}, {radius_error}")
                with (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else nullcontext()):
                    cloud = clean if name == "clean" else source
                    if name.startswith("original_") and name != "original_input":
                        if archived_bridge is not None:
                            cloud = tensor(archived_bridge)
                        else:
                            cloud = denoiser.sample(source, steps=args.steps, method=args.method, start_time=0,
                                                   noise_seeds=[args.seed + int(i) for i in cache.indices[first:last]])
                    regressor_cloud = cloud.float()
                    regressor_cloud = regressor_evaluation_cloud(
                        regressor_cloud, regressor_policy, clean=name == "clean")
                    prediction = regressor(regressor_cloud, genders)
                prediction = {key: value.float() for key, value in prediction.items()}
                decoded = decoder(prediction, genders)
                physical_body = body_from_cloud(decoded, cloud, input_radius, vertex_ids)
                metrics = body_errors(
                    physical_body["vertices"], physical_body["joints"],
                    target["raw_vertices"].double(), target["raw_joints"].double(),
                    expected_joints=None,
                )
                writer.write(first, last, prediction, cloud, metrics)
            if first == 0 or last == samples or (last // args.batch_size) % 20 == 0:
                status = {"status": "running", "condition": name, "completed_samples": last,
                          "samples": samples, "identity_sha256": identity_sha,
                          "elapsed_seconds": time.monotonic() - started}
                atomic_json(output / "status_bridge.json", status)
                print(json.dumps(status), flush=True)
        description = {"input": name, "paired": True, "regressor_frozen": True,
                       "extra_gaussian_noise": False, "model_type": "schrodinger_bridge"}
        description.update(coordinate_protocol=SOURCE_FRAME_V1,
                           physical_size_protocol=protocol["physical_size_protocol"])
        if name not in ("clean", "original_input"):
            description.update(steps=args.steps, method=args.method, start_time=0, end_time=1,
                               network_evaluations=0 if archived_bridge is not None else args.steps,
                               reused_bridge_predictions=archived_bridge is not None)
        results[name] = writer.finish(description)
    full_test = args.max_samples is None and cache.metadata.get("full_dataset") is True
    summary = {"status": "complete", "samples": samples, "full_test": full_test,
               "dataset": cache.metadata["dataset"], "identity_sha256": identity_sha,
               "protocol": protocol, "conditions": results, "missing_conditions": [],
               "clean_regressor_floor": results["clean"]["mean"],
               "gt_cache_check": {"max_abs_canonical_point_error": max_point_error,
                                  "max_abs_radius_error_m": max_radius_error}}
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "status_bridge.json", {"status": "complete", "samples": samples,
                "full_test": full_test, "elapsed_seconds": time.monotonic() - started})
    print(json.dumps({"status": "complete", "samples": samples,
                      "means": {name: value["mean"] for name, value in results.items()}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

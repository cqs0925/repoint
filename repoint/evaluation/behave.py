"""Evaluate paired BEHAVE bridge restoration through a frozen SMPL-H regressor.

The clean condition measures the regressor's reconstruction floor. The bridge
condition compares observed sensor inputs and restored endpoints using the
same frozen body model, physical scales and held-out body metrics.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from repoint.datasets.behave import load_fit_records
from repoint.datasets.paired import sensor_endpoint
from repoint.evaluation.body_metrics import body_errors
from repoint.evaluation.cache_identity import validate_regressor_cache
from repoint.modules.geometry import SOURCE_FRAME_V1, bridge_endpoint_frame, prepare_regressor_cloud, body_from_cloud, source_frame_metric_protocol, regressor_input_normalization, regressor_evaluation_cloud
from repoint.models.bridge import RestorationBridge
from repoint.models.factory import denoiser_from_checkpoint, process_type, default_method, network_evaluations
from repoint.models.smplh_regressor import PointNetSMPLHRegressor, RegressorConfig, SMPLHDecoder


METRIC_NAMES = ("mpjpe_mm", "pa_mpjpe_mm", "mve_mm")
PARAMETER_SHAPES = {"gt_pose": (156,), "gt_shape": (10,), "camLoc": (3,)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def evaluation_digest(path, expected):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != expected:
            historical = dict(expected)
            for suffix in ("checkpoint", "checkpoint_sha256"):
                historical["unipoint_" + suffix] = historical.pop("repoint_" + suffix)
            if saved != historical:
                raise ValueError("Output directory contains a different evaluation identity")
    else:
        saved = expected
        atomic_json(path, saved)
    # Condition outputs and refinement hash the exact keys used by the original test.
    return hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()


def evaluation_args(argv):
    """Normalize the checkpoint flag accepted by the original evaluation CLI."""
    old = "--unipoint-checkpoint"
    return [arg.replace(old, "--repoint-checkpoint", 1) if arg == old or arg.startswith(old + "=") else arg
            for arg in (sys.argv[1:] if argv is None else argv)]


def parameter_digest(record: dict) -> str:
    # Match the preparation manifest exactly, including the original dtype.
    digest = hashlib.sha256(str(record["gender"]).encode("utf-8") + b"\0")
    for field in PARAMETER_SHAPES:
        value = np.ascontiguousarray(record[field])
        digest.update(field.encode("ascii") + b"\0")
        digest.update(value.dtype.str.encode("ascii") + b"\0")
        digest.update(json.dumps(value.shape).encode("ascii") + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass
class TestCache:
    root: Path
    metadata: dict
    points: np.ndarray
    radii: np.ndarray
    indices: np.ndarray
    vertex_indices: np.ndarray
    records: np.ndarray
    identity: dict
    stage1_observations: tuple[np.ndarray, np.ndarray] | None = None


def load_test_cache(root: Path) -> TestCache:
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "complete" or metadata.get("dataset") != "BEHAVE":
        raise ValueError("Expected a complete prepared BEHAVE cache")
    split = metadata["splits"]["test"]
    source = (root / split["source_file"]).resolve()
    source_sha = sha256_file(source)
    if source_sha != split["source_sha256"]:
        raise ValueError("Test source parameters changed since cache preparation")
    records = load_fit_records(source)
    count, points_count = split["count"], metadata["num_points"]
    if records.shape != (count,):
        raise ValueError("Source parameters no longer match the full test count")
    points_path, radius_path = root / split["points_file"], root / split["radii_file"]
    indices_path, mapping_path = root / split["source_indices_file"], root / split["record_mapping_file"]
    points = np.load(points_path, mmap_mode="r", allow_pickle=False)
    radii = np.load(radius_path, mmap_mode="r", allow_pickle=False)
    indices = np.load(indices_path, allow_pickle=False)
    vertices_path = root / metadata["sampling"]["vertex_indices_file"]
    vertex_indices = np.load(vertices_path, allow_pickle=False)
    mapping = json.loads(mapping_path.read_text())
    if points.shape != (count, points_count, 3) or points.dtype != np.float32:
        raise ValueError("Test points must match the prepared [S,N,3] float32 cache")
    if radii.shape != (count,) or not np.isfinite(radii).all() or not (radii > 0).all():
        raise ValueError("Test full-mesh radii must be finite, positive, and match every record")
    if indices.shape != (count,) or not np.array_equal(indices, np.arange(count)):
        raise ValueError("Evaluation preserves every test source record in its original order")
    if vertex_indices.shape != (points_count,) or not np.array_equal(
        vertex_indices, metadata["sampling"]["vertex_indices"]
    ):
        raise ValueError("Cached vertex identities disagree with the preparation metadata")
    if len(mapping) != count:
        raise ValueError("Record manifest does not contain the complete test split")
    for index, (record, manifest) in enumerate(zip(records, mapping)):
        if not isinstance(record, dict) or record.get("gender") not in ("male", "female"):
            raise ValueError(f"Invalid source record {index}")
        for field, shape in PARAMETER_SHAPES.items():
            value = np.asarray(record[field])
            if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise ValueError(f"Invalid {field} in source record {index}")
        if (manifest["cache_index"] != index or manifest["source_index"] != index
                or manifest["gender"] != record["gender"]
                or manifest["parameter_sha256"] != parameter_digest(record)):
            raise ValueError(f"Cache/source parameter mapping disagrees at record {index}")
    identity = {
        "cache_metadata_sha256": sha256_file(metadata_path),
        "source_file": str(source), "source_sha256": source_sha,
        "points_sha256": sha256_file(points_path), "radii_sha256": sha256_file(radius_path),
        "source_indices_sha256": sha256_file(indices_path),
        "record_mapping_sha256": sha256_file(mapping_path),
        "vertex_indices_sha256": sha256_file(vertices_path),
        "full_test_count": count, "num_points": points_count,
    }
    cache = TestCache(root, metadata, points, radii, indices, vertex_indices, records, identity)
    if "stage1_observations" in split:
        files = split["stage1_observations"]
        xyz_path, offsets_path = (root / files[key] for key in ("xyz_file", "offsets_file"))
        xyz = np.load(xyz_path, allow_pickle=False, mmap_mode="r")
        offsets = np.load(offsets_path, allow_pickle=False, mmap_mode="r")
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype != np.float32
                or offsets.dtype != np.int64 or offsets.shape != (count + 1,)
                or offsets[0] != 0 or offsets[-1] != len(xyz) or np.any(np.diff(offsets) <= 0)):
            raise ValueError("Invalid saved BEHAVE observations or row offsets")
        cache.stage1_observations = xyz, offsets
        identity["stage1_observations_sha256"] = sha256_file(xyz_path)
        identity["stage1_offsets_sha256"] = sha256_file(offsets_path)
    if metadata.get("sensor_sampling_method") == "nested_input_sampling_v1":
        _cached_sensor_arrays(cache)
    return cache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regressor-checkpoint", required=True)
    parser.add_argument("--repoint-checkpoint", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--method", choices=("ddpm",), default="ddpm")
    parser.add_argument("--input-source", choices=("original-sensor",), default="original-sensor")
    parser.add_argument("--sampling-start-time", type=float, choices=(0.0,), default=0.0)
    parser.add_argument("--mode", choices=("bridge", "clean"), default="bridge")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--max-samples", type=int, help="First N records, in a separate debug output directory")
    parser.add_argument("--precision", choices=("float32", "bf16"), default="bf16")
    parser.add_argument("--bridge-predictions-archive", type=Path,
                        help="Reuse verified full-test Bridge clouds with a new frozen regressor")
    parser.add_argument("--replace-joint-regressor", action="store_true",
                        help="Explicit independent-regressor ablation on verified archived joint-Bridge clouds")
    return parser


@torch.inference_mode()
def integrate_from_time(denoiser: RestorationBridge, state: torch.Tensor,
                        start_time: float, steps: int, method: str | None = None,
                        noise_seeds: list[int] | None = None) -> torch.Tensor:
    """Use the bridge sampler with optional independent per-record noise seeds."""
    return denoiser.sample(state, steps=steps, method=method or default_method(denoiser),
                           start_time=start_time, noise_seeds=noise_seeds)


def _cached_sensor_arrays(cache: TestCache):
    """Bind new sampling experiments to their independently prepared sensor rows."""
    if hasattr(cache, "_sensor_arrays"):
        return cache._sensor_arrays
    source = Path(cache.identity["source_file"]).resolve()
    matches = [(name, info) for name, info in cache.metadata["splits"].items()
               if (cache.root / info["source_file"]).resolve() == source]
    if len(matches) != 1:
        raise ValueError("Cannot identify the independently prepared sensor split")
    split, info = matches[0]
    count, points_count = len(cache.indices), cache.metadata["num_points"]
    arrays, hashes = {}, {}
    for key, shape in (("points", (count, points_count, 3)), ("radii", (count,)),
                       ("centers", (count, 3))):
        filename = info["sensor_" + key + "_file"]
        path = (cache.root / filename).resolve()
        if not path.is_relative_to(cache.root.resolve()):
            raise ValueError("Prepared sensor path leaves its clean cache")
        digest = sha256_file(path)
        if digest != info["sensor_" + key + "_sha256"]:
            raise ValueError("Independently prepared sensor SHA changed")
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.shape != shape or value.dtype.kind != "f":
            raise ValueError("Prepared sensor shape/dtype disagrees")
        if key == "points" and value.dtype != np.float32:
            raise ValueError("Prepared sensor points must be float32")
        if not np.isfinite(value).all() or (key == "radii" and not (value > 0).all()):
            raise ValueError("Prepared sensor geometry must be finite with positive radius")
        arrays[key], hashes[key] = value, digest
    cache.identity["cached_sensor_sampling"] = {
        "protocol": "nested_input_sampling_v1", "split": split,
        "sampling_policy": cache.metadata["sampling"]["sampling_policy"],
        "source_seed": cache.metadata["sampling"]["source_seed"], "sha256": hashes,
    }
    if cache.metadata.get("raw_input_sampling"):
        cache.identity["cached_sensor_sampling"].update(
            raw_input_sampling=cache.metadata["raw_input_sampling"],
            target_sampling_policy=cache.metadata["sampling"]["sampling_policy"])
    cache._sensor_arrays = arrays
    return arrays


def original_sensor_cloud(cache: TestCache, index: int, seed: int) -> tuple[np.ndarray, float, np.ndarray, dict]:
    """Normalize only valid measured input points; never use a GT body scale."""
    if cache.metadata.get("sensor_sampling_method") == "nested_input_sampling_v1":
        if seed != cache.metadata["sampling"]["source_seed"]:
            raise ValueError("Prepared nested sensor selection requires its frozen source seed")
        arrays = _cached_sensor_arrays(cache)
        radius, center = float(arrays["radii"][index]), np.array(arrays["centers"][index], copy=True)
        provenance = {"source_index": int(cache.indices[index]), "prepared_sensor_input": True,
                      "input_radius_m": radius, "input_center_m": center.tolist(),
                      "sampling": cache.identity["cached_sensor_sampling"],
                      "gt_used_to_construct_sensor": False}
        return np.array(arrays["points"][index], copy=True), radius, center, provenance
    if cache.stage1_observations is not None:
        xyz, offsets = cache.stage1_observations
        measured = np.array(xyz[offsets[index]:offsets[index + 1]], copy=True)
        points, radius, center, provenance = sensor_endpoint(
            {"point_cloud": measured}, cache.identity["source_file"],
            int(cache.indices[index]), cache.points.shape[1], seed)
        provenance.pop("embedded_in_source_parameters")
        provenance["stage1_observation"] = True
        return points, radius, center, provenance
    return sensor_endpoint(cache.records[index], cache.identity["source_file"],
                           int(cache.indices[index]), cache.points.shape[1], seed)


class ConditionWriter:
    def __init__(self, root: Path, name: str, samples: int, points: int, identity_sha: str):
        self.final = root / name
        self.partial = root / f".{name}.partial"
        self.name, self.samples, self.identity_sha = name, samples, identity_sha
        self.completed = False
        if self.final.exists():
            result = json.loads((self.final / "metrics.json").read_text())
            if result.get("identity_sha256") != identity_sha or result.get("samples") != samples:
                raise ValueError(f"Existing condition {name} belongs to a different evaluation")
            self.completed = True
            self.result = result
            return
        if self.partial.exists():
            previous = json.loads((self.partial / "identity.json").read_text())
            if previous != {"identity_sha256": identity_sha, "samples": samples}:
                raise ValueError(f"Partial condition {name} belongs to a different evaluation")
            shutil.rmtree(self.partial)
        self.partial.mkdir()
        atomic_json(self.partial / "identity.json", {"identity_sha256": identity_sha, "samples": samples})
        shapes = {"per_sample_metrics": (samples, 3), "pred_pose6d": (samples, 52, 6),
                  "pred_betas": (samples, 10)}
        if name != "clean":
            shapes["predicted_points"] = (samples, points, 3)
        self.arrays = {
            key: np.lib.format.open_memmap(self.partial / f"{key}.npy", mode="w+",
                dtype=np.float64 if key == "per_sample_metrics" else np.float32, shape=shape)
            for key, shape in shapes.items()
        }

    def write(self, first: int, last: int, prediction: dict,
              cloud: torch.Tensor, metrics: dict[str, torch.Tensor]) -> None:
        values = torch.stack([metrics[name] for name in METRIC_NAMES], dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite body errors in {self.name}")
        self.arrays["per_sample_metrics"][first:last] = values
        for field, target in (("pose6d", "pred_pose6d"), ("betas", "pred_betas")):
            self.arrays[target][first:last] = prediction[field].float().cpu().numpy()
        if "predicted_points" in self.arrays:
            self.arrays["predicted_points"][first:last] = cloud.float().cpu().numpy()

    def finish(self, description: dict) -> dict:
        if self.completed:
            return self.result
        values = self.arrays["per_sample_metrics"]
        if not np.isfinite(values).all():
            raise RuntimeError(f"Incomplete metrics for {self.name}")
        result = {"condition": self.name, "samples": self.samples,
                  "identity_sha256": self.identity_sha, **description,
                  "mean": {name: float(values[:, index].sum(dtype=np.float64) / self.samples)
                           for index, name in enumerate(METRIC_NAMES)},
                  "median": {name: float(np.median(values[:, index]))
                             for index, name in enumerate(METRIC_NAMES)},
                  "files": {key: str(self.final / f"{key}.npy") for key in self.arrays}}
        for array in self.arrays.values():
            array.flush()
            array._mmap.close()
        self.arrays.clear()
        atomic_json(self.partial / "metrics.json", result)
        os.replace(self.partial, self.final)
        self.result, self.completed = result, True
        return result


def validate_completed_regressor(checkpoint: dict) -> None:
    """Require a finished auxiliary model, independent of its chosen epoch count."""
    epoch = checkpoint.get("epoch")
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Full-test evaluation requires a completed regressor with a positive epoch")
    if checkpoint.get("completed") is False:
        raise ValueError("Regressor training is incomplete")
    if checkpoint.get("status") not in (None, "completed"):
        raise ValueError("Regressor training is incomplete")
    if checkpoint.get("completed") is not True and checkpoint.get("status") != "completed":
        raise ValueError("Regressor completion status is missing")
    if checkpoint.get("next_batch", 0) != 0:
        raise ValueError("Regressor checkpoint is partway through an epoch")
    for key in ("config", "training_config"):
        target = checkpoint.get(key, {}).get("training", {}).get("epochs")
        if target is not None and (type(target) is not int or target != epoch):
            raise ValueError("Regressor has not completed its configured epochs")


def validate_completed_bridge(bridge: dict) -> None:
    """Require a final trained Bridge, or a verified unchanged frozen parent EMA."""
    adaptation = bridge.get("adaptation", {})
    frozen = isinstance(adaptation, dict) and adaptation.get("mode") == "frozen"
    if any(bridge.get(key, {}).get("adaptation", {}).get("mode") == "frozen" for key in ("config", "training_config")) and not frozen:
        raise ValueError("Frozen training configuration lacks matching adaptation metadata")
    if (bridge.get("completed") is not True
            or type(bridge.get("epoch")) is not int or bridge["epoch"] < (0 if frozen else 1)
            or type(bridge.get("global_step")) is not int or bridge["global_step"] < (0 if frozen else 1)):
        raise ValueError("Full-test evaluation requires a completed Bridge checkpoint")
    if bridge.get("status") not in (None, "completed") or bridge.get("next_batch", 0) != 0:
        raise ValueError("Bridge training is incomplete")
    for key in ("config", "training_config"):
        target = bridge.get(key, {}).get("training", {}).get("epochs")
        if target is not None and (type(target) is not int or target != bridge["epoch"]):
            raise ValueError("Bridge has not completed its configured epochs")
    if frozen:
        config = bridge.get("training_config", {})
        initialization = bridge.get("initialization", {})
        specification = config.get("initialization", {})
        if (bridge["epoch"] != 0 or bridge["global_step"] != 0
                or type(bridge.get("samples_seen")) is not int or bridge["samples_seen"] != 0
                or bridge.get("weights_type") != "ema"
                or bridge.get("model_type") != "schrodinger_bridge"
                or bridge.get("process_type") != "schrodinger_bridge"
                or bridge.get("bridge_config", {}).get("endpoint_frame") != "source_frame_v1"
                or config.get("adaptation", {}).get("mode") != "frozen"
                or type(config.get("training", {}).get("epochs")) is not int
                or config["training"]["epochs"] != 0
                or type(adaptation.get("trainable_parameters")) is not int
                or adaptation["trainable_parameters"] != 0
                or type(adaptation.get("optimizer_updates")) is not int
                or adaptation["optimizer_updates"] != 0
                or adaptation.get("updates_enabled") is not False
                or adaptation.get("trainable_parameter_names") != []):
            raise ValueError("Frozen Bridge must explicitly complete zero training updates")
        if (not isinstance(initialization, dict) or not isinstance(specification, dict)
                or initialization.get("kind") != "weights_only"
                or initialization.get("weights") != "ema"
                or initialization.get("source_process") != "schrodinger_bridge"
                or initialization.get("source_completed") is not True
                or type(initialization.get("source_epoch")) is not int or initialization["source_epoch"] < 1
                or type(initialization.get("source_global_step")) is not int or initialization["source_global_step"] < 1
                or specification.get("weights") != "ema"
                or specification.get("require_completed") is not True
                or not isinstance(specification.get("checkpoint"), str)
                or not Path(specification["checkpoint"]).is_absolute()
                or initialization.get("checkpoint") != specification["checkpoint"]
                or initialization.get("ema_initialized_from_selected_weights") is not True):
            raise ValueError("Frozen Bridge lacks a completed parent EMA initialization")
        for name in ("sha256", "source_checkpoint_sha256", "source_weights_sha256"):
            digest = initialization.get(name)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Frozen Bridge parent provenance lacks a SHA256 digest")
        if initialization["sha256"] != initialization["source_checkpoint_sha256"]:
            raise ValueError("Frozen Bridge parent checkpoint identities conflict")
        weights = bridge.get("model")
        if not isinstance(weights, dict) or not weights or not all(isinstance(value, torch.Tensor) for value in weights.values()):
            raise ValueError("Frozen Bridge has no valid tensor state")
        from repoint.training.bridge import state_dict_sha256
        if state_dict_sha256(weights) != initialization["source_weights_sha256"]:
            raise ValueError("Frozen Bridge weights differ from its selected parent EMA")


def validate_completed_artifacts(bridge: dict, regressor: dict, *, allow_regressor_replacement=False) -> None:
    """Require a final Bridge and a finished regressor before full-test inference."""
    validate_completed_bridge(bridge)
    validate_completed_regressor(regressor)
    expected = bridge.get("joint_training")
    requested = "joint_regressor" in bridge.get("training_config", {})
    if (requested or expected is not None) and not allow_regressor_replacement:
        from repoint.training.bridge import state_dict_sha256
        actual = regressor.get("joint_training")
        if (not isinstance(expected, dict) or not isinstance(actual, dict)
                or actual != expected
                or expected.get("joint_regressor_trainable") is not True
                or expected.get("regressor_input_normalization") != "own_cloud"
                or regressor.get("weights_type") != "ema"
                or regressor_input_normalization(regressor) != "own_cloud"
                or regressor.get("epoch") != bridge["epoch"]
                or regressor.get("global_step") != bridge["global_step"]
                or expected.get("epoch") != bridge["epoch"]
                or expected.get("global_step") != bridge["global_step"]
                or state_dict_sha256(regressor["model"]) != expected.get("regressor_weights_sha256")):
            raise ValueError("Joint Bridge and regressor must be the same completed EMA training stage")


def _conditions(args: argparse.Namespace) -> dict[str, tuple[str, float | None]]:
    result = {"clean": ("clean", None)}
    if args.mode == "bridge":
        result["original_input"] = ("original_input", None)
        result[f"original_{args.steps}"] = ("original_integrated", 0.0)
    elif args.mode != "clean":
        raise ValueError("Bridge evaluation mode must be bridge or clean")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(evaluation_args(argv))
    if args.replace_joint_regressor and args.bridge_predictions_archive is None:
        parser.error("Replacing a joint regressor requires verified --bridge-predictions-archive")
    archived = Path(args.output_dir).expanduser().resolve() / "evaluation_record.zip"
    if archived.exists():
        parser.error(f"This completed test evaluation is archived at {archived}; choose a new output directory for inference. Records may be restored manually for analysis.")
    checkpoint_path = Path(args.repoint_checkpoint).expanduser().resolve()
    repoint_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    process_type(repoint_checkpoint)
    bridge_endpoint_frame(repoint_checkpoint)
    torch.manual_seed(args.seed)
    if args.batch_size < 1 or args.steps < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("Batch size, steps, and max samples must be positive")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    torch.set_num_threads(1)
    cache = load_test_cache(Path(args.cache_dir).expanduser().resolve())
    samples = len(cache.points)
    if args.max_samples is not None:
        if args.max_samples > samples:
            parser.error("max samples exceeds the test set")
        samples = args.max_samples
    output = Path(args.output_dir).expanduser().resolve()
    if args.max_samples is not None:
        output = output / f"debug_first_{samples:06d}"
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / f"status_{args.mode}.json"
    started = time.monotonic()
    try:
        device = torch.device(args.device)
        regressor_path = Path(args.regressor_checkpoint).expanduser().resolve()
        repoint_path = Path(args.repoint_checkpoint).expanduser().resolve()
        regressor_artifact = torch.load(regressor_path, map_location="cpu", weights_only=True)
        regressor_checkpoint = regressor_artifact.get("smplh_regressor", regressor_artifact)
        if not isinstance(regressor_checkpoint, dict):
            raise ValueError("Expected a standalone or bundled SMPL-H regressor checkpoint")
        if args.max_samples is None:
            validate_completed_artifacts(repoint_checkpoint, regressor_checkpoint,
                                         allow_regressor_replacement=args.replace_joint_regressor)

        validate_regressor_cache(regressor_checkpoint, cache)
        if repoint_checkpoint.get("num_points") != cache.points.shape[1]:
            raise ValueError("repoint checkpoint has a different point count")

        regressor_policy = regressor_input_normalization(regressor_checkpoint)
        model_root = Path(cache.metadata["body_model"]["root"]).resolve()
        assets = {}
        for gender, info in cache.metadata["body_model"]["assets"].items():
            asset_path = model_root / f"SMPLH_{gender}.pkl"
            asset_sha = sha256_file(asset_path)
            if asset_sha != info["sha256"]:
                raise ValueError(f"Regressor SMPL-H {gender} asset disagrees with the prepared targets")
            assets[gender] = {"path": str(asset_path), "sha256": asset_sha}
        regressor = PointNetSMPLHRegressor(RegressorConfig(**regressor_checkpoint["model_config"]))
        regressor.load_state_dict(regressor_checkpoint["model"], strict=True)
        regressor.to(device).eval().requires_grad_(False)
        decoder = SMPLHDecoder(model_root).to(device).eval().requires_grad_(False)
        archived_bridge, replay_provenance = None, None
        if args.bridge_predictions_archive is not None:
            from types import SimpleNamespace
            from repoint.evaluation.archived_bridge import load_archived_bridge
            split = cache.metadata['splits']['test']
            replay_cache = SimpleNamespace(
                identity=cache.identity, indices=cache.indices, points=cache.points,
                sensor_radii=np.load(cache.root / split['sensor_radii_file'], mmap_mode='r'),
                sensor_centers=np.load(cache.root / split['sensor_centers_file'], mmap_mode='r'))
            archived_bridge, replay_provenance = load_archived_bridge(
                args.bridge_predictions_archive, replay_cache, sha256_file(repoint_path), args.steps, args.seed)
            denoiser = None
            denoiser_config = SimpleNamespace(noise_scale=repoint_checkpoint['bridge_config']['noise_scale'])
        else:
            denoiser = denoiser_from_checkpoint(repoint_checkpoint)
            denoiser_config = denoiser.config
            denoiser.to(device).eval().requires_grad_(False)
        use_amp = args.precision == "bf16" and device.type == "cuda"
        if use_amp and not torch.cuda.is_bf16_supported():
            raise ValueError("Requested bf16 evaluation on a GPU without bf16 support")
        effective_precision = "bf16" if use_amp else "float32"
        protocol = {
            "name": "behave_source_frame_cloud_size_pelvis_aligned_smplh_v2",
            "model_type": "schrodinger_bridge",
            "paired_target": "Held-out fitted SMPL-H body; original sensor input is measured",
            "joints": "SMPL-H indices 0..22 + 37; all 24 joints including pelvis",
            "vertices": "All 6890 corresponding SMPL-H vertices",
            "mpjpe": "Each body's own pelvis translation removed; mean Euclidean joint error in mm",
            "mve": "Each body's own pelvis translation removed; mean corresponding vertex error in mm",
            "pa_mpjpe": "Per-sample translation, proper SO(3) rotation and nonnegative uniform scale; reflection forbidden",
            "known_metadata": ["gender"],
            "clean_condition": "Frozen regressor reconstruction floor on clean held-out inputs",
            "unconditional_samples_evaluated": False,
            "noise_formula": "Stochastic Brownian bridge between paired observed source and fitted clean endpoint during training",
            "noise_procedure": "DDPM: independent CPU generator seed+source_index per record, reused sequentially across bridge steps",
            "original_input_source": "original-sensor",
            "original_extra_gaussian_noise": False,
            "original_input_normalization": "Mean and max radius of finite, nonzero measured input points only",
            "original_sampling": "Sample the bridge from observed source t=0 to predicted clean t=1",
            "original_noise_formula": "source = original normalized sensor; no extra mixing noise",
            "original_noise_seed": args.seed,
            "original_noise_scale": denoiser_config.noise_scale,
            "sensor_diagnostic": "Real partial/noisy measured sources are used during bridge training; held-out sources are never target-aligned for inference",
            "precision": effective_precision,
        }
        protocol.update(source_frame_metric_protocol(regressor_policy))
        protocol["original_sampling"] = (
            "Sample t=0 measured source to t=1 clean prediction in the same measured source center/radius frame"
        )
        protocol["clean_condition"] = (
            ("Frozen regressor on own-cloud-normalized clean input; body physical size recovered "
             if regressor_policy == "own_cloud" else
             "Frozen regressor on unchanged prepared clean canonical input; body physical size recovered ") +
            "from this known clean input, using the same predicted vertex-subset rule as sensor conditions"
        )
        identity = {**cache.identity, "samples": samples,
                    "model_type": process_type(repoint_checkpoint), "method": args.method,
                    "regressor_checkpoint": str(regressor_path),
                    "regressor_checkpoint_sha256": sha256_file(regressor_path),
                    "repoint_checkpoint": str(repoint_path),
                    "repoint_checkpoint_sha256": sha256_file(repoint_path),
                    "body_assets": assets, "seed": args.seed,
                    "noise_scale": denoiser_config.noise_scale, "times": [],
                    "integrated_times": [], "steps": args.steps,
                    "input_source": args.input_source, "sampling_start_time": args.sampling_start_time,
                    "protocol": protocol}
        identity.update(endpoint_frame=SOURCE_FRAME_V1,
                        physical_size_protocol=protocol["physical_size_protocol"])
        if regressor_policy == "own_cloud":
            identity["regressor_input_normalization"] = regressor_policy
        if replay_provenance is not None:
            identity['reused_bridge_predictions'] = replay_provenance
        if args.replace_joint_regressor:
            identity['regressor_replacement'] = {
                'explicit_ablation': True, 'bridge_updates': 0,
                'parent_joint_regressor_weights_sha256': repoint_checkpoint.get('joint_training', {}).get('regressor_weights_sha256'),
                'replacement_checkpoint_sha256': identity['regressor_checkpoint_sha256'],
                'same_joint_training_stage_required': False,
            }
        identity_sha = evaluation_digest(output / "evaluation_identity.json", identity)
        indices_path = output / "source_indices.npy"
        if indices_path.exists():
            if not np.array_equal(np.load(indices_path, allow_pickle=False), cache.indices[:samples]):
                raise ValueError("Output sample order differs from this evaluation")
        else:
            np.save(indices_path, cache.indices[:samples], allow_pickle=False)
        conditions = _conditions(args)
        writers = {name: ConditionWriter(output, name, samples, cache.points.shape[1], identity_sha)
                   for name in conditions}
        active = {name: writer for name, writer in writers.items() if not writer.completed}
        max_gt_point_error, max_gt_radius_error = 0.0, 0.0
        sensor_provenance = []
        sensor_radii, sensor_centers = [], []
        vertex_indices = torch.as_tensor(cache.vertex_indices, device=device, dtype=torch.long)
        if active:
            with torch.inference_mode():
                for batch_index, first in enumerate(range(0, samples, args.batch_size)):
                    last = min(first + args.batch_size, samples)
                    clean = torch.from_numpy(np.array(cache.points[first:last], copy=True)).to(device)
                    if not bool(torch.isfinite(clean).all()):
                        raise ValueError(f"Non-finite cached test points at {first}:{last}")
                    records = cache.records[first:last]
                    genders = [record["gender"] for record in records]
                    gt_pose = torch.from_numpy(np.stack([record["gt_pose"] for record in records]).astype(np.float32)).to(device)
                    gt_betas = torch.from_numpy(np.stack([record["gt_shape"] for record in records]).astype(np.float32)).to(device)
                    gt = decoder.from_parameters(gt_pose, gt_betas, genders)
                    radius = torch.from_numpy(np.array(cache.radii[first:last], copy=True)).to(device)
                    point_error = float((gt["vertices"][:, vertex_indices] - clean).abs().max())
                    radius_error = float((gt["radius"].double().reshape(-1) - radius).abs().max())
                    max_gt_point_error = max(max_gt_point_error, point_error)
                    max_gt_radius_error = max(max_gt_radius_error, radius_error)
                    if point_error > 3e-5 or radius_error > 3e-5:
                        raise ValueError(f"Decoded GT disagrees with prepared points/radii: {point_error}, {radius_error}")
                    original = clean
                    input_radii = radius
                    if any(conditions[name][0].startswith("original") for name in active):
                        if args.input_source == "original-sensor":
                            original_rows = [original_sensor_cloud(cache, index, args.seed)
                                             for index in range(first, last)]
                            original = torch.from_numpy(np.stack([row[0] for row in original_rows])).to(device)
                            input_radii = torch.tensor([row[1] for row in original_rows], device=device, dtype=torch.float64)
                            sensor_radii.extend(row[1] for row in original_rows)
                            sensor_centers.extend(row[2].tolist() for row in original_rows)
                            sensor_provenance.extend(row[3] for row in original_rows)
                    for name, writer in active.items():
                        kind, t = conditions[name]
                        with (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else nullcontext()):
                            if kind == "clean":
                                cloud = clean
                            elif kind == "original_input":
                                cloud = original
                            elif kind == "original_integrated":
                                if archived_bridge is not None:
                                    cloud = torch.from_numpy(np.array(archived_bridge[first:last], copy=True)).to(device)
                                else:
                                    cloud = integrate_from_time(denoiser, original, args.sampling_start_time, args.steps, args.method,
                                                                [args.seed + int(index) for index in cache.indices[first:last]])
                            else:
                                raise ValueError(f"Unsupported bridge evaluation condition: {kind}")
                            if not bool(torch.isfinite(cloud).all()):
                                raise RuntimeError(f"Non-finite point prediction in {name}")
                            regressor_cloud = cloud.float()
                            regressor_cloud = regressor_evaluation_cloud(
                                regressor_cloud, regressor_policy, clean=kind == "clean")
                            prediction = regressor(regressor_cloud, genders)
                            predicted_body = decoder(prediction, genders)
                        physical_body = body_from_cloud(
                            predicted_body, cloud, radius if kind == "clean" else input_radii,
                            vertex_indices,
                        )
                        metrics = body_errors(
                            physical_body["vertices"], physical_body["joints"],
                            gt["raw_vertices"].double(), gt["raw_joints"].double(),
                        )
                        writer.write(first, last, prediction, cloud, metrics)
                    if batch_index == 0 or (batch_index + 1) % 20 == 0 or last == samples:
                        status = {"status": "running", "mode": args.mode, "completed_samples": last,
                                  "samples": samples, "conditions": list(active),
                                  "elapsed_seconds": round(time.monotonic() - started, 3),
                                  "identity_sha256": identity_sha}
                        atomic_json(status_path, status)
                        print(json.dumps(status), flush=True)
        results = {}
        for name, writer in writers.items():
            kind, t = conditions[name]
            description = {"input": kind, "noise_time": None,
                           "paired": True, "regressor_frozen": True,
                           "extra_gaussian_noise": False}
            if kind == "original_integrated":
                description.update(steps=args.steps, method=args.method, start_time=0.0, end_time=1.0,
                                   network_evaluations=0 if archived_bridge is not None else network_evaluations(args.steps, args.method),
                                   model_type=process_type(repoint_checkpoint))
                if archived_bridge is not None:
                    description['reused_bridge_predictions'] = True
            if kind.startswith("original"):
                description.update(input_source=args.input_source,
                                   prediction_scale=protocol["physical_size_protocol"])
            description.update(coordinate_protocol=SOURCE_FRAME_V1,
                               physical_size_protocol=protocol["physical_size_protocol"])
            if kind == "clean":
                description["clean_points_file"] = str(cache.root / cache.metadata["splits"]["test"]["points_file"])
            results[name] = writer.finish(description)
        if sensor_provenance:
            atomic_json(output / "sensor_input_manifest.json", {"records": sensor_provenance,
                                                               "count": len(sensor_provenance)})
            for name, array in (("sensor_radii", np.asarray(sensor_radii, dtype=np.float64)),
                                ("sensor_centers", np.asarray(sensor_centers, dtype=np.float64))):
                temporary = output / f".{name}.partial.npy"
                np.save(temporary, array, allow_pickle=False)
                os.replace(temporary, output / f"{name}.npy")
        report = {"status": "complete", "mode": args.mode, "samples": samples,
                  "full_test": args.max_samples is None,
                  "identity_sha256": identity_sha, "protocol": protocol,
                  "conditions": results, "gt_cache_check": {"max_abs_canonical_point_error": max_gt_point_error,
                                                            "max_abs_radius_error_m": max_gt_radius_error},
                  "elapsed_seconds": round(time.monotonic() - started, 3)}
        atomic_json(output / f"metrics_{args.mode}.json", report)
        all_results = {}
        for result_path in output.glob("*/metrics.json"):
            result = json.loads(result_path.read_text())
            if result.get("identity_sha256") == identity_sha:
                all_results[result["condition"]] = result
        requested = {"clean", "original_input", f"original_{args.steps}"}
        summary = {"status": "complete" if requested.issubset(all_results) else "partial",
                   "samples": samples, "full_test": args.max_samples is None,
                   "identity_sha256": identity_sha, "protocol": protocol,
                   "conditions": all_results, "missing_conditions": sorted(requested - all_results.keys()),
                   "clean_regressor_floor": all_results.get("clean", {}).get("mean")}
        atomic_json(output / "summary.json", summary)
        atomic_json(status_path, {"status": "complete", "mode": args.mode,
                    "samples": samples, "elapsed_seconds": round(time.monotonic() - started, 3),
                    "identity_sha256": identity_sha})
        print(json.dumps({"status": "complete", "mode": args.mode, "samples": samples,
                          "means": {name: result["mean"] for name, result in results.items()}}), flush=True)
    except Exception as error:
        atomic_json(status_path, {"status": "failed", "mode": args.mode,
                                 "error": repr(error), "elapsed_seconds": round(time.monotonic() - started, 3)})
        raise


if __name__ == "__main__":
    main()

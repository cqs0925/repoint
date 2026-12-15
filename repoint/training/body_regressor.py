"""Train a clean-point-cloud to SMPL-H regressor on the BEHAVE training split.

The fitted-body cache supplies the clean input. Source fitting parameters supply
the pose/shape supervision, and the same frozen SMPL-H assets supply mesh and
joint supervision. By default all training records are used; the fixed train
probe never selects a checkpoint. An explicit validation manifest can reserve
whole training sequences and select inference weights by held-out MPJPE.
Test records are not opened here.

Run this module on a Slurm compute node, for example::

    python -m repoint.training.body_regressor --config CONFIG.json --output-dir RUN

``latest.pt`` is both a resumable training checkpoint and a frozen-regressor
checkpoint. It contains tensors and primitive Python values only, so loading
with ``torch.load(..., weights_only=True)`` is supported.
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from repoint.formats import format_name
from repoint.models.smplh_regressor import PointNetSMPLHRegressor, RegressorConfig, SMPLHDecoder
from repoint.modules.geometry import regressor_input_normalization, regressor_training_cloud
from repoint.models.native_body import NativePointRegressor, NativeBodyDecoder
from repoint.datasets.behave import load_fit_records
from repoint.datasets.native import CleanNativeTrainingDataset, validate_native_assets, is_native_cache_metadata
from repoint.training.bridge import EpochBatchSampler, atomic_json, lr_for_step, preserve_rng, restore_rng, rng_state, worker_init_fn


TRAINING_DEFAULTS = {
    "epochs": 40, "batch_size": 64, "lr": 1e-3, "warmup_epochs": 2,
    "min_lr": 1e-5, "weight_decay": 1e-4, "betas": [0.9, 0.999],
    "grad_clip": 1.0, "precision": "fp32", "num_workers": 4, "seed": 17,
    "probe_samples": 128, "probe_every_epochs": 5,
    "checkpoint_every_steps": 1000, "log_every_steps": 100,
}
LOSS_DEFAULTS = {
    "vertex": 1.0, "joint": 1.0, "body_rotation": 0.05,
    "hand_rotation": 0.0005, "beta": 0.001,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_config(path):
    path = Path(path).expanduser().resolve()
    source = json.loads(path.read_text())
    if not isinstance(source, dict) or source.get("format_version", 1) != 1:
        raise ValueError("Expected JSON object with format_version=1")
    unknown = set(source) - {"format_version", "model_config", "data", "training", "loss", "regressor_input_normalization", "validation", "monitoring"}
    if unknown:
        raise ValueError(f"Unknown config fields: {sorted(unknown)}")
    model = RegressorConfig(**source.get("model_config", {})).serialized()
    data = source.get("data", {})
    if set(data) - {"cache_dir", "train_params_path", "body_model_root"}:
        raise ValueError("data supports cache_dir, train_params_path and body_model_root")
    if "cache_dir" not in data:
        raise ValueError("data.cache_dir is required")
    resolved_data = {}
    for name, value in data.items():
        if value is not None:
            candidate = Path(value).expanduser()
            resolved_data[name] = str((path.parent / candidate).resolve())
    training = dict(TRAINING_DEFAULTS)
    if set(source.get("training", {})) - set(training):
        raise ValueError("Unknown training option")
    training.update(source.get("training", {}))
    for name in ("epochs", "batch_size", "probe_samples", "probe_every_epochs",
                 "checkpoint_every_steps", "log_every_steps"):
        value = training[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"training.{name} must be a positive integer")
    for name in ("warmup_epochs", "num_workers", "seed"):
        value = training[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"training.{name} must be a nonnegative integer")
    for name in ("lr", "grad_clip"):
        if not math.isfinite(training[name]) or training[name] <= 0:
            raise ValueError(f"training.{name} must be positive and finite")
    for name in ("min_lr", "weight_decay"):
        if not math.isfinite(training[name]) or training[name] < 0:
            raise ValueError(f"training.{name} must be nonnegative and finite")
    if training["min_lr"] > training["lr"]:
        raise ValueError("min_lr cannot exceed lr")
    if len(training["betas"]) != 2 or any(not 0 <= x < 1 for x in training["betas"]):
        raise ValueError("training.betas must contain two values in [0,1)")
    if training["precision"] not in ("fp32", "bf16"):
        raise ValueError("training.precision must be fp32 or bf16")
    weights = dict(LOSS_DEFAULTS)
    if set(source.get("loss", {})) - (set(weights) | {"chamfer"}):
        raise ValueError("Unknown loss weight")
    weights.update(source.get("loss", {}))
    if any(not math.isfinite(x) or x < 0 for x in weights.values()) or not any(weights.values()):
        raise ValueError("Loss weights must be finite, nonnegative and not all zero")
    policy = regressor_input_normalization(source)
    result = {"format_version": 1, "model_config": model, "data": resolved_data,
              "training": training, "loss": weights}
    if "regressor_input_normalization" in source:
        result["regressor_input_normalization"] = policy
    if "validation" in source:
        validation = source["validation"]
        if (not isinstance(validation, dict)
                or set(validation) != {"manifest", "every_epochs"}
                or type(validation["every_epochs"]) is not int
                or validation["every_epochs"] < 1):
            raise ValueError("validation requires manifest and positive every_epochs")
        result["validation"] = {
            "manifest": str((path.parent / Path(validation["manifest"]).expanduser()).resolve()),
            "every_epochs": validation["every_epochs"],
        }
    if "monitoring" in source:
        monitoring = source["monitoring"]
        if (not isinstance(monitoring, dict) or set(monitoring) != {"train_eval_every_epochs"}
                or type(monitoring["train_eval_every_epochs"]) is not int
                or monitoring["train_eval_every_epochs"] < 1):
            raise ValueError("monitoring requires positive train_eval_every_epochs")
        result["monitoring"] = dict(monitoring)
    return result


class CleanSMPLHTrainingDataset(Dataset):
    """One-to-one clean-cache/source-parameter rows; no sensor scans are loaded."""

    def __init__(self, cache_dir, train_params_path=None):
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.metadata = json.loads((self.cache_dir / "metadata.json").read_text())
        if self.metadata.get("status") != "complete":
            raise ValueError("Clean cache must have complete status")
        self.split = self.metadata["splits"]["train"]
        self.source_path = (Path(train_params_path).resolve() if train_params_path is not None
                            else (self.cache_dir / self.split["source_file"]).resolve())
        self.source_sha256 = sha256_file(self.source_path)
        if self.source_sha256 != self.split["source_sha256"]:
            raise ValueError("Training source parameter SHA does not match clean cache")
        self.points_path = self.cache_dir / self.split["points_file"]
        self.radii_path = self.cache_dir / self.split["radii_file"]
        self.indices_path = self.cache_dir / self.split["source_indices_file"]
        self.vertex_indices = np.load(
            self.cache_dir / self.metadata["sampling"]["vertex_indices_file"],
            allow_pickle=False,
        ).astype(np.int64)
        self._open_arrays()
        if self.points.shape != tuple(self.split["points_shape"]):
            raise ValueError("Clean training points shape disagrees with metadata")
        if self.points.dtype != np.float32 or self.points.shape[2] != 3:
            raise ValueError("Expected float32 [S,N,3] clean points")
        if self.points.shape[1] != len(self.vertex_indices):
            raise ValueError("Clean point count and selected vertex IDs disagree")
        if (self.vertex_indices.ndim != 1 or len(np.unique(self.vertex_indices)) != len(self.vertex_indices)
                or self.vertex_indices.min() < 0 or self.vertex_indices.max() >= 6890):
            raise ValueError("Expected unique selected SMPL-H vertex IDs")
        source_ids = np.load(self.indices_path, allow_pickle=False)
        if not np.array_equal(source_ids, np.arange(len(self.points))):
            raise ValueError("Expected unchanged source-row order")
        if (self.radii.shape != (len(self.points),) or not np.isfinite(self.radii).all()
                or np.any(self.radii <= 0)):
            raise ValueError("Invalid training normalization radii")
        records = load_fit_records(self.source_path)
        if records.ndim != 1 or len(records) != len(self.points):
            raise ValueError("Training parameter count and clean-cache count disagree")
        poses, betas, genders = [], [], []
        for index, record in enumerate(records):
            if not isinstance(record, dict) or record.get("gender") not in ("male", "female"):
                raise ValueError(f"Invalid training record {index}")
            pose, shape = np.asarray(record["gt_pose"]), np.asarray(record["gt_shape"])
            if (pose.shape != (156,) or shape.shape != (10,)
                    or not np.isfinite(pose).all() or not np.isfinite(shape).all()):
                raise ValueError(f"Invalid fitted pose/shape at training row {index}")
            poses.append(pose.astype(np.float32))
            betas.append(shape.astype(np.float32))
            genders.append(0 if record["gender"] == "male" else 1)
        self.poses = np.stack(poses)
        self.betas = np.stack(betas)
        self.genders = np.asarray(genders, dtype=np.int64)
        if not np.isfinite(self.poses).all() or not np.isfinite(self.betas).all():
            raise ValueError("Training parameters overflow float32")
        self.signature = {
            "source_sha256": self.source_sha256, "count": len(self),
            "cache_metadata_sha256": sha256_file(self.cache_dir / "metadata.json"),
            "vertex_indices": self.vertex_indices.tolist(),
            "points_path": str(self.points_path), "points_size": self.points_path.stat().st_size,
            "points_mtime_ns": self.points_path.stat().st_mtime_ns,
        }

    def _open_arrays(self):
        self.points = np.load(self.points_path, allow_pickle=False, mmap_mode="r")
        self.radii = np.load(self.radii_path, allow_pickle=False, mmap_mode="r")

    def __getstate__(self):
        state = dict(self.__dict__)
        state["points"], state["radii"] = None, None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open_arrays()

    def __len__(self):
        return len(self.poses) if hasattr(self, "poses") else len(self.points)

    def __getitem__(self, index):
        return {
            "points": torch.from_numpy(np.array(self.points[index], copy=True)),
            "pose": torch.from_numpy(self.poses[index].copy()),
            "betas": torch.from_numpy(self.betas[index].copy()),
            "genders": torch.tensor(self.genders[index], dtype=torch.int64),
            "radii_m": torch.tensor(float(self.radii[index]), dtype=torch.float32),
        }


def resolve_body_model_root(config, dataset):
    root = Path(config["data"].get("body_model_root") or dataset.metadata["body_model"]["root"])
    root = root.expanduser().resolve()
    for gender in ("male", "female"):
        path = root / f"SMPLH_{gender}.pkl"
        expected = dataset.metadata["body_model"]["assets"][gender]["sha256"]
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"SMPL-H {gender} asset disagrees with clean-cache provenance")
    return root


def training_loss(prediction, decoded, target, target_betas, vertex_indices, weights,
                  input_points=None):
    """Canonical mesh/joint loss plus body/hand rotation and shape supervision."""
    body_count = 24 if decoded["rotations"].shape[1] == 24 else 22
    auxiliary = decoded["rotations"][:, body_count:] - target["rotations"][:, body_count:]
    components = {
        "vertex": (decoded["vertices"][:, vertex_indices] - target["vertices"][:, vertex_indices]).square().mean(),
        "joint": (decoded["joints"] - target["joints"]).square().mean(),
        "body_rotation": (decoded["rotations"][:, :body_count] - target["rotations"][:, :body_count]).square().mean(),
        "hand_rotation": auxiliary.square().mean() if auxiliary.numel() else decoded["rotations"].sum() * 0,
        "beta": (prediction["betas"] - target_betas).square().mean(),
    }
    # Keep legacy configs/checkpoints and joint-training callers unchanged.
    # The new objective is enabled only by an explicit loss.chamfer option.
    if "chamfer" in weights:
        if weights["chamfer"]:
            if input_points is None:
                raise ValueError("Chamfer supervision requires the actual regressor input cloud")
            from repoint.modules.chamfer import body_cloud_chamfer
            components["chamfer"] = body_cloud_chamfer(decoded, input_points, vertex_indices)
        else:
            components["chamfer"] = decoded["vertices"].sum() * 0
    total = sum(weights[name] * value for name, value in components.items())
    return total, components


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def predict(model, points, genders, precision, device, input_normalization="full_mesh"):
    points = regressor_training_cloud(points, input_normalization)
    context = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with context:
        prediction = model(points, genders)
    # Differentiable SMPL-H geometry always stays in float32.
    return {name: value.float() for name, value in prediction.items()}


@torch.no_grad()
def evaluate_train_probe(model, decoder, dataset, config, vertex_indices, device):
    model.eval()
    count = min(config["training"]["probe_samples"], len(dataset))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(config["training"]["seed"] + 71001))[:count].tolist()
    loader = DataLoader(Subset(dataset, indices), batch_size=config["training"]["batch_size"],
                        num_workers=0, generator=torch.Generator().manual_seed(7017))
    sums = {name: 0.0 for name in config["loss"]}
    sums.update(loss=0.0, mpjpe_mm=0.0, mve_mm=0.0)
    for batch in loader:
        batch = move_batch(batch, device)
        prediction = predict(model, batch["points"], batch["genders"], config["training"]["precision"], device, regressor_input_normalization(config))
        decoded = decoder(prediction, batch["genders"])
        target = decoder.from_parameters(batch["pose"], batch["betas"], batch["genders"])
        loss, components = training_loss(prediction, decoded, target, batch["betas"], vertex_indices, config["loss"], batch["points"])
        b = len(batch["points"])
        sums["loss"] += loss.item() * b
        for name, value in components.items():
            sums[name] += value.item() * b
        pred_joint = decoded["joints"] - decoded["joints"][:, :1]
        gt_joint = target["joints"] - target["joints"][:, :1]
        pred_vert = decoded["vertices"] - decoded["joints"][:, :1]
        gt_vert = target["vertices"] - target["joints"][:, :1]
        scale = batch["radii_m"][:, None] * 1000.0
        sums["mpjpe_mm"] += (((pred_joint - gt_joint).norm(dim=-1) * scale).mean(dim=1)).sum().item()
        sums["mve_mm"] += (((pred_vert - gt_vert).norm(dim=-1) * scale).mean(dim=1)).sum().item()
    result = {name: value / count for name, value in sums.items()}
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError("Non-finite clean train-probe metrics")
    return {"samples": count, "role": "train_probe", "selection": "none",
            "alignment": "pelvis centered; canonical predictions mapped with GT radius for diagnostic mm units",
            **result}


class TrainingPartition(Subset):
    """Index view retaining cache identity without copying cached point arrays."""

    def __init__(self, dataset, indices, manifest_sha256, role):
        super().__init__(dataset, indices)
        self.signature = {**dataset.signature, "count": len(indices),
                          "full_train_count": len(dataset), "partition": role,
                          "partition_manifest_sha256": manifest_sha256}

    @property
    def points(self):
        return self.dataset.points

    @property
    def vertex_indices(self):
        return self.dataset.vertex_indices

    @property
    def metadata(self):
        return self.dataset.metadata


def partition_training_data(dataset, manifest_path):
    """Require a complete disjoint, sequence-grouped partition of train only."""
    manifest = json.loads(Path(manifest_path).read_text())
    if (manifest.get("source_sha256") != dataset.signature["source_sha256"]
            or manifest.get("cache_metadata_sha256") != dataset.signature["cache_metadata_sha256"]
            or manifest.get("source_split") != "train"
            or manifest.get("full_train_count") != len(dataset)):
        raise ValueError("Validation manifest does not match the training cache")
    train, val = manifest["train_indices"], manifest["validation_indices"]
    if (not train or not val or any(type(i) is not int for i in train + val)
            or sorted(train + val) != list(range(len(dataset)))):
        raise ValueError("Training/validation must be nonempty disjoint exhaustive row sets")
    groups = manifest["sequence_by_row"]
    if len(groups) != len(dataset) or set(groups[i] for i in train) & set(groups[i] for i in val):
        raise ValueError("A sequence crosses training and validation")
    # Verify the grouping against source metadata, rather than trusting the manifest.
    if not isinstance(dataset, CleanSMPLHTrainingDataset):
        raise ValueError("Sequence validation currently supports BEHAVE only")
    if "stage1_observations" in dataset.split:
        observation_file = dataset.cache_dir / dataset.split["stage1_observations"]["xyz_file"]
        with observation_file.with_name("records.jsonl").open() as records:
            sequences = [json.loads(line)["sequence"] for line in records]
    else:
        source = load_fit_records(dataset.source_path)
        sequences = [Path(row["data_dir"]).parent.parent.name for row in source]
    if sequences != groups:
        raise ValueError("Validation sequence labels disagree with source records")
    sha = sha256_file(manifest_path)
    return TrainingPartition(dataset, train, sha, "fit_train"), TrainingPartition(dataset, val, sha, "validation")


@torch.no_grad()
def evaluate_validation(model, decoder, dataset, config, vertex_indices, device,
                        *, role="heldout_train_sequences"):
    """Measure an entire clean partition with fixed weights and dropout off."""
    if role not in ("heldout_train_sequences", "full_fit_train"):
        raise ValueError("Unknown clean evaluation partition role")
    from repoint.modules.geometry import body_from_cloud
    from repoint.evaluation.body_metrics import body_errors
    model.eval()
    sums = {name: 0.0 for name in [*config["loss"], "loss", "mpjpe_mm", "mve_mm"]}
    count = 0
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], num_workers=0,
                        generator=torch.Generator().manual_seed(7018))
    for batch in loader:
        batch = move_batch(batch, device)
        prediction = predict(model, batch["points"], batch["genders"], config["training"]["precision"],
                             device, regressor_input_normalization(config))
        decoded = decoder(prediction, batch["genders"])
        target = decoder.from_parameters(batch["pose"], batch["betas"], batch["genders"])
        loss, components = training_loss(prediction, decoded, target, batch["betas"],
                                        vertex_indices, config["loss"], batch["points"])
        physical = body_from_cloud(decoded, batch["points"], batch["radii_m"], vertex_indices)
        errors = body_errors(physical["vertices"], physical["joints"],
                             target["raw_vertices"], target["raw_joints"], expected_joints=None)
        n = len(batch["points"])
        sums["loss"] += float(loss) * n
        for key, value in components.items():
            sums[key] += float(value) * n
        for key in ("mpjpe_mm", "mve_mm"):
            sums[key] += float(errors[key].sum())
        count += n
    result = {key: value / count for key, value in sums.items()}
    if count != len(dataset) or not all(math.isfinite(x) for x in result.values()):
        raise RuntimeError("Incomplete/nonfinite held-out validation")
    return {"samples": count, "role": role,
            "selection": "min_mpjpe_mm" if role == "heldout_train_sequences" else "none",
            "model_mode": "eval", "precision": config["training"]["precision"],
            "protocol": "own_cloud_same_vertex_subset_radius_v1; pelvis-centered errors", **result}


def atomic_checkpoint(path, checkpoint):
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--regressor-input-normalization", choices=("full_mesh", "own_cloud"))
    parser.add_argument("--resume", default="auto", help="auto, none, or an explicit checkpoint path")
    parser.add_argument("--max-steps", type=int, help="Pause after this total global step count; for smoke tests")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    config = read_config(args.config)
    if args.regressor_input_normalization is not None:
        if ("regressor_input_normalization" in config
                and config["regressor_input_normalization"] != args.regressor_input_normalization):
            parser.error("CLI and config regressor input normalization disagree")
        config["regressor_input_normalization"] = args.regressor_input_normalization
    training = config["training"]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; run inside a GPU Slurm allocation")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training["seed"])
    cache_metadata = json.loads((Path(config["data"]["cache_dir"]) / "metadata.json").read_text())
    native = is_native_cache_metadata(cache_metadata)
    dataset_class = CleanNativeTrainingDataset if native else CleanSMPLHTrainingDataset
    dataset = dataset_class(**{
        key: value for key, value in config["data"].items() if key in ("cache_dir", "train_params_path")
    })
    checkpoint_type = "repoint_native_regressor" if native else "repoint_smplh_regressor"
    if native:
        body_config = dataset.metadata["body_model"]
        validate_native_assets(body_config)
        body_root = Path(body_config["root"]).resolve()
        model = NativePointRegressor(RegressorConfig(**config["model_config"]), body_config).to(device)
        decoder = NativeBodyDecoder(body_config).eval().requires_grad_(False).to(device)
    else:
        body_config = None
        body_root = resolve_body_model_root(config, dataset)
        model = PointNetSMPLHRegressor(RegressorConfig(**config["model_config"])).to(device)
        decoder = SMPLHDecoder(model_root=body_root).eval().requires_grad_(False).to(device)
    vertex_indices = torch.as_tensor(dataset.vertex_indices, dtype=torch.long, device=device)
    validation_dataset = None
    if "validation" in config:
        dataset, validation_dataset = partition_training_data(dataset, config["validation"]["manifest"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"],
                                  betas=tuple(training["betas"]), weight_decay=training["weight_decay"])
    sampler = EpochBatchSampler(len(dataset), training["batch_size"], training["seed"])
    steps_per_epoch = sampler.total_batches
    epoch, next_batch, global_step = 0, 0, 0
    epoch_samples, epoch_sums = 0, {name: 0.0 for name in ["loss", *config["loss"]]}
    last_probe = None
    last_train_eval = None
    last_validation, validation_selection, selected_validation_model = None, None, None
    accumulated_seconds = 0.0
    resume_path = None
    if args.resume == "auto":
        candidate = output_dir / "latest.pt"
        resume_path = candidate if candidate.is_file() else None
    elif args.resume != "none":
        resume_path = Path(args.resume).expanduser().resolve()
    if resume_path is None and (output_dir / "latest.pt").exists():
        raise ValueError("Output has a checkpoint; use --resume auto or a new output directory")
    if resume_path is not None:
        # Keep saved CPU/CUDA RNG byte tensors on CPU; optimizer.load_state_dict
        # transfers its momentum tensors to each parameter's device.
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        if format_name(checkpoint.get("checkpoint_type")) != checkpoint_type:
            raise ValueError("Unexpected checkpoint type")
        if regressor_input_normalization(checkpoint) != regressor_input_normalization(config):
            raise ValueError("Resume regressor input normalization disagrees with saved checkpoint")
        if checkpoint["config"] != config or checkpoint["train_data_signature"] != dataset.signature:
            raise ValueError("Resume config or training data disagrees with saved checkpoint")
        if checkpoint["resolved_body_model_root"] != str(body_root):
            raise ValueError("Resume body-model path disagrees with checkpoint")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        epoch, next_batch = checkpoint["epoch"], checkpoint["next_batch"]
        global_step = checkpoint["global_step"]
        epoch_samples, epoch_sums = checkpoint["epoch_samples"], checkpoint["epoch_sums"]
        last_probe = checkpoint.get("last_train_probe")
        last_train_eval = checkpoint.get("last_train_eval")
        last_validation = checkpoint.get("last_validation")
        validation_selection = checkpoint.get("validation_selection")
        selected_validation_model = checkpoint.get("selected_validation_model")
        if validation_dataset is not None and epoch and (validation_selection is None or selected_validation_model is None):
            raise ValueError("Recovery checkpoint lacks held-out selection state")
        accumulated_seconds = checkpoint.get("training_seconds", 0.0)
        restore_rng(checkpoint["rng"])
    if epoch > training["epochs"] or global_step > training["epochs"] * steps_per_epoch:
        raise ValueError("Resume cursor exceeds requested training budget")
    atomic_json(output_dir / "config.json", config)
    # A resumed checkpoint can predate the last appended epoch line.
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.is_file():
        lines = []
        for line in metrics_path.read_text().splitlines():
            record = json.loads(line)
            # A checkpoint after the last batch can still precede the epoch
            # commit. Discard its subsequently appended journal row so replay
            # of the epoch commit cannot duplicate an epoch entry.
            if record["epoch"] <= epoch and record["global_step"] <= global_step:
                lines.append(line)
        metrics_path.write_text("".join(line + "\n" for line in lines))
    pause_requested = {"signal": None}
    def handle_pause(signum, _frame):
        pause_requested["signal"] = signal.Signals(signum).name
    signal.signal(signal.SIGUSR1, handle_pause)
    signal.signal(signal.SIGTERM, handle_pause)
    started = time.monotonic()
    base_status = {
        "host": socket.gethostname(), "device": str(device),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "train_samples": len(dataset), "num_points": dataset.points.shape[1],
        "steps_per_epoch": steps_per_epoch, "epochs_requested": training["epochs"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_definition": ("clean fitted body cloud to pose/shape; explicit fit partition of original train"
                                if validation_dataset is not None else
                                "clean fitted native body cloud to pose/shape; all saved train records"),
        "dataset": dataset.metadata.get("dataset", "BEHAVE"),
        "test_used_for_training_or_selection": False,
        "body_model_root": str(body_root),
    }
    if validation_dataset is not None:
        base_status.update(validation_samples=len(validation_dataset),
                           partition_manifest_sha256=dataset.signature["partition_manifest_sha256"])
    def status(state, **extra):
        value = {**base_status, "state": state, "updated_at": utc_now(),
                 "completed_epochs": epoch, "next_batch": next_batch, "global_step": global_step,
                 "training_seconds": accumulated_seconds + time.monotonic() - started,
                 "last_train_probe": last_probe,
                 "pause_signal": pause_requested["signal"], **extra}
        if validation_dataset is not None:
            value.update(last_validation=last_validation, validation_selection=validation_selection)
        if "monitoring" in config:
            value["last_train_eval"] = last_train_eval
        if device.type == "cuda":
            value["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated(device)
        atomic_json(output_dir / "status.json", value)
    def save(state):
        value = {
            "format_version": 1, "checkpoint_type": checkpoint_type,
            "config": config, "model_config": config["model_config"],
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "resolved_body_model_root": str(body_root),
            "vertex_indices": dataset.vertex_indices.tolist(),
            "train_data_signature": dataset.signature, "num_points": dataset.points.shape[1],
            "epoch": epoch, "next_batch": next_batch, "global_step": global_step,
            "epoch_samples": epoch_samples, "epoch_sums": epoch_sums,
            "last_train_probe": last_probe, "rng": rng_state(),
            "training_seconds": accumulated_seconds + time.monotonic() - started,
            "status": state, "pause_signal": pause_requested["signal"],
        }
        if "regressor_input_normalization" in config:
            value["regressor_input_normalization"] = regressor_input_normalization(config)
        if native:
            value["body_model"] = body_config
            value["dataset"] = dataset.metadata["dataset"]
        if validation_dataset is not None:
            value.update(last_validation=last_validation, validation_selection=validation_selection,
                         selected_validation_model=selected_validation_model)
        if "monitoring" in config:
            value["last_train_eval"] = last_train_eval
        atomic_checkpoint(output_dir / "latest.pt", value)
        status(state)
    loader_options = {
        "batch_sampler": sampler, "num_workers": training["num_workers"],
        "pin_memory": device.type == "cuda", "worker_init_fn": worker_init_fn,
        "generator": torch.Generator().manual_seed(training["seed"] + 81901),
    }
    if training["num_workers"]:
        loader_options.update(multiprocessing_context="spawn", persistent_workers=True)
    loader = DataLoader(dataset, **loader_options)
    print(json.dumps({"event": "started", **base_status, "resumed": resume_path is not None,
                      "global_step": global_step}), flush=True)
    status("running")
    try:
        while epoch < training["epochs"]:
            if pause_requested["signal"] or (args.max_steps is not None and global_step >= args.max_steps):
                save("paused_signal" if pause_requested["signal"] else "paused_max_steps")
                return 75 if pause_requested["signal"] else 0
            sampler.set_cursor(epoch, next_batch)
            model.train()
            for batch in loader:
                step_started = time.monotonic()
                batch = move_batch(batch, device)
                lr = lr_for_step(global_step, steps_per_epoch, training)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    target = decoder.from_parameters(batch["pose"], batch["betas"], batch["genders"])
                prediction = predict(model, batch["points"], batch["genders"], training["precision"], device, regressor_input_normalization(config))
                decoded = decoder(prediction, batch["genders"])
                loss, components = training_loss(prediction, decoded, target, batch["betas"], vertex_indices, config["loss"], batch["points"])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at step {global_step}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                b = len(batch["points"])
                global_step += 1
                next_batch += 1
                epoch_samples += b
                epoch_sums["loss"] += loss.item() * b
                for name, value in components.items():
                    epoch_sums[name] += value.item() * b
                if global_step <= 2 or global_step % training["log_every_steps"] == 0:
                    event = {"event": "step", "epoch": epoch + 1, "batch": next_batch,
                             "global_step": global_step, "loss": loss.item(), "lr": lr,
                             "grad_norm": grad_norm.item(), "samples_per_second": b / (time.monotonic() - step_started),
                             "components": {name: value.item() for name, value in components.items()}}
                    print(json.dumps(event, allow_nan=False), flush=True)
                    status("running", last_step=event)
                if global_step % training["checkpoint_every_steps"] == 0:
                    save("running")
                if pause_requested["signal"] or (args.max_steps is not None and global_step >= args.max_steps):
                    save("paused_signal" if pause_requested["signal"] else "paused_max_steps")
                    return 75 if pause_requested["signal"] else 0
            if next_batch != steps_per_epoch or epoch_samples != len(dataset):
                raise RuntimeError("Training epoch did not visit all saved training records")
            finished_epoch = epoch + 1
            metrics = {"epoch": finished_epoch, "global_step": global_step,
                       "training_samples": epoch_samples, "lr": lr_for_step(max(global_step - 1, 0), steps_per_epoch, training),
                       "train": {name: value / epoch_samples for name, value in epoch_sums.items()}}
            if "monitoring" in config and (finished_epoch == 1
                    or finished_epoch % config["monitoring"]["train_eval_every_epochs"] == 0
                    or finished_epoch == training["epochs"]):
                with preserve_rng():
                    last_train_eval = evaluate_validation(model, decoder, dataset, config, vertex_indices,
                                                          device, role="full_fit_train")
                metrics["train_eval"] = last_train_eval
            elif "monitoring" not in config and (finished_epoch == 1
                    or finished_epoch % training["probe_every_epochs"] == 0
                    or finished_epoch == training["epochs"]):
                with preserve_rng():
                    last_probe = evaluate_train_probe(model, decoder, dataset, config, vertex_indices, device)
                metrics["train_probe"] = last_probe
            if validation_dataset is not None and (finished_epoch == 1
                    or finished_epoch % config["validation"]["every_epochs"] == 0
                    or finished_epoch == training["epochs"]):
                with preserve_rng():
                    last_validation = evaluate_validation(model, decoder, validation_dataset, config, vertex_indices, device)
                metrics["validation"] = last_validation
                if validation_selection is None or last_validation["mpjpe_mm"] < validation_selection["mpjpe_mm"]:
                    validation_selection = {"selected_epoch": finished_epoch, "selected_global_step": global_step,
                                            "metric": "mpjpe_mm", "mpjpe_mm": last_validation["mpjpe_mm"],
                                            "mve_mm": last_validation["mve_mm"], "source": "heldout_train_sequences",
                                            "test_used": False}
                    selected_validation_model = {name: value.detach().cpu().clone()
                                                 for name, value in model.state_dict().items()}
                metrics["validation_selection"] = validation_selection
            epoch, next_batch = finished_epoch, 0
            epoch_samples, epoch_sums = 0, {name: 0.0 for name in ["loss", *config["loss"]]}
            with metrics_path.open("a") as handle:
                handle.write(json.dumps(metrics, allow_nan=False) + "\n")
            print(json.dumps({"event": "epoch", **metrics}, allow_nan=False), flush=True)
            save("running" if epoch < training["epochs"] else "completed")
        save("completed")
        final = torch.load(output_dir / "latest.pt", map_location="cpu", weights_only=True)
        if validation_dataset is not None:
            # Training completion cursor stays at the actual final epoch. Inference
            # weights have a separate explicit selected epoch; recovery remains latest.pt.
            final["model"] = final.pop("selected_validation_model")
            for key in ("optimizer", "rng", "epoch_sums"):
                final.pop(key, None)
            final["checkpoint_role"] = "inference_only_validation_selected"
        atomic_checkpoint(output_dir / "final.pt", final)
        print(json.dumps({"event": "completed", "epochs": epoch, "global_step": global_step,
                          "training_seconds": accumulated_seconds + time.monotonic() - started,
                          "last_train_probe": last_probe}), flush=True)
        return 0
    except BaseException as error:
        # SIGTERM may terminate loader workers before the trainer reaches its
        # next ordinary pause check. The last fully committed batch cursor is
        # still resumable. The launcher may continue USR1 pauses; it must leave
        # user/Scheduler SIGTERM cancellation stopped.
        if pause_requested["signal"]:
            save("paused_signal")
            print(json.dumps({"event": "paused_signal", "signal": pause_requested["signal"],
                              "interrupted_by": f"{type(error).__name__}: {error}"}), flush=True)
            return 75
        status("failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    raise SystemExit(main())

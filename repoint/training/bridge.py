"""Reproducible full-dataset repoint training, diagnostics and safe continuation.

Run on a compute node: python -m repoint.training.bridge --config CONFIG.json
--output-dir RUN. All input training rows are retained. ``train_probe`` is a
training diagnostic; optional validation data are independent. Test data are
read only after the requested training budget finishes. Schrödinger bridge
samples restore paired corrupted observations.
"""

import argparse
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import asdict
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import shutil
import socket
import subprocess
import time
import traceback
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, Subset

from scripts.checkpoint_files import installed_parent, same_parent_aliases
from repoint.formats import format_name
from repoint.models.bridge import BridgeConfig
from repoint.modules.geometry import bridge_endpoint_frame
from repoint.datasets.paired import CorruptionConfig, PairedPointCloudDataset
from repoint.models.transformer import DenoiserConfig
from repoint.models.factory import build_denoiser, process_metadata, process_type
from repoint.training.distributed import DistributedRuntime, GlobalBatchShard, resize_recovery
from repoint.training.transfer import (adaptation_mode, configure_adaptation,
                                       train_mode, validate_dynamic_point_transfer,
                                       validate_group_size_transfer,
                                       validate_tokenizer_transfer,
                                       validate_objective_policy, validate_objective_transfer)
from repoint.visualization.summary import save_training_summary
from repoint.modules.gradient_accumulation import bridge_backward, joint_backward, load_microbatch_policy
from repoint.modules.distributed_diagnostics import load_validation_policy, validation_is_due


TRAINING_DEFAULTS = {
    "epochs": 100, "batch_size": 32, "lr": 2e-4,
    "betas": [0.9, 0.95], "weight_decay": 0.01,
    "warmup_epochs": 5, "min_lr": 1e-5, "ema_decay": 0.9999,
    "grad_clip": 1.0, "precision": "bf16", "num_workers": 4, "seed": 17,
    "checkpoint_every_steps": 500, "log_every_steps": 100,
    "probe_samples": 256, "probe_times": [0.25, 0.5, 0.75],
    "sample_every_epochs": 10, "sample_count": 4, "sample_steps": 50,
    "sample_method": "ddpm", "sample_up_axis": "y", "sample_visualization": False,
}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def retain_epoch_checkpoint(output, snapshot, interval, *, missing_only=False):
    """Keep an atomic copy of the full recovery state at selected epoch boundaries."""
    epoch = snapshot["epoch"]
    if not interval or epoch < 1 or epoch % interval or snapshot["progress"]["next_batch"] != 0:
        return None
    directory = Path(output) / "checkpoints"
    if directory.is_symlink():
        raise ValueError("Checkpoint directory must not be a symbolic link")
    directory.mkdir(exist_ok=True)
    readme = directory / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Retained epoch checkpoints\n\n"
            "Each epoch_XXXX.pt is a complete recovery checkpoint: online and EMA weights, "
            "optimizer, scheduler, per-rank RNG when distributed, data identity, and metrics. "
            "Epoch numbers belong to this training stage. Copy a selected checkpoint to latest.pt "
            "in a separate run directory and use its matching configuration with --resume required. "
            "Completed training archives retain this directory.\n", encoding="utf-8")
    source = Path(output) / "latest.pt"
    target = directory / f"epoch_{epoch:04d}.pt"
    temporary = target.with_name(target.name + ".tmp")
    if source.is_symlink() or target.is_symlink() or temporary.is_symlink():
        raise ValueError("Checkpoint files must not be symbolic links")
    if missing_only and target.is_file():
        return target
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target




def export_final_artifacts(output, snapshot, *, missing_only=False):
    """Export completed checkpoint payloads without another optimizer/RNG step."""
    output = Path(output)
    ema_path = output / "ema.pt"
    if not missing_only or not ema_path.is_file():
        ema_snapshot = {key: snapshot[key] for key in (
            "model_config", "model_type", "process_type", "bridge_config", "num_points",
            "global_step", "epoch", "completed")}
        ema_snapshot.update(format_version=1, model=snapshot["model_ema"], weights_type="ema")
        if "data_signature" in snapshot:
            ema_snapshot["data_signature"] = snapshot["data_signature"]
        if "initialization" in snapshot:
            ema_snapshot["initialization"] = snapshot["initialization"]
        if "adaptation" in snapshot:
            ema_snapshot["adaptation"] = snapshot["adaptation"]
            ema_snapshot["training_config"] = snapshot["training_config"]
            ema_snapshot["samples_seen"] = snapshot["samples_seen"]
        if "joint_training" in snapshot:
            ema_snapshot["joint_training"] = snapshot["joint_training"]
            ema_snapshot["training_config"] = snapshot["training_config"]
        temporary = ema_path.with_name(ema_path.name + ".tmp")
        torch.save(ema_snapshot, temporary)
        temporary.replace(ema_path)
    regressor_key = "native_regressor" if "native_regressor" in snapshot else "smplh_regressor"
    if regressor_key in snapshot:
        regressor_path = output / "regressor" / "checkpoint.pt"
        regressor_path.parent.mkdir(exist_ok=True)
        if not missing_only or not regressor_path.is_file():
            temporary = regressor_path.with_name(regressor_path.name + ".tmp")
            torch.save(snapshot[regressor_key], temporary)
            temporary.replace(regressor_path)
            atomic_json(regressor_path.parent / "provenance.json", snapshot["joint_training"])
            (regressor_path.parent / "README.md").write_text(
                "# Jointly trained regressor\n\nFinal EMA paired with this run's Bridge EMA at the same epoch and step.\n")
    summary_path = output / "training_summary.png"
    if not missing_only or not summary_path.is_file():
        save_training_summary(summary_path, snapshot["epoch_metrics"],
                              adaptation=snapshot.get("adaptation"))
    test_path = output / "test_metrics.json"
    if snapshot["test_result"] is not None and (not missing_only or not test_path.is_file()):
        atomic_json(test_path, snapshot["test_result"])


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    if config.get("format_version", 1) != 1:
        raise ValueError("Only config format_version=1 is supported")
    model = DenoiserConfig(**config["model_config"]).serialized()
    model_type = config.get("model_type", "schrodinger_bridge")
    if model_type != "schrodinger_bridge" or "denoiser_config" in config:
        raise ValueError("This package accepts only schrodinger_bridge configurations")
    process_config = BridgeConfig(**config.get("bridge_config", {})).serialized()
    corruption = asdict(CorruptionConfig(**(config.get("corruption_config") or {})))
    data = config["data"]
    allowed_data = {"train_path", "test_path", "validation_path"}
    allowed_data.update({"train_source_path", "test_source_path", "validation_source_path"})
    unknown = set(data) - allowed_data
    if unknown:
        raise ValueError(f"Unknown data options: {sorted(unknown)}")
    resolved_data = {}
    for key, value in data.items():
        if value is not None:
            candidate = Path(value).expanduser()
            resolved_data[key] = str((path.parent / candidate).resolve())
    if "train_path" not in resolved_data:
        raise ValueError("data.train_path is required")
    # Compact caches share a manifest, but their index intervals remain disjoint.
    compact_manifest = None
    candidate = Path(resolved_data['train_path'])
    if candidate.name == 'metadata.json':
        if not candidate.is_file():
            raise FileNotFoundError(f"Prepare the synthetic training cache first: {candidate}")
        metadata = json.loads(candidate.read_text())
        if format_name(metadata.get('format')) in ('repoint-cached-multiview-pairs-v3', 'repoint-mixed-cached-views-v1'):
            intervals = []
            for split_name in ('train', 'val', 'test'):
                entry = metadata['splits'][split_name]
                start, count = entry['offset'], entry['count']
                if type(start) is not int or type(count) is not int or start < 0 or count < 0:
                    raise ValueError('Invalid compact split interval')
                if count and any(start < end and start+count > begin for begin,end in intervals):
                    raise ValueError('Compact train/validation/test index intervals overlap')
                if count:
                    intervals.append((start,start+count))
            compact_manifest = str(candidate)
    if resolved_data.get("validation_path") == resolved_data["train_path"] and compact_manifest is None:
        raise ValueError("validation_path must be independent of train_path")
    if resolved_data.get("test_path") in (
        resolved_data["train_path"], resolved_data.get("validation_path")
    ) and "test_path" in resolved_data and compact_manifest is None:
        raise ValueError("test_path must be separate from training/validation data")
    for split in ("train", "validation", "test"):
        if f"{split}_source_path" in resolved_data and f"{split}_path" not in resolved_data:
            raise ValueError(f"data.{split}_source_path requires data.{split}_path")
    # A split must not reuse either endpoint from another split.
    split_paths = {}
    for split in ("train", "validation", "test"):
        paths = {resolved_data[key] for key in (f"{split}_path", f"{split}_source_path")
                 if key in resolved_data}
        for other, existing in split_paths.items():
            if paths & existing and not (compact_manifest is not None and paths == existing == {compact_manifest}):
                raise ValueError(f"{split} and {other} endpoint paths must be independent")
        split_paths[split] = paths
    user_training = config.get("training", {})
    mode = adaptation_mode(config)
    unknown = set(user_training) - (set(TRAINING_DEFAULTS) | {"warmup_steps", "checkpoint_every_epochs", "micro_batch_size"})
    if unknown:
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    defaults = TRAINING_DEFAULTS
    training = dict(defaults, **user_training)
    if 'micro_batch_size' in training:
        if type(training['micro_batch_size']) is not int or training['micro_batch_size'] < 1:
            raise ValueError('training.micro_batch_size must be a positive per-rank integer')
    if mode == "frozen":
        if type(training["epochs"]) is not int or training["epochs"] != 0:
            raise ValueError("Frozen adaptation requires training.epochs=0")
    elif type(training["epochs"]) is not int or training["epochs"] < 1:
        raise ValueError("training.epochs must be a positive integer")
    for key in ("batch_size", "checkpoint_every_steps", "log_every_steps",
                "probe_samples", "sample_every_epochs", "sample_count", "sample_steps"):
        if not isinstance(training[key], int) or isinstance(training[key], bool) or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    for key in ("num_workers", "warmup_epochs", "seed"):
        if not isinstance(training[key], int) or isinstance(training[key], bool) or training[key] < 0:
            raise ValueError(f"training.{key} must be a nonnegative integer")
    if "warmup_steps" in training:
        value = training["warmup_steps"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("training.warmup_steps must be a nonnegative integer")
    # Keep this opt-in key absent from old normalized configs so existing
    # recovery checkpoints still match their exact saved configuration.
    if "checkpoint_every_epochs" in training:
        value = training["checkpoint_every_epochs"]
        if type(value) is not int or value < 0:
            raise ValueError("training.checkpoint_every_epochs must be a nonnegative integer")
    for key in ("lr", "grad_clip"):
        if not math.isfinite(training[key]) or training[key] <= 0:
            raise ValueError(f"training.{key} must be positive and finite")
    for key in ("min_lr", "weight_decay"):
        if not math.isfinite(training[key]) or training[key] < 0:
            raise ValueError(f"training.{key} must be nonnegative and finite")
    if training["min_lr"] > training["lr"]:
        raise ValueError("min_lr cannot exceed lr")
    if not 0 <= training["ema_decay"] < 1:
        raise ValueError("ema_decay must lie in [0,1)")
    if len(training["betas"]) != 2 or any(not 0 <= x < 1 for x in training["betas"]):
        raise ValueError("betas must contain two values in [0,1)")
    if training["precision"] not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    if not isinstance(training["sample_visualization"], bool):
        raise ValueError("sample_visualization must be a boolean")
    methods = ("ddpm",)
    if training["sample_method"] not in methods:
        raise ValueError(f"sample_method must be one of {methods} for {model_type}")
    if training["sample_up_axis"] not in ("x", "y", "z"):
        raise ValueError("sample_up_axis must be x, y or z")
    if not training["probe_times"] or any(not 0 < x < 1 for x in training["probe_times"]):
        raise ValueError("probe_times must be a nonempty list of times in (0,1)")
    resolved = {"format_version": 1, "model_config": model,
                "data": resolved_data, "training": training}
    resolved.update(model_type=model_type, bridge_config=process_config,
                    corruption_config=corruption)
    if "adaptation" in config:
        resolved["adaptation"] = {"mode": mode}
    if "initialization" in config:
        initialization = config["initialization"]
        if not isinstance(initialization, dict):
            raise ValueError("initialization must be an object")
        unknown = set(initialization) - {"checkpoint", "weights", "require_completed",
                                         "point_count_policy", "objective_policy", "group_count_policy",
                                         "group_size_policy", "tokenizer_policy"}
        if unknown:
            raise ValueError(f"Unknown initialization options: {sorted(unknown)}")
        source = initialization.get("checkpoint")
        if not isinstance(source, str) or not source:
            raise ValueError("initialization.checkpoint must be a nonempty path")
        weights = initialization.get("weights", "ema")
        if weights not in ("ema", "model"):
            raise ValueError("initialization.weights must be ema or model")
        require_completed = initialization.get("require_completed", True)
        if not isinstance(require_completed, bool):
            raise ValueError("initialization.require_completed must be a boolean")
        if mode == "frozen" and (weights != "ema" or not require_completed):
            raise ValueError("Frozen adaptation requires completed pretrained EMA weights")
        point_count_policy = initialization.get("point_count_policy", "exact")
        if point_count_policy not in ("exact", "dynamic_xyz"):
            raise ValueError("initialization.point_count_policy must be exact or dynamic_xyz")
        group_count_policy = initialization.get("group_count_policy", "exact")
        if group_count_policy not in ("exact", "fps_groups_only"):
            raise ValueError("initialization.group_count_policy must be exact or fps_groups_only")
        if group_count_policy == "fps_groups_only" and (mode != "full" or point_count_policy != "dynamic_xyz"):
            raise ValueError("fps_groups_only requires full adaptation and dynamic_xyz point transfer")
        group_size_policy = initialization.get("group_size_policy", "exact")
        if group_size_policy not in ("exact", "knn_size_only"):
            raise ValueError("initialization.group_size_policy must be exact or knn_size_only")
        if group_size_policy == "knn_size_only" and mode != "full":
            raise ValueError("knn_size_only requires full adaptation")
        if group_count_policy != "exact" and group_size_policy != "exact":
            raise ValueError("group_count_policy and group_size_policy cannot both change")
        tokenizer_policy = initialization.get("tokenizer_policy", "exact")
        if tokenizer_policy not in ("exact", "pointnet_group_to_fps_voronoi"):
            raise ValueError(
                "initialization.tokenizer_policy must be exact or pointnet_group_to_fps_voronoi")
        if tokenizer_policy == "pointnet_group_to_fps_voronoi" and mode != "full":
            raise ValueError("pointnet_group_to_fps_voronoi requires full adaptation")
        if tokenizer_policy != "exact" and (
                group_count_policy != "exact" or group_size_policy != "exact"):
            raise ValueError("tokenizer_policy cannot be combined with group count/size transfer")
        objective_policy = initialization.get("objective_policy", "exact")
        validate_objective_policy(objective_policy, mode)
        candidate = Path(source).expanduser()
        resolved["initialization"] = {
            "checkpoint": str(installed_parent((path.parent / candidate).resolve())),
            "weights": weights, "require_completed": require_completed,
        }
        if "point_count_policy" in initialization:
            resolved["initialization"]["point_count_policy"] = point_count_policy
        if "group_count_policy" in initialization:
            resolved["initialization"]["group_count_policy"] = group_count_policy
        if "group_size_policy" in initialization:
            resolved["initialization"]["group_size_policy"] = group_size_policy
        if "tokenizer_policy" in initialization:
            resolved["initialization"]["tokenizer_policy"] = tokenizer_policy
        if "objective_policy" in initialization:
            resolved["initialization"]["objective_policy"] = objective_policy
    if "joint_regressor" in config:
        if mode != "full":
            raise ValueError("Joint regressor training requires full Bridge adaptation")
        from repoint.training.joint_regressor import resolve_joint_config
        resolved["joint_regressor"] = resolve_joint_config(config["joint_regressor"], path)
    return resolved


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(state):
    """Hash named tensors independently of torch.save's container encoding."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        metadata = json.dumps({"name": name, "shape": list(tensor.shape),
                               "dtype": str(tensor.dtype)}, sort_keys=True).encode()
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def resume_config_matches(restored, config):
    """A renamed release parent must still match the bytes recorded at initialization."""
    saved = restored.get("training_config")
    if saved == config:
        return True
    if not isinstance(saved, dict):
        return False
    old_parent = saved.get("initialization") or {}
    new_parent = config.get("initialization") or {}
    old_path = old_parent.get("checkpoint")
    new_path = new_parent.get("checkpoint")
    if not (old_path and new_path and same_parent_aliases(old_path, new_path)):
        return False
    candidate = {**config, "initialization": {**new_parent, "checkpoint": old_path}}
    if candidate != saved:
        return False
    provenance = restored.get("initialization") or {}
    return (provenance.get("checkpoint") == old_path and Path(new_path).is_file()
            and file_sha256(new_path) == provenance.get("sha256"))


def initialize_weights(denoiser, ema, config, num_points):
    """Start a new training stage from network weights, never optimizer/RNG state.

    Recovery within the new stage uses its own latest.pt and does not reopen the
    parent checkpoint. Both online and EMA networks begin at the selected parent
    weights so the old random EMA cannot dilute the pretrained model.
    """
    specification = config["initialization"]
    path = Path(specification["checkpoint"])
    source_sha256 = file_sha256(path)
    source = torch.load(path, map_location="cpu", weights_only=True)
    if file_sha256(path) != source_sha256:
        raise ValueError("Initialization checkpoint changed while it was loaded")
    source_type = process_type(source)
    bridge_endpoint_frame(source)
    target_type = config.get("model_type", "schrodinger_bridge")
    if source_type != target_type:
        raise ValueError("Initialization process differs from the new training stage")
    source_model_config = DenoiserConfig(**source["model_config"]).serialized()
    group_transfer = None
    group_size_transfer = None
    tokenizer_transfer = None
    if specification.get("tokenizer_policy", "exact") == "pointnet_group_to_fps_voronoi":
        tokenizer_transfer = validate_tokenizer_transfer(
            source_model_config, config["model_config"], source.get("num_points"), num_points)
    elif specification.get("group_count_policy", "exact") == "fps_groups_only":
        from repoint.training.transfer import validate_group_count_transfer
        group_transfer = validate_group_count_transfer(source_model_config, config["model_config"],
                                                      source.get("num_points"), num_points)
    elif specification.get("group_size_policy", "exact") == "knn_size_only":
        group_size_transfer = validate_group_size_transfer(
            source_model_config, config["model_config"], source.get("num_points"), num_points)
    elif source_model_config != config["model_config"]:
        raise ValueError("Initialization model architecture differs from the new training stage")
    process_key = "bridge_config"
    source_process = (BridgeConfig(**source[process_key]).serialized()
                      if process_key in source else None)
    objective_transfer = validate_objective_transfer(
        source_process, config[process_key],
        policy=specification.get("objective_policy", "exact"), mode=adaptation_mode(config))
    point_transfer = None
    if specification.get("point_count_policy", "exact") == "dynamic_xyz":
        point_transfer = validate_dynamic_point_transfer(config["model_config"],
                                                        source.get("num_points"), num_points)
    elif source.get("num_points") != num_points:
        raise ValueError("Initialization point count differs from the new training stage")
    if specification["require_completed"] and source.get("completed") is not True:
        raise ValueError("Initialization requires a completed parent training checkpoint")
    if adaptation_mode(config) == "frozen" and (
            type(source.get("epoch")) is not int or source["epoch"] < 1
            or type(source.get("global_step")) is not int or source["global_step"] < 1):
        raise ValueError("Frozen adaptation requires a pretrained parent with positive epochs and updates")
    if specification["weights"] == "model":
        weights_key = "model"
    elif "model_ema" in source:
        weights_key = "model_ema"
    elif source.get("weights_type") == "ema" or source.get("model_type") == "ema":
        weights_key = "model"
    else:
        raise ValueError("Initialization requested EMA, but the checkpoint does not identify EMA weights")
    denoiser.load_state_dict(source[weights_key], strict=True)
    ema.load_state_dict(source[weights_key], strict=True)
    source_weights_sha256 = state_dict_sha256(source[weights_key])
    if (state_dict_sha256(denoiser.state_dict()) != source_weights_sha256
            or state_dict_sha256(ema.state_dict()) != source_weights_sha256):
        raise ValueError("Loaded online/EMA tensors differ from the selected parent weights")
    source_training = source.get("training_config")
    provenance = {
        "kind": "weights_only", "checkpoint": str(path), "sha256": source_sha256,
        "source_checkpoint_sha256": source_sha256,
        "source_weights_sha256": source_weights_sha256,
        "weights": specification["weights"], "weights_key": weights_key,
        "source_process": source_type, "source_completed": source.get("completed", False),
        "source_global_step": source.get("global_step"), "source_epoch": source.get("epoch"),
        "source_data_signature": source.get("data_signature"),
        "source_training_config_sha256": (hashlib.sha256(
            json.dumps(source_training, sort_keys=True).encode()).hexdigest()
            if source_training is not None else None),
        "source_initialization": source.get("initialization"),
        "optimizer_reset": True, "scheduler_reset": True, "rng_reset": True,
        "ema_initialized_from_selected_weights": True,
    }
    if point_transfer is not None:
        provenance["point_count_transfer"] = point_transfer
    if group_transfer is not None:
        provenance["group_count_transfer"] = group_transfer
    if group_size_transfer is not None:
        provenance["group_size_transfer"] = group_size_transfer
    if tokenizer_transfer is not None:
        provenance["tokenizer_transfer"] = tokenizer_transfer
    if "objective_policy" in specification:
        provenance["objective_transfer"] = objective_transfer
    print(f"Initialized new training stage from {path}: {weights_key} "
          f"source_step={source.get('global_step')} sha256={source_sha256}", flush=True)
    return provenance


def worker_init_fn(worker_id):
    """Only the trainer handles Slurm early-warning signals.

    SIGTERM keeps its default handling so DataLoader can shut workers down.
    This module-level function is pickleable by spawn.
    """
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)


class EpochBatchSampler(Sampler):
    """Deterministic epoch order with an explicit next-batch recovery cursor."""
    def __init__(self, count, batch_size, seed, *, include_epoch=False):
        self.count, self.batch_size, self.seed = count, batch_size, seed
        self.epoch, self.next_batch = 0, 0
        self.include_epoch = include_epoch

    @property
    def total_batches(self):
        return math.ceil(self.count / self.batch_size)

    def set_cursor(self, epoch, next_batch):
        if not 0 <= next_batch <= self.total_batches:
            raise ValueError("Invalid checkpoint batch cursor")
        self.epoch, self.next_batch = epoch, next_batch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.count, generator=generator).tolist()
        for batch in range(self.next_batch, self.total_batches):
            indices = order[batch * self.batch_size:(batch + 1) * self.batch_size]
            yield [(index, self.epoch) for index in indices] if self.include_epoch else indices

    def __len__(self):
        return self.total_batches - self.next_batch


def make_dataset(config, split):
    data = config["data"]
    source_path = data.get(f"{split}_source_path")
    if Path(data[f"{split}_path"]).suffix == '.json':
        from repoint.datasets.cached_views import CachedViewDataset
        if source_path is None:
            raise ValueError('Multiview caches require paired endpoint descriptors')
        metadata = json.loads(Path(data[f"{split}_path"]).read_text())
        if format_name(metadata.get('format')) == 'repoint-mixed-cached-views-v1':
            from repoint.datasets.mixed_cached_views import MixedCachedViewDataset
            return MixedCachedViewDataset(data[f"{split}_path"], source_path, split=split)
        return CachedViewDataset(data[f"{split}_path"], source_path, split=split)
    corruption = None if source_path else CorruptionConfig(**config["corruption_config"])
    return PairedPointCloudDataset(data[f"{split}_path"], source_path, corruption,
                                  seed=config["training"]["seed"] + 23)


def data_signature(dataset):
    from repoint.datasets.cached_views import CachedViewDataset
    if isinstance(dataset, CachedViewDataset):
        return dataset.signature()
    if isinstance(dataset, PairedPointCloudDataset):
        signature = {"clean": data_signature(dataset.clean_dataset),
                     "corruption_config": (asdict(dataset.corruption_config)
                                           if dataset.corruption_config is not None else None),
                     "seed": dataset.seed}
        if dataset.source_dataset is not None:
            signature["source"] = data_signature(dataset.source_dataset)
        return signature
    files = dataset.files or [dataset.path]
    return {"path": str(dataset.path.resolve()), "count": len(dataset),
            "num_points": dataset.num_points,
            "files": [{"name": str(p.resolve()), "size": p.stat().st_size,
                       "mtime_ns": p.stat().st_mtime_ns} for p in files]}


def batch_to_device(batch, device):
    """Move both paired endpoints without changing their correspondence."""
    if not isinstance(batch, dict) or not {"clean", "source"}.issubset(batch):
        raise ValueError("Bridge training requires paired clean and source tensors")
    return (batch["clean"].to(device, non_blocking=device.type == "cuda"),
            batch["source"].to(device, non_blocking=device.type == "cuda"))


def batch_loss(denoiser, clean, source, **kwargs):
    if source is None:
        raise ValueError("Bridge training requires a source endpoint")
    return denoiser.training_loss(clean, source=source, **kwargs)


def rng_state():
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": {"kind": numpy_state[0],
                  "keys": torch.from_numpy(numpy_state[1].astype(np.int64)),
                  "position": int(numpy_state[2]), "has_gauss": int(numpy_state[3]),
                  "cached_gaussian": float(numpy_state[4])},
        "torch": torch.get_rng_state(),
        "cuda": [],
    }
    if torch.cuda.is_available():
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            state["cuda_device"] = torch.cuda.current_device()
            state["cuda"] = [torch.cuda.get_rng_state(state["cuda_device"])]
        else:
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state["kind"], numpy_state["keys"].cpu().numpy().astype(np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"],
                         numpy_state["cached_gaussian"]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        if "cuda_device" in state:
            if state["cuda_device"] != torch.cuda.current_device() or len(state["cuda"]) != 1:
                raise ValueError("Per-rank CUDA RNG differs from the current local device")
            torch.cuda.set_rng_state(state["cuda"][0], torch.cuda.current_device())
        else:
            torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def preserve_rng():
    """Diagnostics cannot advance the stochastic training stream."""
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def validate_budget_extension_schedule(scheduler_state, steps_per_epoch, training,
                                       next_step=None):
    """Validate an explicitly prepared extension without changing resume policy."""
    if not isinstance(scheduler_state, dict):
        raise ValueError("Scheduler state must be an object")
    if "budget_extension" not in scheduler_state:
        return None
    extension = scheduler_state["budget_extension"]
    required = {"start_step", "start_lr", "warmup_steps"}
    if not isinstance(extension, dict) or set(extension) != required:
        raise ValueError("Budget extension must contain start_step, start_lr and warmup_steps")
    if (type(steps_per_epoch) is not int or steps_per_epoch < 1
            or type(training["epochs"]) is not int or training["epochs"] < 1):
        raise ValueError("Budget extension requires a positive epoch/step budget")
    total = training["epochs"] * steps_per_epoch
    start, warmup, rate = (extension["start_step"], extension["warmup_steps"],
                           extension["start_lr"])
    if type(start) is not int or start < 1:
        raise ValueError("Budget extension start_step must be a positive integer")
    if type(warmup) is not int or warmup < 1 or start + warmup >= total:
        raise ValueError("Budget extension warmup must finish within the new training budget")
    if (isinstance(rate, bool) or not isinstance(rate, (int, float))
            or not math.isfinite(rate) or not training["min_lr"] <= rate <= training["lr"]):
        raise ValueError("Budget extension start_lr must be finite and between min_lr and lr")
    if scheduler_state.get("kind") != "warmup_cosine":
        raise ValueError("Budget extension requires the warmup_cosine scheduler")
    if scheduler_state.get("steps_per_epoch") != steps_per_epoch:
        raise ValueError("Budget extension steps_per_epoch differs from the training sampler")
    if next_step is not None:
        if type(next_step) is not int or not start <= next_step <= total:
            raise ValueError("Budget extension recovery step is outside its training budget")
        if (type(scheduler_state.get("next_step")) is not int
                or scheduler_state["next_step"] != next_step):
            raise ValueError("Budget extension scheduler cursor differs from the recovery step")
    return extension


def lr_for_step(step, steps_per_epoch, training, scheduler_state=None):
    total = training["epochs"] * steps_per_epoch
    warmup = min(training.get("warmup_steps", training["warmup_epochs"] * steps_per_epoch), total)
    if step < warmup:
        rate = training["lr"] * (step + 1) / warmup
    else:
        fraction = min(1.0, (step - warmup) / max(1, total - warmup - 1))
        rate = training["min_lr"] + 0.5 * (training["lr"] - training["min_lr"]) * (
            1 + math.cos(math.pi * fraction))
    if scheduler_state is not None:
        extension = validate_budget_extension_schedule(scheduler_state, steps_per_epoch, training)
        if extension is not None and extension["start_step"] <= step:
            elapsed = step - extension["start_step"]
            if elapsed < extension["warmup_steps"]:
                amount = elapsed / extension["warmup_steps"]
                rate = extension["start_lr"] + amount * (rate - extension["start_lr"])
    return rate


def autocast_context(device, precision):
    if precision == "bf16":
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def diagnostic_loader(dataset, batch_size):
    # Deterministic datasets and a separate loader generator preserve training RNG.
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                      generator=torch.Generator().manual_seed(7717))


class RequestedPause(Exception):
    pass


@torch.no_grad()
def evaluate(denoiser, dataset, training, device, pause_requested):
    """Fixed marginal diagnostics on training rows or an independent split."""
    denoiser.eval()
    per_time = []
    for index, value in enumerate(training["probe_times"]):
        generator = torch.Generator(device=device).manual_seed(training["seed"] + 700001 + index)
        v_sum, mse_sum, examples = 0.0, 0.0, 0
        for batch in diagnostic_loader(dataset, training["batch_size"]):
            if pause_requested():
                raise RequestedPause()
            points, source = batch_to_device(batch, device)
            noise = torch.randn(points.shape, generator=generator, device=device,
                                dtype=torch.float32)

            time_batch = torch.full((len(points),), value, device=device)
            with autocast_context(device, training["precision"]):
                result = batch_loss(denoiser, points, source, time=time_batch, noise=noise)
            mse = (result["x_pred"].float() - points.float()).square().mean()
            loss_value, mse_value = result["loss"].item(), mse.item()
            if not math.isfinite(loss_value) or not math.isfinite(mse_value):
                raise RuntimeError("Non-finite fixed-noise diagnostic")
            v_sum += loss_value * len(points)
            mse_sum += mse_value * len(points)
            examples += len(points)
        row = {"time": value, "samples": examples,
               "v_loss": v_sum / examples, "x_mse": mse_sum / examples}
        row["bridge_loss"] = row["v_loss"]
        per_time.append(row)
    metrics = {"model": "ema", "fixed_noise": True,
               "v_loss": sum(x["v_loss"] for x in per_time) / len(per_time),
               "x_mse": sum(x["x_mse"] for x in per_time) / len(per_time),
               "per_time": per_time, "samples": len(dataset)}
    # Keep journal keys usable by existing monitoring tools and label their meaning.
    metrics.update(model_type="schrodinger_bridge", objective=denoiser.objective,
                   paired=True, loss=metrics["v_loss"], bridge_loss=metrics["v_loss"])
    return metrics


@torch.no_grad()
def save_samples(denoiser, references, training, device, output, epoch):
    directory = output / "samples" / f"epoch_{epoch:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    count = min(training["sample_count"], len(references))
    rows = [references[i] for i in range(count)]
    clean = torch.stack([row["clean"] for row in rows])
    initial = torch.stack([row["source"] for row in rows]).to(device)
    with preserve_rng():
        torch.manual_seed(training["seed"] + 900001)
        with autocast_context(device, training["precision"]):
            generated = denoiser.sample(initial, steps=training["sample_steps"],
                                        method=training["sample_method"])
    if not torch.isfinite(generated).all():
        raise RuntimeError("Non-finite sample coordinates")
    generated = generated.float().cpu().numpy()
    clean = clean.numpy()
    # Existing filenames remain available to training artifact consumers.
    np.save(directory / "generated.npy", generated)
    np.save(directory / "training_reference.npy", clean)
    interpretation = "Paired raw sensory input, GT and diffusion reconstructions in a shared input-normalized frame."
    metadata = {
        "epoch": epoch, "model": "ema", "steps": training["sample_steps"],
        "method": training["sample_method"], "noise_seed": training["seed"] + 900001,
        "interpretation": interpretation,
        "up_axis": training.get("sample_up_axis", "y"),
    }
    source = initial.float().cpu().numpy()
    np.save(directory / "source.npy", source)
    np.save(directory / "reconstructed.npy", generated)
    metadata.update(model_type="schrodinger_bridge", paired=True, start_time=0.0)
    atomic_json(directory / "metadata.json", metadata)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    clouds = [generated, clean, source]
    lower, upper = min(x.min() for x in clouds), max(x.max() for x in clouds)
    half = max((upper - lower) * 0.55, 0.1)
    center = (upper + lower) / 2
    columns = 3
    figure = plt.figure(figsize=(5 * columns, count * 4), layout="constrained")
    try:
        for row in range(count):
            panels = ((source[row], "#ce6a35", "raw sensory input"),
                      (generated[row], "#2474b5", "diffusion"),
                      (clean[row], "#228b55", "GT"))
            for column, (cloud, color, title) in enumerate(panels):
                axes = figure.add_subplot(count, columns, row * columns + column + 1, projection="3d")
                axes.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], s=2, c=color, alpha=0.8)
                axes.set_title(title)
                axes.set_xlabel("X"); axes.set_ylabel("Y"); axes.set_zlabel("Z")
                axes.set_xlim(center - half, center + half)
                axes.set_ylim(center - half, center + half)
                axes.set_zlim(center - half, center + half)
                axes.set_box_aspect((1, 1, 1)); axes.view_init(elev=20, azim=35, vertical_axis=training.get("sample_up_axis", "y"))
        label = "raw sensory input / diffusion / GT | Shared input-normalized scale"
        figure.suptitle(f"repoint EMA epoch {epoch}: {label}")
        figure.savefig(directory / "reconstruction.png", dpi=130)
    finally:
        plt.close(figure)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", choices=("auto", "off", "required"), default="auto")
    parser.add_argument("--continuation-script", help="Shell script invoked after a safe signal checkpoint")
    parser.add_argument("--max-steps", type=int, help="Pause at this total optimizer step; does not complete the run")
    parser.add_argument("--device", default="cuda")
    parser.add_argument('--resume-from-world-size', type=int,
                        default=int(os.environ['REPOINT_RESUME_FROM_WORLD_SIZE']) if os.environ.get('REPOINT_RESUME_FROM_WORLD_SIZE') else None)
    return parser


def _main(argv, runtime):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    config_path, output = Path(args.config).resolve(), Path(args.output_dir).resolve()
    archive_path = output / "training_record.zip"
    if (archive_path.exists() or archive_path.is_symlink()) and not (output / "latest.pt").exists():
        message = f"Archived training records exist at {archive_path}; this directory cannot start training."
        try:
            with zipfile.ZipFile(archive_path) as archive:
                archived_status = json.loads(archive.read("status.json"))
                if isinstance(archived_status, dict) and archived_status.get("status") == "completed":
                    message = f"Training already completed and archived at {archive_path}; this directory cannot start training."
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, RuntimeError, NotImplementedError):
            pass
        parser.error(message + " Restore records into a separate directory for recovery, or choose a new output directory.")
    config = read_config(config_path)
    training = config["training"]
    validation_policy = load_validation_policy(output, config_path)
    validation_every = validation_policy['every_epochs'] if validation_policy else 1
    mode = adaptation_mode(config)
    loss_label = "bridge_loss"
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    if args.resume == "off" and (latest.exists() or (output / "metrics.jsonl").exists()):
        parser.error("--resume off refuses an existing checkpoint or metrics file")
    if args.resume == "required" and not latest.is_file():
        parser.error("--resume required needs output-dir/latest.pt")
    if not latest.exists() and (output / "metrics.jsonl").exists():
        parser.error("Existing metrics without a recovery checkpoint; choose a new run directory")
    continuation = Path(args.continuation_script).resolve() if args.continuation_script else None
    if continuation and not continuation.is_file():
        parser.error("continuation-script does not exist")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requires a GPU compute allocation")
    device = runtime.initialize(device)
    microbatch_policy = load_microbatch_policy(output, config_path,
        global_batch_size=training['batch_size'], world_size=runtime.world_size)
    execution_microbatch = (microbatch_policy['micro_batch_size'] if microbatch_policy
        else training.get('micro_batch_size', math.ceil(training['batch_size'] / runtime.world_size)))
    # Diagnostics run only on rank zero. Bound their batch by the size each
    # training GPU handles instead of sending the whole global batch to it.
    diagnostic_training = (dict(training, batch_size=(training["batch_size"] + runtime.world_size - 1)
                               // runtime.world_size) if runtime.enabled else training)
    if 'micro_batch_size' in training:
        diagnostic_training = dict(diagnostic_training,
            batch_size=min(diagnostic_training['batch_size'], training['micro_batch_size']))
    parallel_diagnostics = runtime.enabled and (
        validation_policy['distributed'] if validation_policy
        else os.environ.get('REPOINT_DISTRIBUTED_VALIDATION') == '1')
    if device.type == "cuda" and training["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support the configured BF16 precision")
    random.seed(training["seed"])
    np.random.seed(training["seed"] % 2**32)
    torch.manual_seed(training["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(training["seed"])
    metadata_path = Path(config["data"]["train_path"]).parent / "metadata.json"
    if not metadata_path.is_file():
        raise ValueError("Bridge training requires a completed source_frame_v1 coordinate manifest")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "complete" or metadata.get("coordinate_protocol") != "source_frame_v1":
        raise ValueError("Corrected bridge requires a completed source_frame_v1 cache")
    split = metadata["splits"]["train"]
    root = metadata_path.parent
    compact_pairs = format_name(metadata.get('format')) in ('repoint-cached-multiview-pairs-v3', 'repoint-mixed-cached-views-v1')
    target_file = 'metadata.json' if compact_pairs else split['points_file']
    source_file = 'metadata.json' if compact_pairs else split['source_points_file']
    if (root / target_file).resolve() != Path(config["data"]["train_path"]):
        raise ValueError("Bridge target path differs from its coordinate manifest")
    if (root / source_file).resolve() != Path(config["data"].get("train_source_path", "")):
        raise ValueError("Bridge source path differs from its coordinate manifest")
    coordinate_identity = {"name": "source_frame_v1", "cache_metadata_sha256": file_sha256(metadata_path)}
    normalization = metadata.get("normalization", {})
    if normalization.get("name") == "source_center_fixed_metric_v1":
        scale = normalization.get("scale_m")
        if (type(scale) not in (int, float) or not math.isfinite(scale)
                or scale <= 0 or normalization.get("unit") != "meters"):
            raise ValueError("Fixed metric coordinates require a positive meter scale")
        coordinate_identity["normalization"] = {
            "name": normalization["name"], "scale_m": scale, "unit": "meters"}
    train_data = make_dataset(config, "train")
    joint = None
    if "joint_regressor" in config:
        from repoint.training.joint_regressor import build_joint_training
        joint = build_joint_training(config["joint_regressor"], train_data, device,
                                       training["precision"], training["ema_decay"], training=training)
    independent_validation = (make_dataset(config, "validation")
                              if config["data"].get("validation_path") else None)
    signatures = {"train": data_signature(train_data)}
    signatures["coordinate_protocol"] = coordinate_identity
    if joint is not None:
        signatures["joint_regressor"] = joint.signature
    if independent_validation is not None:
        if independent_validation.num_points != train_data.num_points:
            raise ValueError("Validation point count differs from training point count")
        signatures["validation"] = data_signature(independent_validation)
    # Test path metadata is recorded now, but its point arrays are not read for training.
    for key in ("test_path", "test_source_path"):
        if config["data"].get(key):
            test_path = Path(config["data"][key])
            if not test_path.is_file() or test_path.suffix not in (".npy", ".json"):
                raise ValueError(f"data.{key} must be an existing [S,N,3] .npy file")
            signature_key = "test_file" if key == "test_path" else "test_source_file"
            signatures[signature_key] = {"path": str(test_path), "size": test_path.stat().st_size,
                                         "mtime_ns": test_path.stat().st_mtime_ns}
    sampler = EpochBatchSampler(len(train_data), training["batch_size"], training["seed"],
                                include_epoch=getattr(train_data, 'epoch_indices', False))
    if runtime.enabled:
        sampler = GlobalBatchShard(sampler, runtime.rank, runtime.world_size)
    loader_kwargs = {"batch_sampler": sampler, "num_workers": training["num_workers"],
                     "pin_memory": device.type == "cuda",
                     "worker_init_fn": worker_init_fn,
                     "generator": torch.Generator().manual_seed(training["seed"] + 400001)}
    if training["num_workers"]:
        loader_kwargs.update(multiprocessing_context="spawn", persistent_workers=True)
    loader = DataLoader(joint.dataset if joint is not None else train_data, **loader_kwargs)
    probe_indices = np.linspace(0, len(train_data) - 1,
                                min(training["probe_samples"], len(train_data)), dtype=np.int64).tolist()
    train_probe = Subset(train_data, probe_indices)
    model_config = DenoiserConfig(**config["model_config"])
    process_config = config["bridge_config"]
    denoiser = build_denoiser(model_config, process_config).to(device)
    ema = copy.deepcopy(denoiser).eval().requires_grad_(False)
    recovering = latest.is_file() and args.resume != "off"
    initialization = None
    if "initialization" in config and not recovering:
        initialization = initialize_weights(denoiser, ema, config, train_data.num_points)
    adaptation = configure_adaptation(denoiser, config)
    train_names = adaptation["trainable_parameter_names"]
    parameters_by_name, ema_by_name = dict(denoiser.named_parameters()), dict(ema.named_parameters())
    train_parameters = [parameters_by_name[name] for name in train_names]
    ema_parameters = [ema_by_name[name] for name in train_names]
    optimizer = (torch.optim.AdamW(train_parameters, lr=training["lr"],
                                  betas=tuple(training["betas"]), weight_decay=training["weight_decay"])
                 if mode != "frozen" else None)
    def frozen_digest(model):
        return state_dict_sha256({name: value for name, value in model.state_dict().items()
                                 if name not in train_names})
    if "adaptation" in config:
        adaptation["initial_frozen_state_sha256"] = frozen_digest(denoiser) if mode != "full" else None
    progress = {"epoch": 0, "next_batch": 0, "partial_loss_sum": 0.0,
                "partial_examples": 0, "partial_steps": 0, "elapsed_seconds": 0.0}
    if joint is not None:
        progress.update(partial_joint_loss_sum=0.0, partial_body_loss_sum=0.0)
    global_step, samples_seen, epoch_metrics, completed = 0, 0, [], False
    step_metrics = []
    test_result = None
    restored_rng = None
    scheduler_state = {}
    distributed_metadata = None
    if recovering:
        restored = torch.load(latest, map_location="cpu", weights_only=True)
        bridge_endpoint_frame(restored)
        if restored.get("format_version") != 2 or not resume_config_matches(restored, config):
            raise ValueError("Resume configuration/format mismatch")
        if restored.get('validation_policy') and validation_policy is None:
            raise ValueError('Recovery requires its saved validation policy request')
        if restored.get('microbatch_policy') and microbatch_policy is None:
            raise ValueError('Recovery requires its saved microbatch policy request')
        if restored["data_signature"] != signatures:
            raise ValueError("Input data changed since the recovery checkpoint")
        denoiser.load_state_dict(restored["model"], strict=True)
        ema.load_state_dict(restored["model_ema"], strict=True)
        if mode == "frozen":
            if restored.get("optimizer") is not None:
                raise ValueError("Frozen recovery must not contain an optimizer")
        else:
            optimizer.load_state_dict(restored["optimizer"])
        if joint is not None:
            joint.load_state_dict(restored["joint_regressor"])
        progress, global_step = restored["progress"], restored["global_step"]
        samples_seen, epoch_metrics = restored["samples_seen"], restored["epoch_metrics"]
        step_metrics = restored.get("step_metrics", [])
        completed, test_result = restored.get("completed", False), restored.get("test_result")
        restored_rng = restored["rng"]
        scheduler_state = restored.get("scheduler", {})
        validate_budget_extension_schedule(scheduler_state, sampler.total_batches,
                                           training, next_step=global_step)
        initialization = restored.get("initialization")
        if "initialization" in config and initialization is None:
            raise ValueError("Recovery checkpoint lost its parent initialization provenance")
        if "adaptation" in config:
            recorded = restored.get("adaptation")
            comparison = {key: value for key, value in adaptation.items()
                          if key not in ("initial_frozen_state_sha256", "optimizer_updates")}
            if (not isinstance(recorded, dict)
                    or any(recorded.get(key) != value for key, value in comparison.items())
                    or recorded.get("optimizer_updates") != global_step):
                raise ValueError("Recovery adaptation mode or trainable parameters differ")
            adaptation = dict(recorded)
            if mode != "full" and (frozen_digest(denoiser) != adaptation.get("initial_frozen_state_sha256")
                                   or frozen_digest(ema) != adaptation.get("initial_frozen_state_sha256")):
                raise ValueError("Frozen model parameters changed in the recovery checkpoint")
            if mode == "frozen" and (global_step != 0 or samples_seen != 0 or epoch_metrics or step_metrics
                                     or restored.get("epoch") != 0):
                raise ValueError("Frozen recovery must represent zero optimizer updates")
        if not 0 <= progress["epoch"] <= training["epochs"]:
            raise ValueError("Checkpoint epoch cursor is invalid")
        sampler.set_cursor(progress["epoch"], progress["next_batch"])
        if "distributed" in restored:
            record = restored["distributed"]
            if (not isinstance(record, dict) or record.get("format_version") != 1
                    or type(record.get('world_size')) is not int or record['world_size'] < 1
                    or record.get("global_batch_size") != training["batch_size"]
                    or record.get("sharding") != "rank_stride_global_batch_v1"
                    or not isinstance(record.get("rng_by_rank"), list)
                    or len(record["rng_by_rank"]) != record['world_size']):
                raise ValueError("Distributed recovery requires the recorded world size and global batch")
            legacy_diagnostic_batch = min(math.ceil(training['batch_size']/record['world_size']),
                training.get('micro_batch_size', training['batch_size']))
            if record['world_size'] != runtime.world_size:
                distributed_metadata, migrated_rng = resize_recovery(record, runtime.world_size,
                    args.resume_from_world_size, global_step=global_step, seed=training['seed'],
                    epoch=progress['epoch'], next_batch=progress['next_batch'])
                restored_rng = migrated_rng[runtime.rank]
            else:
                restored_rng = record["rng_by_rank"][runtime.rank]
                distributed_metadata = {key: value for key, value in record.items() if key != "rng_by_rank"}
            distributed_metadata.setdefault('diagnostic_batch_size', legacy_diagnostic_batch)
            diagnostic_training = dict(diagnostic_training, batch_size=distributed_metadata['diagnostic_batch_size'])
        elif runtime.enabled and progress["next_batch"] != 0:
            raise ValueError("A single-rank checkpoint can enter DDP only at an epoch boundary")
    if runtime.enabled and distributed_metadata is None:
        seed_base = training["seed"] + 2000001 + global_step
        distributed_metadata = {"format_version": 1, "world_size": runtime.world_size,
            "diagnostic_batch_size": diagnostic_training['batch_size'],
            "global_batch_size": training["batch_size"], "sharding": "rank_stride_global_batch_v1",
            "per_rank_batch_sizes": [len(range(rank, training["batch_size"], runtime.world_size))
                                     for rank in range(runtime.world_size)],
            "rng_transition": {"from_world_size": 1 if recovering else 0,
                "at_global_step": global_step, "rank_zero": "preserved_recovery_rng" if recovering else "constructor_rng",
                "other_rank_seeds": [seed_base + rank for rank in range(1, runtime.world_size)]}}
        if runtime.rank > 0:
            # Changing rank count is explicit only for the original epoch boundary.
            # Future recoveries restore each recorded stream instead of reseeding.
            restored_rng = None
    if joint is not None:
        from repoint.training.joint_regressor import JointBridgeModel
        training_model = runtime.wrap(JointBridgeModel(denoiser, joint))
    else:
        training_model = runtime.wrap(denoiser) if mode != "frozen" else denoiser
    def adaptation_record():
        return dict(adaptation, optimizer_updates=global_step)
    metrics_path = output / "metrics.jsonl"
    step_metrics_path = output / "step_metrics.jsonl"
    # A saved checkpoint owns the journal; remove any uncommitted rows on restart.
    def write_initial_records():
        metrics_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in epoch_metrics))
        step_metrics_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in step_metrics))
        atomic_json(output / "config.json", config)
        atomic_json(output / "manifest.json", {
        "training_samples": len(train_data), "num_points": train_data.num_points,
        "model_type": "schrodinger_bridge", "paired": True,
        "source_kind": "paired_file" if train_data.source_dataset is not None else "synthetic_corruption",
        "objective": denoiser.objective,
        **({"zero_noise_loss_normalization": "unit_scale_endpoint_weighted_xyz"}
           if process_config["noise_scale"] == 0 else {}),
        "model_parameters": adaptation["model_parameters"],
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "train_probe_indices": probe_indices, "train_probe_is_validation": False,
        "test_policy": "Evaluate only after all training epochs; never select a checkpoint on test data.",
        "validation_execution": dict(distributed=parallel_diagnostics, every_epochs=validation_every,
                                     final_epoch_always=True, logical_batch_size=diagnostic_training['batch_size']),
        **({"validation_policy": validation_policy} if validation_policy else {}),
        "execution_micro_batch_size": execution_microbatch,
        **({"microbatch_policy": microbatch_policy} if microbatch_policy else {}),
        "data_signature": signatures,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        **({"budget_extension_schedule": scheduler_state["budget_extension"]}
           if "budget_extension" in scheduler_state else {}),
        **({"initialization": initialization} if initialization is not None else {}),
        **({"adaptation": adaptation_record()} if "adaptation" in config else {}),
        **({"distributed": distributed_metadata} if distributed_metadata is not None else {}),
        **({"joint_training": joint.manifest()} if joint is not None else {}),
        })
    runtime.primary_call(write_initial_records)
    signal_request = {"name": None}
    def request_stop(signum, frame):
        signal_request["name"] = signal.Signals(signum).name
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    def pause_requested():
        signal_request["name"] = runtime.signal(signal_request["name"])
        return signal_request["name"] is not None
    def local_pause_requested():
        return signal_request["name"] is not None
    started = time.monotonic()
    prior_elapsed = progress["elapsed_seconds"]
    def write_status(status, **extra):
        def save_status():
            atomic_json(output / "status.json", {
            "status": status, "epoch": progress["epoch"], "next_batch": progress["next_batch"],
            "target_epochs": training["epochs"], "global_step": global_step,
            "samples_seen": samples_seen, "training_samples": len(train_data),
            "gpu_peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "elapsed_seconds": prior_elapsed + time.monotonic() - started,
            "job_id": os.environ.get("SLURM_JOB_ID"), "hostname": socket.gethostname(),
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), **extra,
            "validation_execution": dict(distributed=parallel_diagnostics, every_epochs=validation_every),
            "execution_micro_batch_size": execution_microbatch,
            **({"adaptation": adaptation_record()} if "adaptation" in config else {}),
            **({"world_size": runtime.world_size, "global_batch_size": training["batch_size"],
                "per_rank_batch_sizes": distributed_metadata["per_rank_batch_sizes"]}
               if distributed_metadata is not None else {}),
            })
        runtime.primary_call(save_status)
    def checkpoint(*, retain_epoch=False):
        if "adaptation" in config and mode != "full" and (completed or global_step == 0):
            expected = adaptation["initial_frozen_state_sha256"]
            if frozen_digest(denoiser) != expected or frozen_digest(ema) != expected:
                raise ValueError("A frozen parameter or buffer changed during adaptation")
        rank_rng = runtime.gather_rng(rng_state())
        progress["elapsed_seconds"] = prior_elapsed + time.monotonic() - started
        def save_checkpoint():
            snapshot = {"format_version": 2, "model_config": model_config.serialized(),
                    **process_metadata(denoiser), "model": denoiser.state_dict(),
                    "model_ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict() if optimizer is not None else None,
                    "scheduler": {"kind": "none" if mode == "frozen" else "warmup_cosine", "next_step": global_step,
                                  "steps_per_epoch": sampler.total_batches,
                                  **({"budget_extension": scheduler_state["budget_extension"]}
                                     if "budget_extension" in scheduler_state else {})},
                    "scaler": {}, "rng": rank_rng[0], "progress": dict(progress),
                    "epoch": progress["epoch"], "global_step": global_step,
                    "num_points": train_data.num_points, "samples_seen": samples_seen,
                    "training_config": config, "data_signature": signatures,
                    **({"validation_policy": validation_policy} if validation_policy else {}),
                    **({"microbatch_policy": microbatch_policy} if microbatch_policy else {}),
                    "epoch_metrics": epoch_metrics, "completed": completed,
                    "step_metrics": step_metrics,
                    "test_result": test_result,
                    **({"initialization": initialization} if initialization is not None else {}),
                    **({"adaptation": adaptation_record()} if "adaptation" in config else {}),
                    **({"distributed": {**distributed_metadata, "rng_by_rank": rank_rng}}
                       if distributed_metadata is not None else {}),
                    "args": {"config": str(config_path), "output_dir": str(output),
                             "num_points": train_data.num_points}}
            if joint is not None:
                snapshot["joint_regressor"] = joint.state_dict()
                snapshot["joint_training"] = joint.manifest()
                if completed:
                    regressor = joint.inference_checkpoint(progress["epoch"], global_step, completed=True)
                    pairing = dict(joint.manifest(), epoch=progress["epoch"], global_step=global_step,
                                   regressor_weights_sha256=state_dict_sha256(regressor["model"]))
                    regressor["joint_training"] = pairing
                    snapshot["joint_training"] = pairing
                    key = "native_regressor" if format_name(regressor["checkpoint_type"]) == "repoint_native_regressor" else "smplh_regressor"
                    snapshot[key] = regressor
            temporary = latest.with_name(latest.name + ".tmp")
            torch.save(snapshot, temporary)
            temporary.replace(latest)
            if retain_epoch:
                retain_epoch_checkpoint(output, snapshot, training.get("checkpoint_every_epochs", 0))
            if completed:
                export_final_artifacts(output, snapshot)
        runtime.primary_call(save_checkpoint)
    def pause(reason):
        signal_request["name"] = runtime.signal(signal_request["name"])
        checkpoint()
        write_status("paused", reason=reason, signal=signal_request["name"])
        if not runtime.primary:
            return
        print(f"Paused safely: reason={reason} step={global_step} epoch={progress['epoch']} next_batch={progress['next_batch']}", flush=True)
        if signal_request["name"] == "SIGUSR1" and continuation:
            environment = dict(os.environ, REPOINT_CONFIG=str(config_path),
                               REPOINT_OUTPUT_DIR=str(output),
                               REPOINT_PARENT_JOB_ID=os.environ.get("SLURM_JOB_ID", ""))
            result = subprocess.run(["bash", str(continuation), "--config", str(config_path),
                                     "--output-dir", str(output)], env=environment,
                                    text=True, capture_output=True, check=True)
            atomic_json(output / "continuation.json", {
                "script": str(continuation), "parent_job_id": os.environ.get("SLURM_JOB_ID"),
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip(),
                "submitted_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})
            print(f"Continuation submitted: {result.stdout.strip()}", flush=True)
    # Constructor and loader setup use only seed-controlled RNG; restore the
    # training stream after all modules/optimizer/recovery IO are initialized.
    if restored_rng is not None:
        restore_rng(restored_rng)
    elif runtime.enabled and runtime.rank > 0:
        rank_seed = distributed_metadata["rng_transition"]["other_rank_seeds"][runtime.rank - 1]
        random.seed(rank_seed)
        np.random.seed(rank_seed % 2**32)
        torch.manual_seed(rank_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(rank_seed)
    if completed:
        def recover_final_artifacts():
            retain_epoch_checkpoint(output, restored, training.get("checkpoint_every_epochs", 0),
                                    missing_only=True)
            export_final_artifacts(output, restored, missing_only=True)
        runtime.primary_call(recover_final_artifacts)
        write_status("completed", test_result=test_result)
        if runtime.primary:
            print(f"Already completed {training['epochs']} epochs: {latest}", flush=True)
        return
    if mode == "frozen":
        # Materialize exact pretrained weights for this dataset's coordinate
        # identity. There is no optimizer, training epoch, loss curve or model
        # selection; the independent evaluation job owns full-test inference.
        train_mode(denoiser, mode)
        if (state_dict_sha256(denoiser.state_dict()) != initialization["source_weights_sha256"]
                or state_dict_sha256(ema.state_dict()) != initialization["source_weights_sha256"]):
            raise ValueError("Frozen materialization differs from pretrained EMA")
        completed = True
        checkpoint()
        write_status("completed", phase="frozen_materialization", test_result=None)
        if runtime.primary:
            print(f"Frozen pretrained Bridge ready for testing: zero epochs, zero optimizer updates; {latest}", flush=True)
        return
    if runtime.primary:
        print(f"Training repoint: samples={len(train_data)} points={train_data.num_points} "
          f"parameters={sum(p.numel() for p in train_parameters)} device={device} "
          f"precision={training['precision']} starting_step={global_step} world_size={runtime.world_size} "
          f"global_batch_size={training['batch_size']}", flush=True)
        print(f"Execution micro_batch_size={execution_microbatch}", flush=True)
        print(f"Validation execution: distributed={parallel_diagnostics} every_epochs={validation_every} "
              f"final_epoch_always=True logical_batch_size={diagnostic_training['batch_size']}", flush=True)
    write_status("running", phase="training")
    try:
        checkpoint()  # An initial recovery state exists even during the first epoch.
        while progress["epoch"] < training["epochs"]:
            if pause_requested():
                raise RequestedPause()
            if args.max_steps is not None and global_step >= args.max_steps:
                pause("max_steps")
                return
            epoch = progress["epoch"]
            sampler.set_cursor(epoch, progress["next_batch"])
            first_batch = progress["next_batch"]
            train_mode(denoiser, mode)
            if joint is not None:
                joint.train()
            # Start before the iterator fetches the batch, so the logged batch
            # duration includes DataLoader wait as well as the optimizer update.
            step_started = time.monotonic()
            for offset, batch in enumerate(loader):
                batch_index = first_batch + offset
                if pause_requested():
                    raise RequestedPause()
                points, source_points = batch_to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                lr = lr_for_step(global_step, sampler.total_batches, training, scheduler_state)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                if joint is not None:
                    joint.zero_grad()
                    regressor_lr = lr_for_step(global_step, sampler.total_batches,
                        dict(training, lr=joint.spec["lr"], min_lr=joint.spec["min_lr"]))
                    joint.set_lr(regressor_lr)
                local_count = sampler.local_count(batch_index) if runtime.enabled else len(points)
                batch_count = sampler.global_count(batch_index) if runtime.enabled else len(points)
                if joint is not None:
                    statistics = joint_backward(training_model, points, source_points, batch,
                        micro_batch_size=execution_microbatch, local_count=local_count,
                        global_count=batch_count, world_size=runtime.world_size, precision=training['precision'])
                    loss, bridge_loss = statistics['loss'], statistics['bridge']
                    reduced = runtime.mean_statistics(statistics, local_count, batch_count)
                    body_loss_value, joint_loss_value = reduced['body'], reduced['loss']
                    body_components = {key[5:]: value for key, value in reduced.items() if key.startswith('body_')}
                elif 'micro_batch_size' in training or microbatch_policy:
                    loss = bridge_backward(training_model, points, source_points,
                        micro_batch_size=execution_microbatch, local_count=local_count,
                        global_count=batch_count, world_size=runtime.world_size, precision=training['precision'])
                    bridge_loss = loss
                else:
                    with autocast_context(device, training["precision"]):
                        # DDP must observe forward; .module.training_loss bypasses its reducer.
                        loss = training_model(points, source_points)
                    bridge_loss = loss
                    # Correct DDP's rank average for uneven tails and dummy rows.
                    (loss * (runtime.world_size * local_count / batch_count)).backward()
                if not runtime.enabled:
                    loss_value = bridge_loss.item()
                    if not math.isfinite(loss_value):
                        raise RuntimeError(f"Non-finite training loss at step {global_step + 1}")
                batch_pause_name = None
                if runtime.enabled:
                    # Keep the loss on device through backward. This reduction
                    # also validates coverage/finite loss and shares pause flags.
                    loss_value, batch_pause_name = runtime.batch_statistics(
                        bridge_loss, local_count, batch_count, signal_request["name"])
                    if batch_pause_name is not None:
                        signal_request["name"] = batch_pause_name
                # error_if_nonfinite checks all gradients through their total norm.
                gradient_norm = torch.nn.utils.clip_grad_norm_(train_parameters, training["grad_clip"],
                                                                error_if_nonfinite=True)
                if joint is not None:
                    regressor_gradient_norm = joint.step(training["grad_clip"])
                optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_parameters, train_parameters, 1 - training["ema_decay"])
                    for target, source in zip(ema.buffers(), denoiser.buffers()):
                        target.copy_(source)
                global_step += 1
                samples_seen += batch_count
                progress["next_batch"] = batch_index + 1
                progress["partial_loss_sum"] += loss_value * batch_count
                if joint is not None:
                    progress["partial_joint_loss_sum"] += joint_loss_value * batch_count
                    progress["partial_body_loss_sum"] += body_loss_value * batch_count
                progress["partial_examples"] += batch_count
                progress["partial_steps"] += 1
                if global_step <= 2 or global_step % training["log_every_steps"] == 0:
                    step_row = {
                        "global_step": global_step, "epoch": epoch + 1,
                        "epoch_fraction": epoch + progress["partial_examples"] / len(train_data),
                        "train_batch_v_loss": loss_value,
                        "train_epoch_running_v_loss": progress["partial_loss_sum"] / progress["partial_examples"],
                        "lr": lr,
                    }
                    if joint is not None:
                        step_row.update(train_batch_joint_loss=joint_loss_value,
                                        train_batch_body_loss=body_loss_value, regressor_lr=regressor_lr,
                                        regressor_grad_norm=float(regressor_gradient_norm))
                        step_row["body_components"] = {
                            key: float(value.detach()) if torch.is_tensor(value) else float(value)
                            for key, value in body_components.items()}
                    step_metrics.append(step_row)
                    def append_step():
                        with step_metrics_path.open("a") as stream:
                            stream.write(json.dumps(step_row, allow_nan=False) + "\n")
                    runtime.primary_call(append_step)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed = time.monotonic() - step_started
                    if runtime.primary:
                        print(f"epoch={epoch + 1}/{training['epochs']} batch={batch_index + 1}/{sampler.total_batches} "
                          f"step={global_step} {loss_label}={loss_value:.6f} lr={lr:.3e} "
                          f"grad_norm={gradient_norm.item():.4f} batch_seconds={elapsed:.3f} "
                          f"batch_samples_per_second={batch_count / max(elapsed, 1e-9):.2f}", flush=True)
                    write_status("running", phase="training", **{f"last_{loss_label}": loss_value},
                                 **({"last_joint_loss": joint_loss_value, "last_body_loss": body_loss_value,
                                     "regressor_lr": regressor_lr} if joint is not None else {}))
                if global_step % training["checkpoint_every_steps"] == 0:
                    checkpoint()
                # All ranks act on the same reduced flag. Signals arriving after
                # its capture are coordinated by the next iteration's check.
                if (batch_pause_name is not None if runtime.enabled else pause_requested()):
                    raise RequestedPause()
                if args.max_steps is not None and global_step >= args.max_steps:
                    pause("max_steps")
                    return
                step_started = time.monotonic()
            if progress["partial_examples"] != len(train_data):
                raise RuntimeError("Epoch did not cover every training row exactly once")
            row = {"epoch": epoch + 1, "global_step": global_step,
                   "steps": progress["partial_steps"], "samples": progress["partial_examples"],
                   "train_v_loss": progress["partial_loss_sum"] / progress["partial_examples"],
                   "lr": optimizer.param_groups[0]["lr"]}
            row.update(train_bridge_loss=row["train_v_loss"], objective=denoiser.objective,
                       model_type="schrodinger_bridge")
            if joint is not None:
                row.update(train_joint_loss=progress["partial_joint_loss_sum"] / progress["partial_examples"],
                           train_body_loss=progress["partial_body_loss_sum"] / progress["partial_examples"],
                           regressor_lr=joint.optimizer.param_groups[0]["lr"])
            validation_due = independent_validation is not None and validation_is_due(
                epoch + 1, training['epochs'], validation_every)
            if validation_policy:
                row['validation_schedule'] = dict(every_epochs=validation_every,
                    status='evaluated' if validation_due else 'not_due', distributed=parallel_diagnostics)
            write_status('running', phase='validation' if validation_due else 'train_probe',
                         diagnostic_epoch=epoch + 1)
            def diagnostics():
                with preserve_rng():
                    result = {"train_probe": evaluate(ema, train_probe, diagnostic_training, device, local_pause_requested)}
                    if validation_due:
                        result["validation"] = evaluate(ema, independent_validation, diagnostic_training, device,
                                                        local_pause_requested)
                    if training["sample_visualization"] and (
                            (epoch + 1) % training["sample_every_epochs"] == 0
                            or epoch + 1 == training["epochs"]):
                        save_samples(ema, train_probe, training, device, output, epoch + 1)
                    return result
            if parallel_diagnostics:
                from repoint.modules.distributed_diagnostics import evaluate_parallel
                with preserve_rng():
                    row['train_probe'] = evaluate_parallel(ema, train_probe, diagnostic_training,
                        device, local_pause_requested, runtime)
                    if validation_due:
                        row['validation'] = evaluate_parallel(ema, independent_validation, diagnostic_training,
                            device, local_pause_requested, runtime)
                if training['sample_visualization'] and ((epoch+1) % training['sample_every_epochs'] == 0
                        or epoch+1 == training['epochs']):
                    runtime.primary_call(lambda: save_samples(ema, train_probe, training, device, output, epoch+1),
                                         pause_type=RequestedPause)
            else:
                row.update(runtime.primary_call(diagnostics, pause_type=RequestedPause))
            if pause_requested():
                raise RequestedPause()
            epoch_metrics.append(row)
            def append_epoch():
                with metrics_path.open("a") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            runtime.primary_call(append_epoch)
            progress.update(epoch=epoch + 1, next_batch=0, partial_loss_sum=0.0,
                            partial_examples=0, partial_steps=0)
            if joint is not None:
                progress.update(partial_joint_loss_sum=0.0, partial_body_loss_sum=0.0)
            checkpoint(retain_epoch=True)
            write_status("running", phase="training")
            if runtime.primary:
                print(f"Completed epoch={epoch + 1} samples={row['samples']} "
                  f"train_{loss_label}={row['train_v_loss']:.6f} "
                  f"train_probe_ema_{loss_label}={row['train_probe']['v_loss']:.6f}", flush=True)
        if pause_requested():
            raise RequestedPause()
        if config["data"].get("test_path"):
            write_status("running", phase="final_test")
            test_data = make_dataset(config, "test")
            if test_data.num_points != train_data.num_points:
                raise ValueError("Test point count differs from training point count")
            test_result = runtime.primary_call(
                lambda: evaluate(ema, test_data, diagnostic_training, device, local_pause_requested),
                pause_type=RequestedPause)
            test_result.update(split="test", evaluated_after_epochs=training["epochs"],
                               checkpoint_selection="final_epoch_only")
            runtime.primary_call(lambda: atomic_json(output / "test_metrics.json", test_result))
        completed = True
        checkpoint(retain_epoch=True)
        write_status("completed", test_result=test_result)
        if runtime.primary:
            print(f"Completed all {training['epochs']} epochs. Final checkpoint: {latest}", flush=True)
    except RequestedPause:
        pause("signal")
    except BaseException as error:
        if runtime.enabled:
            # An unexpected rank-local failure may occur while another rank is
            # inside backward. Starting a new collective here can deadlock;
            # let torchrun terminate peers and retain the last committed state.
            if runtime.primary:
                try:
                    atomic_json(output / "status.json", {"status": "failed", "epoch": progress["epoch"],
                        "next_batch": progress["next_batch"], "target_epochs": training["epochs"],
                        "global_step": global_step, "world_size": runtime.world_size,
                        "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
                except OSError:
                    pass
            raise
        if pause_requested():
            # SIGTERM can terminate a loader worker before the parent notices
            # its stop flag. The last completed optimizer step is still safe.
            pause("signal")
            return
        write_status("failed", error=f"{type(error).__name__}: {error}",
                     traceback=traceback.format_exc())
        raise


def main(argv=None):
    runtime = DistributedRuntime()
    failed = False
    try:
        return _main(argv, runtime)
    except BaseException:
        failed = True
        raise
    finally:
        # NCCL graceful shutdown waits for outstanding kernels. A failed rank
        # may have unmatched buckets, so exit and let torchrun/destructors abort.
        if not (failed and runtime.enabled):
            runtime.close()


if __name__ == "__main__":
    main()

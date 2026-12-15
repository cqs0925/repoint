"""Differentiable train-only body supervision for the Bridge trainer."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from repoint.formats import format_name
from repoint.models.smplh_regressor import PointNetSMPLHRegressor, RegressorConfig, SMPLHDecoder
from repoint.modules.geometry import body_from_cloud, prepare_regressor_cloud, regressor_input_normalization

DEFAULT_LOSS_WEIGHTS = {"vertex": 1.0, "joint": 1.0, "body_rotation": 0.05,
                       "hand_rotation": 0.0005, "beta": 0.001}
JOINT_LOSS_DEFINITION = "random_time_attached_endpoint_physical_pelvis_body_mse_v1"

def resolve_joint_config(spec, config_path):
    if not isinstance(spec, dict):
        raise ValueError("joint_regressor must be an object")
    allowed = {"checkpoint", "cache_dir", "lr", "min_lr", "weight_decay", "betas", "loss_weight", "loss_weights",
               "initialization", "model_config", "body_model_root", "point_count_policy"}
    if set(spec) - allowed:
        raise ValueError(f"Unknown joint_regressor options: {sorted(set(spec) - allowed)}")
    result = {"lr": 1e-4, "min_lr": 1e-5, "weight_decay": 1e-4, "betas": [0.9, 0.999], "loss_weight": 1.0}
    result.update(spec)
    base = Path(config_path).expanduser().resolve().parent
    initialization = spec.get("initialization", "checkpoint")
    if initialization not in ("checkpoint", "random"):
        raise ValueError("joint_regressor.initialization must be checkpoint or random")
    point_count_policy = spec.get("point_count_policy", "exact")
    if point_count_policy not in ("exact", "dynamic_xyz"):
        raise ValueError("joint_regressor.point_count_policy must be exact or dynamic_xyz")
    if initialization == "random" and "point_count_policy" in spec:
        raise ValueError("joint_regressor.point_count_policy requires checkpoint initialization")
    if initialization == "random":
        if "checkpoint" in spec:
            raise ValueError("Random joint regressor initialization cannot include a checkpoint")
        model_config = spec.get("model_config", {})
        if not isinstance(model_config, dict):
            raise ValueError("joint_regressor.model_config must be an object")
        try:
            result["model_config"] = RegressorConfig(**model_config).serialized()
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid joint_regressor.model_config: {error}") from error
        paths = ("cache_dir",) + (("body_model_root",) if "body_model_root" in spec else ())
    else:
        if "model_config" in spec or "body_model_root" in spec:
            raise ValueError("Checkpoint joint regressor initialization cannot override model_config or body_model_root")
        paths = ("checkpoint", "cache_dir")
    for name in paths:
        value = spec.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"joint_regressor.{name} must be a nonempty path")
        result[name] = str((base / Path(value).expanduser()).resolve())
    for name in ("lr", "min_lr", "weight_decay", "loss_weight"):
        value = result[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < 0 or (name in ("lr", "loss_weight") and value == 0)):
            raise ValueError(f"Invalid joint_regressor.{name}")
    if result["min_lr"] > result["lr"]:
        raise ValueError("joint_regressor.min_lr cannot exceed lr")
    betas = result["betas"]
    if (not isinstance(betas, (list, tuple)) or len(betas) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or not 0 <= v < 1 for v in betas)):
        raise ValueError("joint_regressor.betas must contain two values in [0,1)")
    result["betas"] = list(betas)
    weights = spec.get("loss_weights", {})
    if not isinstance(weights, dict) or set(weights) - set(DEFAULT_LOSS_WEIGHTS):
        raise ValueError("Unsupported joint_regressor.loss_weights")
    weights = {**DEFAULT_LOSS_WEIGHTS, **weights}
    if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
            for v in weights.values()) or not any(weights.values())):
        raise ValueError("Joint loss weights must be finite, nonnegative and not all zero")
    result["loss_weights"] = weights
    return result

def _random_regressor(model_config, device, seed, body_config=None):
    """Initialize the body network without advancing the Bridge RNG streams."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("Random joint regressor initialization requires a nonnegative integer training seed")
    device = torch.device(device)
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        # torch.manual_seed would also mutate every visible CUDA generator.
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        if body_config is not None:
            from repoint.models.native_body import NativePointRegressor
            return NativePointRegressor(RegressorConfig(**model_config), body_config).to(device)
        return PointNetSMPLHRegressor(RegressorConfig(**model_config)).to(device)

class JointTrainingDataset(Dataset):
    """Body labels share exactly the paired training source row order."""
    def __init__(self, paired_dataset, body_dataset):
        from repoint.training.body_regressor import sha256_file
        self.paired_dataset, self.body_dataset = paired_dataset, body_dataset
        self.root = Path(paired_dataset.clean_path).expanduser().resolve().parent
        self.metadata_path = self.root / "metadata.json"
        metadata = json.loads(self.metadata_path.read_text())
        clean_metadata = body_dataset.metadata
        if (metadata.get("status") != "complete" or metadata.get("dataset") not in ("BEHAVE", "SLOPER4D", "M4Human")
                or clean_metadata.get("dataset") != metadata.get("dataset")
                or metadata.get("coordinate_protocol") != "source_frame_v1"):
            raise ValueError("Joint training requires matching complete source_frame_v1 paired/body data")
        expected_clean = metadata.get("source_clean_metadata_sha256")
        if expected_clean and expected_clean != sha256_file(body_dataset.cache_dir / "metadata.json"):
            raise ValueError("Joint clean cache identity differs from paired training data")
        paired, clean = metadata["splits"]["train"], clean_metadata["splits"]["train"]
        if (len(paired_dataset) != len(body_dataset) or paired["count"] != len(body_dataset)
                or paired_dataset.num_points != len(body_dataset.vertex_indices)
                or paired["source_sha256"] != clean["source_sha256"]
                or paired.get("source_file") != clean.get("source_file")
                or (self.root / paired["points_file"]).resolve() != Path(paired_dataset.clean_path).resolve()
                or (self.root / paired["source_points_file"]).resolve() != Path(paired_dataset.source_path).resolve()):
            raise ValueError("Joint paired/body training rows or source identities disagree")
        ids = np.load(self.root / metadata["sampling"]["vertex_indices_file"], allow_pickle=False)
        if not np.array_equal(ids, body_dataset.vertex_indices):
            raise ValueError("Joint bridge/body vertex subsets disagree")
        alignment = {}
        for key in ("source_indices_file", "record_mapping_file", "centers_file", "radii_file"):
            first, second = self.root / paired[key], body_dataset.cache_dir / clean[key]
            first_sha, second_sha = sha256_file(first), sha256_file(second)
            if first_sha != second_sha:
                raise ValueError(f"Joint bridge/body training alignment differs: {key}")
            alignment[key] = {"sha256": first_sha, "bridge_path": str(first), "body_path": str(second)}
        self.sensor_radii_path = self.root / paired["sensor_radii_file"]
        self.sensor_radii = np.load(self.sensor_radii_path, allow_pickle=False, mmap_mode="r")
        if (self.sensor_radii.shape != (len(self),) or not np.isfinite(self.sensor_radii).all()
                or np.any(self.sensor_radii <= 0)):
            raise ValueError("Joint training requires positive measured-source radii in meters")
        self.signature = {"body_data": body_dataset.signature,
                          "paired_metadata_sha256": sha256_file(self.metadata_path),
                          "sensor_radii_sha256": sha256_file(self.sensor_radii_path),
                          "paired_row_alignment": alignment, "count": len(self),
                          "num_points": paired_dataset.num_points, "coordinate_protocol": "source_frame_v1"}
    def __len__(self):
        return len(self.paired_dataset)
    def __getitem__(self, index):
        sample = dict(self.paired_dataset[index])
        labels = self.body_dataset[index]
        sample.update({key: labels[key] for key in ("pose", "betas", "genders")})
        sample["sensor_radius_m"] = torch.tensor(float(self.sensor_radii[index]), dtype=torch.float64)
        return sample
    def __getstate__(self):
        state = dict(self.__dict__)
        state["sensor_radii"] = None
        return state
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.sensor_radii = np.load(self.sensor_radii_path, allow_pickle=False, mmap_mode="r")

def joint_body_loss(prediction, decoded, target, target_betas, x_pred, sensor_radius_m, vertex_indices, weights):
    """Physical pelvis-centered geometry plus fitted rotations/shape supervision.

    Prediction scale uses only the predicted endpoint and measured source
    radius. No ground-truth radius normalizes the prediction, and gradients
    remain attached to both bridge coordinates and body parameters.
    """
    from repoint.training.body_regressor import training_loss
    physical = body_from_cloud(decoded, x_pred, sensor_radius_m, vertex_indices)
    joints = physical["joints"]
    truth_joints = target["raw_joints"].to(joints.dtype)
    predicted = {"vertices": physical["vertices"] - joints[:, :1],
                 "joints": joints - joints[:, :1], "rotations": decoded["rotations"]}
    truth = {"vertices": target["raw_vertices"].to(physical["vertices"].dtype) - truth_joints[:, :1],
             "joints": truth_joints - truth_joints[:, :1], "rotations": target["rotations"]}
    if "sampling_raw_vertices" in decoded:
        # M4Human's fixed IDs address transferred SMPL vertices, not SMPL-X IDs.
        predicted["vertices"] = (decoded["sampling_raw_vertices"].to(joints.dtype)
                                  - decoded["raw_joints"].to(joints.dtype)[:, :1]) * physical["scale"][:, None, None]
        truth["vertices"] = target["sampling_raw_vertices"].to(joints.dtype) - truth_joints[:, :1]
    return training_loss(prediction, predicted, truth, target_betas, vertex_indices, weights)


def validate_regressor_point_transfer(source, body_dataset, target_points):
    """Transfer only original PointNet weights between nested BEHAVE FPS caches.

    The trained source signature remains unchanged. Source and target must have
    identical fitted labels, row order, body assets and physical coordinates;
    only the number of sampled vertices may differ. Both caches are checked
    against their recorded identities before any weights are loaded.
    """
    from repoint.training.body_regressor import sha256_file
    if RegressorConfig(**source["model_config"]).architecture != "pointnet":
        raise ValueError("dynamic_xyz joint regressor transfer supports only the original PointNet")
    source_points = source.get("num_points")
    source_ids, target_ids = source.get("vertex_indices"), body_dataset.vertex_indices.tolist()
    if (type(source_points) is not int or source_points < 1
            or type(target_points) is not int or target_points < 1
            or not isinstance(source_ids, list) or len(source_ids) != source_points
            or len(target_ids) != target_points
            or any(type(value) is not int or not 0 <= value < 6890 for value in source_ids)
            or len(set(source_ids)) != source_points):
        raise ValueError("Dynamic joint regressor transfer requires valid point counts and vertex subsets")
    signature, target_signature = source.get("train_data_signature", {}), body_dataset.signature
    for key in ("source_sha256", "count"):
        if signature.get(key) is None or signature.get(key) != target_signature.get(key):
            raise ValueError(f"Joint initial regressor training identity disagrees: {key}")
    if signature.get("vertex_indices") != source_ids:
        raise ValueError("Source regressor vertex subset disagrees with its training signature")
    source_cache = source.get("config", {}).get("data", {}).get("cache_dir")
    if not isinstance(source_cache, str) or not Path(source_cache).is_absolute():
        raise ValueError("Dynamic joint transfer requires the original absolute source cache path")
    source_root, target_root = Path(source_cache).resolve(), body_dataset.cache_dir
    source_metadata_path, target_metadata_path = source_root / "metadata.json", target_root / "metadata.json"
    source_metadata_sha, target_metadata_sha = sha256_file(source_metadata_path), sha256_file(target_metadata_path)
    if (source_metadata_sha != signature.get("cache_metadata_sha256")
            or target_metadata_sha != target_signature.get("cache_metadata_sha256")):
        raise ValueError("Dynamic joint transfer cache metadata differs from its training signature")
    metadata = json.loads(source_metadata_path.read_text())
    target_metadata = body_dataset.metadata
    if (metadata.get("status") != "complete" or target_metadata.get("status") != "complete"
            or metadata.get("dataset") != "BEHAVE" or target_metadata.get("dataset") != "BEHAVE"
            or metadata.get("num_points") != source_points
            or target_metadata.get("num_points") != target_points):
        raise ValueError("Dynamic joint transfer requires complete BEHAVE caches with matching point counts")
    for key in ("normalization", "coordinates"):
        if not metadata.get(key) or metadata[key] != target_metadata.get(key):
            raise ValueError(f"Dynamic joint transfer changed {key}")
    for key in ("type", "num_betas", "use_pca", "flat_hand_mean"):
        if metadata["body_model"][key] != target_metadata["body_model"][key]:
            raise ValueError("Dynamic joint transfer changed the body model")
    for gender in ("male", "female"):
        if (metadata["body_model"]["assets"][gender]["sha256"]
                != target_metadata["body_model"]["assets"][gender]["sha256"]):
            raise ValueError("Dynamic joint transfer changed the body model assets")
    # Per-region selected counts change with N; the FPS recipe must not change.
    varying = {"vertex_indices", "vertex_indices_file", "head_points_selected",
               "wrist_points_selected", "excluded_region_points_selected"}
    sampling = {key: value for key, value in metadata["sampling"].items() if key not in varying}
    target_sampling = {key: value for key, value in target_metadata["sampling"].items() if key not in varying}
    if sampling != target_sampling or source_ids[:min(source_points, target_points)] != target_ids[:min(source_points, target_points)]:
        raise ValueError("Dynamic joint transfer requires the same nested FPS sampling recipe")
    source_vertex_path = source_root / metadata["sampling"]["vertex_indices_file"]
    target_vertex_path = target_root / target_metadata["sampling"]["vertex_indices_file"]
    for path, ids, cache_metadata in ((source_vertex_path, source_ids, metadata),
                                      (target_vertex_path, target_ids, target_metadata)):
        if (not np.array_equal(np.load(path, allow_pickle=False), ids)
                or cache_metadata["sampling"].get("vertex_indices") != ids):
            raise ValueError("Dynamic joint transfer cache vertex subset disagrees with its checkpoint")
    source_split, target_split = metadata["splits"]["train"], target_metadata["splits"]["train"]
    for split in (source_split, target_split):
        if (split.get("source_sha256") != signature["source_sha256"]
                or split.get("count") != signature["count"]):
            raise ValueError("Dynamic joint transfer source labels or count differ")
    alignment = {}
    for key in ("source_indices_file", "record_mapping_file", "centers_file", "radii_file"):
        source_path, target_path = source_root / source_split[key], target_root / target_split[key]
        source_sha, target_sha = sha256_file(source_path), sha256_file(target_path)
        if source_sha != target_sha:
            raise ValueError(f"Dynamic joint transfer training rows or coordinates differ: {key}")
        alignment[key] = {"sha256": source_sha, "source_path": str(source_path), "target_path": str(target_path)}
    return {"policy": "dynamic_xyz", "source_num_points": source_points, "target_num_points": target_points,
            "source_cache_metadata_sha256": source_metadata_sha, "target_cache_metadata_sha256": target_metadata_sha,
            "source_vertex_indices_sha256": sha256_file(source_vertex_path),
            "target_vertex_indices_sha256": sha256_file(target_vertex_path),
            "training_source_sha256": signature["source_sha256"], "training_count": signature["count"],
            "training_row_alignment": alignment, "parameter_axis_depends_on_point_count": False,
            "strict_state_dict": True, "basis": "shared_point_mlp_max_mean_pooling_nested_fps"}

class JointRegressorTraining:
    def __init__(self, spec, paired_dataset, device, precision, ema_decay, *, training):
        from repoint.training.body_regressor import CleanSMPLHTrainingDataset, resolve_body_model_root, sha256_file
        from repoint.evaluation.behave import validate_completed_regressor
        self.spec, self.training = copy.deepcopy(spec), copy.deepcopy(training)
        self.device, self.precision, self.ema_decay = torch.device(device), precision, ema_decay
        source = None
        if spec.get("initialization", "checkpoint") != "random":
            path = Path(spec["checkpoint"])
            source_sha = sha256_file(path)
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            source = artifact.get("smplh_regressor", artifact)
            if format_name(source.get("checkpoint_type")) != "repoint_smplh_regressor":
                raise ValueError("Joint BEHAVE training requires an SMPL-H regressor checkpoint")
            validate_completed_regressor(source)
            if sha256_file(path) != source_sha:
                raise ValueError("Joint initialization checkpoint changed while loading")
        body_dataset = CleanSMPLHTrainingDataset(spec["cache_dir"])
        self.dataset = JointTrainingDataset(paired_dataset, body_dataset)
        point_transfer = None
        if source is not None:
            if spec.get("point_count_policy", "exact") == "dynamic_xyz":
                point_transfer = validate_regressor_point_transfer(source, body_dataset, paired_dataset.num_points)
            else:
                for key in ("cache_metadata_sha256", "source_sha256", "count", "vertex_indices"):
                    if source.get("train_data_signature", {}).get(key) != body_dataset.signature.get(key):
                        raise ValueError(f"Joint initial regressor training identity disagrees: {key}")
                if (not np.array_equal(source["vertex_indices"], body_dataset.vertex_indices)
                        or source.get("num_points") != paired_dataset.num_points):
                    raise ValueError("Joint initial regressor point subset or count disagrees")
            self.body_root = resolve_body_model_root(
                {"data": {"body_model_root": source["resolved_body_model_root"]}}, body_dataset)
            self.model_config = copy.deepcopy(source["model_config"])
            self.model = PointNetSMPLHRegressor(RegressorConfig(**self.model_config)).to(self.device)
            self.model.load_state_dict(source["model"], strict=True)
        else:
            self.body_root = resolve_body_model_root(
                {"data": {"body_model_root": spec.get("body_model_root")}}, body_dataset)
            self.model_config = RegressorConfig(**spec.get("model_config", {})).serialized()
            self.model = _random_regressor(self.model_config, self.device, training.get("seed"))
        self.model.requires_grad_(True)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.decoder = SMPLHDecoder(self.body_root).eval().requires_grad_(False).to(self.device)
        self.vertex_indices = torch.as_tensor(body_dataset.vertex_indices, device=self.device, dtype=torch.long)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=spec["lr"],
            betas=tuple(spec["betas"]), weight_decay=spec["weight_decay"])
        if source is not None:
            self.initialization = {
                "kind": "weights_only", "checkpoint": str(path), "sha256": source_sha,
                "source_epoch": source["epoch"], "source_global_step": source.get("global_step"),
                "source_completed": True, "optimizer_reset": True,
                "source_regressor_input_normalization": regressor_input_normalization(source),
                "target_regressor_input_normalization": "own_cloud"}
            if point_transfer is not None:
                self.initialization["point_count_transfer"] = point_transfer
        else:
            self.initialization = {
                "kind": "random", "seed": training["seed"], "model_config": copy.deepcopy(self.model_config),
                "optimizer_reset": True, "rng_isolated": True,
                "target_regressor_input_normalization": "own_cloud",
                "body_model_assets": copy.deepcopy(body_dataset.metadata["body_model"]["assets"])}
        self.body_data_signature = copy.deepcopy(body_dataset.signature)
        self.signature = {**self.dataset.signature, "body_model_root": str(self.body_root),
            "model_config": self.model_config, "precision": precision, "ema_decay": ema_decay,
            "loss_definition": JOINT_LOSS_DEFINITION, "regressor_input_normalization": "own_cloud"}
    def train(self):
        self.model.train()
        self.decoder.eval()
        self.ema.eval()
    def set_lr(self, lr):
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("Joint regressor LR must be finite and nonnegative")
        for group in self.optimizer.param_groups:
            group["lr"] = lr
    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)
    def loss(self, x_pred, batch):
        labels = {key: batch[key].to(self.device, non_blocking=True)
                  for key in ("pose", "betas", "genders", "sensor_radius_m")}
        with torch.no_grad():
            target = self.decoder.from_parameters(labels["pose"], labels["betas"], labels["genders"])
        cloud = prepare_regressor_cloud(x_pred.float())[0]
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            prediction = self.model(cloud, labels["genders"])
        prediction = {key: value.float() for key, value in prediction.items()}
        decoded = self.decoder(prediction, labels["genders"])
        total, components = joint_body_loss(prediction, decoded, target, labels["betas"], x_pred.float(),
            labels["sensor_radius_m"], self.vertex_indices, self.spec["loss_weights"])
        if not bool(torch.isfinite(total)):
            raise RuntimeError("Non-finite joint body training loss")
        return self.spec["loss_weight"] * total, components
    def step(self, grad_clip):
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip, error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.model.parameters()), 1 - self.ema_decay)
            for target, source in zip(self.ema.buffers(), self.model.buffers()):
                target.copy_(source)
        return norm
    def state_dict(self):
        return {"format_version": 1, "config": copy.deepcopy(self.spec), "training": copy.deepcopy(self.training),
                "signature": copy.deepcopy(self.signature), "initialization": copy.deepcopy(self.initialization),
                "model": self.model.state_dict(), "model_ema": self.ema.state_dict(), "optimizer": self.optimizer.state_dict()}
    def load_state_dict(self, state):
        if (state.get("format_version") != 1 or state.get("config") != self.spec
                or state.get("training") != self.training or state.get("signature") != self.signature
                or state.get("initialization") != self.initialization):
            raise ValueError("Joint regressor recovery config, data, or initialization disagrees")
        self.model.load_state_dict(state["model"], strict=True)
        self.ema.load_state_dict(state["model_ema"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
    def inference_checkpoint(self, epoch, global_step, completed):
        config = {"format_version": 1, "model_config": copy.deepcopy(self.model_config),
                  "data": {"cache_dir": self.spec["cache_dir"], "body_model_root": str(self.body_root)},
                  "training": {**copy.deepcopy(self.training), "lr": self.spec["lr"], "min_lr": self.spec["min_lr"],
                               "weight_decay": self.spec["weight_decay"], "betas": list(self.spec["betas"])},
                  "loss": copy.deepcopy(self.spec["loss_weights"]), "regressor_input_normalization": "own_cloud"}
        if self.initialization.get("kind") == "random":
            config["initialization"] = copy.deepcopy(self.initialization)
        return {"format_version": 1, "checkpoint_type": "repoint_smplh_regressor", "config": config,
                "model_config": copy.deepcopy(self.model_config), "model": self.ema.state_dict(), "weights_type": "ema",
                "resolved_body_model_root": str(self.body_root), "vertex_indices": self.vertex_indices.detach().cpu().tolist(),
                "train_data_signature": copy.deepcopy(self.body_data_signature),
                "num_points": self.dataset.paired_dataset.num_points, "epoch": epoch, "global_step": global_step,
                "next_batch": 0, "status": "completed" if completed else "running", "completed": completed,
                "regressor_input_normalization": "own_cloud", "joint_training": self.manifest()}
    def manifest(self):
        return {"algorithm": JOINT_LOSS_DEFINITION, "regressor_input_normalization": "own_cloud",
                "joint_regressor_trainable": True, "trainable_parameters": sum(p.numel() for p in self.model.parameters()),
                "decoder_assets_frozen": True, "body_supervision": "train-only fitted pose/shape; physical pelvis-centered vertices/joints",
                "mesh_joint_loss_units": "squared meters", "bridge_gradient_path": "attached random-time clean endpoint prediction; no detach",
                "physical_scale": "predicted endpoint radius and measured source radius; no GT radius",
                "test_used_for_training_or_selection": False, "ema_decay": self.ema_decay,
                "loss_weight": self.spec["loss_weight"], "loss_weights": copy.deepcopy(self.spec["loss_weights"]),
                "initialization": copy.deepcopy(self.initialization), "training_data_signature": copy.deepcopy(self.signature)}


def build_joint_training(spec, paired_dataset, device, precision, ema_decay, *, training):
    metadata = json.loads((Path(spec["cache_dir"]) / "metadata.json").read_text())
    if spec.get("point_count_policy", "exact") == "dynamic_xyz" and metadata.get("dataset") != "BEHAVE":
        raise ValueError("dynamic_xyz joint regressor transfer currently supports only BEHAVE")
    if metadata.get("dataset") == "BEHAVE":
        cls = JointRegressorTraining
    elif metadata.get("dataset") in ("SLOPER4D", "M4Human"):
        from repoint.training.native_joint_regressor import NativeJointRegressorTraining
        cls = NativeJointRegressorTraining
    else:
        raise ValueError("Unsupported joint training dataset")
    return cls(spec, paired_dataset, device, precision, ema_decay, training=training)


class JointBridgeModel(torch.nn.Module):
    """One DDP forward owns both trainable networks, with attached body loss."""
    def __init__(self, bridge, joint):
        super().__init__()
        self.bridge = bridge
        self.regressor = joint.model
        self.joint = joint

    def forward(self, clean, source, *, labels, time=None, noise=None):
        result = self.bridge.training_loss(clean, source, time=time, noise=noise)
        with torch.autocast(device_type=clean.device.type, enabled=False):
            body, components = self.joint.loss(result["x_pred"], labels)
        return {"loss": result["loss"] + body, "bridge": result["loss"], "body": body,
                **{"body_" + key: value for key, value in components.items()}}

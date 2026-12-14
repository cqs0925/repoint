"""Joint body supervision with each dataset's native model and sampling map."""
import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from unipoint.datasets.native import CleanNativeTrainingDataset, sha256_file, validate_native_assets
from unipoint.evaluation.behave import validate_completed_regressor
from unipoint.models.native_body import NativeBodyDecoder, build_native_regressor
from unipoint.models.smplh_regressor import RegressorConfig
from unipoint.modules.geometry import regressor_input_normalization
from unipoint.training.joint_regressor import (
    JointRegressorTraining, JointTrainingDataset, JOINT_LOSS_DEFINITION, _random_regressor,
)


class NativeJointRegressorTraining(JointRegressorTraining):
    def __init__(self, spec, paired_dataset, device, precision, ema_decay, *, training):
        self.spec, self.training = copy.deepcopy(spec), copy.deepcopy(training)
        self.device, self.precision, self.ema_decay = torch.device(device), precision, ema_decay
        body = CleanNativeTrainingDataset(spec["cache_dir"])
        self.dataset = JointTrainingDataset(paired_dataset, body)
        self.body_config = copy.deepcopy(body.metadata["body_model"])
        self.dataset_name = body.metadata["dataset"]
        validate_native_assets(self.body_config)
        if spec.get("initialization", "checkpoint") == "random":
            self.model_config = RegressorConfig(**spec.get("model_config", {})).serialized()
            self.model = _random_regressor(self.model_config, self.device, training["seed"], self.body_config)
            self.initialization = dict(kind="random", seed=training["seed"], model_config=self.model_config,
                optimizer_reset=True, rng_isolated=True, target_regressor_input_normalization="own_cloud",
                body_model_assets=copy.deepcopy(self.body_config["assets"]))
        else:
            path = Path(spec["checkpoint"]); source_sha = sha256_file(path)
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            source = artifact.get("native_regressor", artifact)
            validate_completed_regressor(source)
            for key in ("cache_metadata_sha256", "source_sha256", "count", "vertex_indices"):
                if source.get("train_data_signature", {}).get(key) != body.signature.get(key):
                    raise ValueError("Joint native regressor train identity differs: " + key)
            if (source["body_model"] != self.body_config or source["num_points"] != paired_dataset.num_points
                    or not np.array_equal(source["vertex_indices"], body.vertex_indices)
                    or sha256_file(path) != source_sha):
                raise ValueError("Joint native initialization body/subset/identity differs")
            self.model_config = copy.deepcopy(source["model_config"])
            self.model = build_native_regressor(source).to(self.device)
            self.initialization = dict(kind="weights_only", checkpoint=str(path), sha256=source_sha,
                source_epoch=source["epoch"], source_global_step=source.get("global_step"), source_completed=True,
                optimizer_reset=True, source_regressor_input_normalization=regressor_input_normalization(source),
                target_regressor_input_normalization="own_cloud")
        self.model.requires_grad_(True)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.decoder = NativeBodyDecoder(self.body_config).to(self.device).eval().requires_grad_(False)
        self.vertex_indices = torch.as_tensor(body.vertex_indices, device=self.device, dtype=torch.long)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=spec["lr"],
                                          betas=tuple(spec["betas"]), weight_decay=spec["weight_decay"])
        self.body_data_signature = copy.deepcopy(body.signature)
        self.signature = {**self.dataset.signature, "body_model": self.body_config,
            "model_config": self.model_config, "precision": precision, "ema_decay": ema_decay,
            "loss_definition": JOINT_LOSS_DEFINITION, "regressor_input_normalization": "own_cloud"}

    def inference_checkpoint(self, epoch, global_step, completed):
        config = dict(format_version=1, model_config=copy.deepcopy(self.model_config),
            data=dict(cache_dir=self.spec["cache_dir"]), regressor_input_normalization="own_cloud",
            training={**copy.deepcopy(self.training), "lr": self.spec["lr"], "min_lr": self.spec["min_lr"],
                      "weight_decay": self.spec["weight_decay"], "betas": list(self.spec["betas"])},
            loss=copy.deepcopy(self.spec["loss_weights"]))
        return dict(format_version=1, checkpoint_type="unipoint_native_regressor", config=config,
            model_config=copy.deepcopy(self.model_config), body_model=copy.deepcopy(self.body_config),
            dataset=self.dataset_name, model=self.ema.state_dict(), weights_type="ema",
            vertex_indices=self.vertex_indices.detach().cpu().tolist(),
            train_data_signature=copy.deepcopy(self.body_data_signature),
            num_points=self.dataset.paired_dataset.num_points, epoch=epoch, global_step=global_step,
            next_batch=0, status="completed" if completed else "running", completed=completed,
            regressor_input_normalization="own_cloud", joint_training=self.manifest())

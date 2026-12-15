"""Dataset-native SMPL/SMPL-X clean-cloud regressors and frozen body decoders.

Pose arrays store actual (effective) rotations for SMPL-X: the source hand
mean is included by preparation, once. Input and prediction geometry share the
recorded coordinate transform. Assets, joint definitions and genders belong to
the dataset cache, rather than being inferred from test geometry.
"""
from __future__ import annotations

from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from repoint.formats import format_name
from repoint.models.smplh_regressor import RegressorConfig, axis_angle_to_matrix, rotation_6d_to_matrix, canonical_normalize_vertices_and_joints

GENDERS = ("male", "female", "neutral")
BODY_COUNTS = {"smpl": (24, 6890), "smplh": (52, 6890), "smplx": (55, 10475)}


def native_gender_indices(genders, batch_size, device):
    if isinstance(genders, torch.Tensor):
        labels = genders.to(device=device, dtype=torch.long)
        if genders.dtype not in (torch.int32, torch.int64):
            raise ValueError("Native gender metadata must use integer labels")
    else:
        if isinstance(genders, str) or len(genders) != batch_size:
            raise ValueError("Provide one gender per sample")
        labels = torch.tensor([GENDERS.index(g) for g in genders], device=device)
    if labels.shape != (batch_size,) or bool(((labels < 0) | (labels > 2)).any()):
        raise ValueError("Gender labels are male=0, female=1, neutral=2")
    return labels


class NativePointRegressor(nn.Module):
    """Clean-body PointNet and prediction heads sized for native body rotations."""

    def __init__(self, config: RegressorConfig, body_config: Mapping):
        super().__init__()
        self.config = config
        self.body_config = dict(body_config)
        self.num_pose_joints = BODY_COUNTS[self.body_config["type"].lower()][0]
        if config.architecture == "local_attention_iterative":
            from repoint.models.local_body_regressor import LocalAttentionBodyRegressor
            self.local_regressor = LocalAttentionBodyRegressor(config, self.num_pose_joints, 3)
            return
        width, hidden = config.width, config.hidden_dim
        self.point_mlp = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, width), nn.ReLU(),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(2 * width + 3, hidden), nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(config.dropout),
        )
        self.pose_head = nn.Linear(hidden, self.num_pose_joints * 6)
        self.shape_head = nn.Linear(hidden, 10)
        nn.init.zeros_(self.pose_head.weight)
        nn.init.zeros_(self.shape_head.weight)
        nn.init.zeros_(self.shape_head.bias)
        with torch.no_grad():
            self.pose_head.bias.copy_(self.pose_head.bias.new_tensor(
                [1, 0, 0, 0, 1, 0]).repeat(self.num_pose_joints))

    def forward(self, points, genders):
        if points.ndim != 3 or points.shape[-1] != 3 or not len(points):
            raise ValueError("Expected floating point [B,N,3] points")
        if not points.is_floating_point() or not bool(torch.isfinite(points).all()):
            raise ValueError("Input points must be finite")
        labels = native_gender_indices(genders, len(points), points.device)
        if self.config.architecture == "local_attention_iterative":
            return self.local_regressor(points, labels)
        features = self.point_mlp(points)
        metadata = F.one_hot(labels, num_classes=3).to(features.dtype)
        hidden = self.global_mlp(torch.cat((features.amax(1), features.mean(1), metadata), -1))
        return {"pose6d": self.pose_head(hidden).reshape(-1, self.num_pose_joints, 6),
                "betas": self.shape_head(hidden)}


def build_native_regressor(checkpoint):
    checkpoint = checkpoint.get("native_regressor", checkpoint)
    if format_name(checkpoint.get("checkpoint_type")) != "repoint_native_regressor":
        raise ValueError("Expected a clean-trained native regressor checkpoint")
    model = NativePointRegressor(RegressorConfig(**checkpoint["model_config"]),
                                 checkpoint["body_model"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


class NativeBodyDecoder(nn.Module):
    """Frozen native assets with differentiable pose/shape and cache joint rules.

    Optional sampling_projection maps canonical ``vertices`` to the sampling
    topology. ``raw_vertices``, ``raw_joints`` and ``faces`` remain native for
    mesh/joint metrics; ``sampling_raw_vertices`` supplies mapped subset moments.
    """

    def __init__(self, body_config: Mapping):
        super().__init__()
        import smplx

        self.body_config = dict(body_config)
        self.model_type = self.body_config["type"].lower()
        self.num_pose_joints, self.num_vertices = BODY_COUNTS[self.model_type]
        layer = {"smpl": smplx.SMPLLayer, "smplh": smplx.SMPLHLayer,
                 "smplx": smplx.SMPLXLayer}[self.model_type]
        self.models = nn.ModuleDict()
        for gender, info in self.body_config["assets"].items():
            if gender not in GENDERS:
                raise ValueError(f"Unsupported gender {gender}")
            kwargs = {"gender": gender, "num_betas": 10}
            if self.model_type in ("smplh", "smplx"):
                kwargs.update(use_pca=False, flat_hand_mean=True)
            if self.model_type == "smplx":
                kwargs.update(num_expression_coeffs=10)
            self.models[gender] = layer(model_path=info["path"], **kwargs)
        if not self.models:
            raise ValueError("Dataset needs at least one native body asset")
        self.models.requires_grad_(False)
        template = next(iter(self.models.values()))
        if template.v_template.shape != (self.num_vertices, 3):
            raise ValueError("Unexpected native mesh topology")
        self.register_buffer("faces", torch.as_tensor(template.faces.copy(), dtype=torch.long), persistent=False)
        self.register_buffer("joint_indices", torch.tensor(self.body_config["joint_indices"], dtype=torch.long), persistent=False)
        transform = self.body_config.get("target_frame_transform", torch.eye(3).tolist())
        self.register_buffer("frame_transform", torch.tensor(transform, dtype=torch.float32), persistent=False)
        self.has_sampling_projection = "sampling_projection" in self.body_config
        if self.has_sampling_projection:
            from repoint.modules.sampling_projection import load_sampling_projection
            descriptor = self.body_config["sampling_projection"]
            if descriptor["input_vertex_count"] != self.num_vertices:
                raise ValueError("Sampling projection does not match the native topology")
            indices, weights = load_sampling_projection(descriptor)
            self.register_buffer("sampling_projection_indices", torch.as_tensor(indices, dtype=torch.long), persistent=False)
            self.register_buffer("sampling_projection_weights", torch.as_tensor(weights, dtype=torch.float32), persistent=False)
        if (self.frame_transform.shape != (3, 3)
                or not torch.allclose(self.frame_transform @ self.frame_transform.T, torch.eye(3), atol=1e-6)
                or float(torch.linalg.det(self.frame_transform)) < 0.999):
            raise ValueError("Body frame transform must be a proper rotation")
        parents = template.parents.cpu().tolist()
        self.joint_edges = [(p, i) for i, p in enumerate(parents[:22]) if p >= 0
                            and p < len(self.joint_indices) and i < len(self.joint_indices)]

    def forward(self, prediction, genders):
        rotations = (rotation_6d_to_matrix(prediction["pose6d"]) if "pose6d" in prediction
                     else prediction["rotations"])
        return self.from_rotations(rotations, prediction["betas"], genders)

    def from_parameters(self, pose, betas, genders):
        pose = pose.reshape(-1, self.num_pose_joints, 3)
        return self.from_rotations(axis_angle_to_matrix(pose), betas, genders)

    def from_rotations(self, rotations, betas, genders):
        if rotations.shape[1:] != (self.num_pose_joints, 3, 3) or betas.shape != (len(rotations), 10):
            raise ValueError("Native pose/shape dimensions disagree with cache")
        if not bool(torch.isfinite(rotations).all() and torch.isfinite(betas).all()):
            raise ValueError("Body parameters must be finite")
        labels = native_gender_indices(genders, len(rotations), rotations.device)
        dtype = next(iter(self.models.values())).v_template.dtype
        rotations, betas = rotations.to(dtype), betas.to(dtype)
        vertices_list, joints_list, ids_list = [], [], []
        with torch.autocast(device_type=rotations.device.type, enabled=False):
            for label, gender in enumerate(GENDERS):
                ids = torch.nonzero(labels == label, as_tuple=False).flatten()
                if not len(ids):
                    continue
                if gender not in self.models:
                    raise ValueError(f"Cache has no {gender} asset")
                pose = rotations[ids]
                args = dict(global_orient=pose[:, :1], betas=betas[ids], return_verts=True)
                if self.model_type == "smpl":
                    args["body_pose"] = pose[:, 1:24]
                elif self.model_type == "smplh":
                    args.update(body_pose=pose[:, 1:22], left_hand_pose=pose[:, 22:37],
                                right_hand_pose=pose[:, 37:52])
                else:
                    args.update(body_pose=pose[:, 1:22], jaw_pose=pose[:, 22:23],
                                leye_pose=pose[:, 23:24], reye_pose=pose[:, 24:25],
                                left_hand_pose=pose[:, 25:40], right_hand_pose=pose[:, 40:55],
                                expression=betas.new_zeros(len(ids), 10))
                model = self.models[gender]
                result = model(**args)
                verts = result.vertices
                if self.body_config.get("joint_definition") == "posed_vertex_regressor":
                    joints = torch.einsum("jv,bvc->bjc", model.J_regressor[self.joint_indices], verts)
                else:
                    joints = result.joints[:, self.joint_indices]
                vertices_list.append(verts @ self.frame_transform.T)
                joints_list.append(joints @ self.frame_transform.T)
                ids_list.append(ids)
            order = torch.argsort(torch.cat(ids_list))
            vertices, joints = torch.cat(vertices_list)[order], torch.cat(joints_list)[order]
            canonical = canonical_normalize_vertices_and_joints(vertices, joints)
            projected = {}
            if self.has_sampling_projection:
                ids, weights = self.sampling_projection_indices, self.sampling_projection_weights
                projected["sampling_raw_vertices"] = (vertices[:, ids] * weights[None, :, :, None]).sum(2)
                canonical["vertices"] = (canonical["vertices"][:, ids] * weights[None, :, :, None]).sum(2)
        return {**canonical, **projected, "raw_vertices": vertices, "raw_joints": joints,
                "rotations": rotations, "betas": betas}

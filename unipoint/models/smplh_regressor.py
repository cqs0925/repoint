"""A small clean-point-cloud to SMPL-H regressor and differentiable decoder.

The input uses UniPoint's body coordinates: all 6,890 fitted vertices determine
the center and maximum radius before the fixed point subset is selected.  The
regressor predicts the 52 SMPL-H rotations and ten shape coefficients.  Gender
is known BEHAVE metadata; world translation is removed by this normalization
and is therefore not a prediction target.

The six-dimensional rotation representation concatenates the *first two
columns* of each rotation matrix.  The identity is [1, 0, 0, 0, 1, 0].  This
module does not fit parameters to test targets or train the regressor itself.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from unipoint.paths import SSHMR_ROOT


NUM_SMPLH_JOINTS = 52
NUM_SMPLH_VERTICES = 6890
NUM_BETAS = 10
BEHAVE_JOINTS = tuple(range(23)) + (37,)
GENDERS = ("male", "female")
DEFAULT_SMPLH_ROOT = (
    SSHMR_ROOT / "external/behave-dataset-main/libsmpl/smplpytorch/native/models"
)
GenderBatch = Union[Sequence[str], Tensor]


@dataclass(frozen=True)
class RegressorConfig:
    width: int = 256
    hidden_dim: int = 512
    dropout: float = 0.0
    architecture: str = "pointnet"
    num_groups: int = 64
    group_size: int = 32
    depth: int = 4
    num_heads: int = 8
    iterations: int = 3
    tokenizer_backend: str = "auto"

    def __post_init__(self):
        for name in ("width", "hidden_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.architecture not in ("pointnet", "local_attention_iterative"):
            raise ValueError("Unknown body regressor architecture")
        for name in ("num_groups", "group_size", "depth", "num_heads", "iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.architecture == "local_attention_iterative" and self.width % self.num_heads:
            raise ValueError("Local attention width must be divisible by num_heads")
        if self.tokenizer_backend not in ("auto", "torch", "cuda"):
            raise ValueError("Invalid regressor tokenizer backend")

    def serialized(self):
        """Preserve exact legacy configuration dictionaries for old checkpoints."""
        if self.architecture == "pointnet":
            return {name: getattr(self, name) for name in ("width", "hidden_dim", "dropout")}
        return asdict(self)


def gender_indices(genders: GenderBatch, batch_size: int, device=None) -> Tensor:
    """Return integer metadata labels, male=0 and female=1, in batch order."""
    if isinstance(genders, Tensor):
        if genders.shape != (batch_size,) or genders.dtype not in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
        ):
            raise ValueError("gender tensors must be integer [B], male=0/female=1")
        if ((genders < 0) | (genders > 1)).any():
            raise ValueError("gender labels must be male=0 or female=1")
        return genders.to(device=device, dtype=torch.long)
    if isinstance(genders, str) or len(genders) != batch_size:
        raise ValueError("gender metadata must contain one label per sample")
    if any(gender not in GENDERS for gender in genders):
        raise ValueError("SMPL-H gender must be 'male' or 'female'")
    return torch.tensor([GENDERS.index(gender) for gender in genders],
                        dtype=torch.long, device=device)


def rotation_6d_to_matrix(rotation_6d: Tensor, eps: float = 1e-8) -> Tensor:
    """Project two matrix columns to a right-handed rotation using Gram-Schmidt.

    Zero or parallel input columns use a deterministic orthogonal fallback,
    making even a degenerate prediction a finite proper rotation.  Normal
    predictions use the usual differentiable six-dimensional projection.
    Half precision inputs are projected in float32 for stable geometry.
    """
    if rotation_6d.shape[-1:] != (6,) or not rotation_6d.is_floating_point():
        raise ValueError("rotation_6d must be floating point [..., 6]")
    if not torch.isfinite(rotation_6d).all():
        raise ValueError("rotation_6d must be finite")
    if eps <= 0:
        raise ValueError("eps must be positive")
    value = rotation_6d.float() if rotation_6d.dtype in (torch.float16, torch.bfloat16) else rotation_6d
    first, second = value[..., :3], value[..., 3:]
    first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    unit_x = torch.zeros_like(first)
    unit_x[..., 0] = 1
    b1 = torch.where(first_norm > eps, first / first_norm.clamp_min(eps), unit_x)
    orthogonal = second - (b1 * second).sum(dim=-1, keepdim=True) * b1
    second_norm = torch.linalg.vector_norm(orthogonal, dim=-1, keepdim=True)
    # Choose the Cartesian direction least parallel to b1, then orthogonalize.
    basis = F.one_hot(b1.abs().argmin(dim=-1), num_classes=3).to(dtype=value.dtype)
    fallback = basis - (basis * b1).sum(dim=-1, keepdim=True) * b1
    fallback = F.normalize(fallback, dim=-1, eps=eps)
    b2 = torch.where(second_norm > eps, orthogonal / second_norm.clamp_min(eps), fallback)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_rotation_6d(matrix: Tensor) -> Tensor:
    """Concatenate the first two *columns*, inverse to rotation_6d_to_matrix."""
    if matrix.shape[-2:] != (3, 3) or not matrix.is_floating_point():
        raise ValueError("rotation matrices must be floating point [..., 3, 3]")
    return torch.cat((matrix[..., :, 0], matrix[..., :, 1]), dim=-1)


def axis_angle_to_matrix(axis_angle: Tensor) -> Tensor:
    """Convert [...,3] axis-angle rotations with the same routine as SMPL-H."""
    if axis_angle.shape[-1:] != (3,) or not axis_angle.is_floating_point():
        raise ValueError("axis_angle must be floating point [..., 3]")
    if not torch.isfinite(axis_angle).all():
        raise ValueError("axis_angle must be finite")
    from smplx.lbs import batch_rodrigues

    value = axis_angle.float() if axis_angle.dtype in (torch.float16, torch.bfloat16) else axis_angle
    return batch_rodrigues(value.reshape(-1, 3)).reshape(*value.shape[:-1], 3, 3)


def canonicalnormalize_vertices_and_joints(vertices: Tensor, joints: Tensor,
                                          eps: float = 1e-8) -> dict[str, Tensor]:
    """Normalize vertices and joints using the full mesh mean and max radius.

    All vertices participate, irrespective of which 1,024 vertices were chosen
    as input.  The same translation and scale apply to joints.  Returned
    ``center`` is [B,3], ``radius`` is [B], and gradients are preserved.
    """
    if (vertices.ndim != 3 or vertices.shape[-1] != 3
            or vertices.shape[0] == 0 or vertices.shape[1] == 0
            or not vertices.is_floating_point()):
        raise ValueError("vertices must be floating point [B,V,3] with B,V > 0")
    if (joints.ndim != 3 or joints.shape[0] != vertices.shape[0]
            or joints.shape[-1] != 3 or joints.shape[1] == 0
            or not joints.is_floating_point()):
        raise ValueError("joints must be floating point [B,J,3] with matching B")
    if joints.device != vertices.device:
        raise ValueError("vertices and joints must be on the same device")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if not torch.isfinite(vertices).all() or not torch.isfinite(joints).all():
        raise ValueError("body vertices and joints must be finite")
    value = vertices.float() if vertices.dtype in (torch.float16, torch.bfloat16) else vertices
    joint_value = joints.to(dtype=value.dtype)
    center = value.mean(dim=1)
    centered = value - center[:, None, :]
    radius = torch.linalg.vector_norm(centered, dim=-1).amax(dim=1)
    if (radius <= eps).any():
        raise ValueError("body normalization requires a positive mesh radius")
    return {
        "vertices": centered / radius[:, None, None],
        "joints": (joint_value - center[:, None, :]) / radius[:, None, None],
        "center": center,
        "radius": radius,
    }


# Readable alias for callers that prefer underscores between every word.
canonical_normalize_vertices_and_joints = canonicalnormalize_vertices_and_joints


class PointNetSMPLHRegressor(nn.Module):
    """Shared point MLP, max/mean pooling, and two SMPL-H parameter heads."""

    def __init__(self, config: RegressorConfig | None = None):
        super().__init__()
        self.config = config if config is not None else RegressorConfig()
        if self.config.architecture == "local_attention_iterative":
            from unipoint.models.local_body_regressor import LocalAttentionBodyRegressor
            self.local_regressor = LocalAttentionBodyRegressor(self.config, NUM_SMPLH_JOINTS, 2)
            return
        width, hidden = self.config.width, self.config.hidden_dim
        self.point_mlp = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, width), nn.ReLU(),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(2 * width + 2, hidden), nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(self.config.dropout),
        )
        self.pose_head = nn.Linear(hidden, NUM_SMPLH_JOINTS * 6)
        self.shape_head = nn.Linear(hidden, NUM_BETAS)
        nn.init.zeros_(self.pose_head.weight)
        nn.init.zeros_(self.shape_head.weight)
        nn.init.zeros_(self.shape_head.bias)
        with torch.no_grad():
            self.pose_head.bias.copy_(self.pose_head.bias.new_tensor(
                [1, 0, 0, 0, 1, 0]).repeat(NUM_SMPLH_JOINTS))

    def forward(self, points: Tensor, genders: GenderBatch) -> dict[str, Tensor]:
        if (points.ndim != 3 or points.shape[-1] != 3
                or points.shape[0] == 0 or points.shape[1] == 0
                or not points.is_floating_point()):
            raise ValueError("points must be floating point [B,N,3] with B,N > 0")
        if not torch.isfinite(points).all():
            raise ValueError("points must be finite")
        labels = gender_indices(genders, points.shape[0], points.device)
        if self.config.architecture == "local_attention_iterative":
            return self.local_regressor(points, labels)
        features = self.point_mlp(points)
        metadata = F.one_hot(labels, num_classes=2).to(dtype=features.dtype)
        pooled = torch.cat((features.amax(dim=1), features.mean(dim=1), metadata), dim=-1)
        hidden = self.global_mlp(pooled)
        return {"pose6d": self.pose_head(hidden).reshape(-1, NUM_SMPLH_JOINTS, 6),
                "betas": self.shape_head(hidden)}


class SMPLHDecoder(nn.Module):
    """Frozen male/female SMPL-H assets with differentiable parameter inputs.

    ``SMPLHLayer`` accepts rotation matrices without adding an axis-angle hand
    mean; use_pca=False and flat_hand_mean=True match the BEHAVE cache generator.
    Gradients reach predicted pose/shape, while asset parameters stay frozen.
    ``vertices`` and ``joints`` are canonical; ``raw_*`` remain SMPL-H meters at
    zero world translation.  A caller evaluating millimeters must explicitly
    choose its documented coordinate/scale restoration protocol.
    """

    def __init__(self, model_root: str | Path = DEFAULT_SMPLH_ROOT):
        super().__init__()
        from smplx import SMPLHLayer

        self.model_root = Path(model_root).expanduser().resolve()
        for gender in GENDERS:
            path = self.model_root / f"SMPLH_{gender}.pkl"
            if not path.is_file():
                raise FileNotFoundError(f"Missing SMPL-H asset: {path}")
        self.models = nn.ModuleDict({
            gender: SMPLHLayer(model_path=str(self.model_root / f"SMPLH_{gender}.pkl"),
                              gender=gender, num_betas=NUM_BETAS,
                              use_pca=False, flat_hand_mean=True)
            for gender in GENDERS
        })
        self.models.requires_grad_(False)
        faces = torch.as_tensor(self.models["male"].faces.copy(), dtype=torch.long)
        if not torch.equal(faces, torch.as_tensor(self.models["female"].faces, dtype=torch.long)):
            raise ValueError("male and female SMPL-H mesh topology differs")
        if any(tuple(model.v_template.shape) != (NUM_SMPLH_VERTICES, 3)
               for model in self.models.values()):
            raise ValueError(f"Expected SMPL-H with {NUM_SMPLH_VERTICES} vertices")
        self.register_buffer("faces", faces, persistent=False)
        self.register_buffer("joint_indices", torch.tensor(BEHAVE_JOINTS), persistent=False)

    def forward(self, prediction: Mapping[str, Tensor], genders: GenderBatch) -> dict[str, Tensor]:
        if "pose6d" in prediction:
            rotations = rotation_6d_to_matrix(prediction["pose6d"])
        elif "rotations" in prediction:
            rotations = prediction["rotations"]
        else:
            raise ValueError("prediction must contain 'pose6d' or 'rotations'")
        return self.from_rotations(rotations, prediction["betas"], genders)

    def from_parameters(self, pose_axis_angle: Tensor, betas: Tensor,
                        genders: GenderBatch) -> dict[str, Tensor]:
        if pose_axis_angle.ndim == 2 and pose_axis_angle.shape[1] == 156:
            pose_axis_angle = pose_axis_angle.reshape(-1, NUM_SMPLH_JOINTS, 3)
        if pose_axis_angle.ndim != 3 or pose_axis_angle.shape[1:] != (NUM_SMPLH_JOINTS, 3):
            raise ValueError("SMPL-H axis-angle pose must be [B,156] or [B,52,3]")
        return self.from_rotations(axis_angle_to_matrix(pose_axis_angle), betas, genders)

    def from_rotations(self, rotations: Tensor, betas: Tensor,
                       genders: GenderBatch) -> dict[str, Tensor]:
        if (rotations.ndim != 4 or rotations.shape[1:] != (NUM_SMPLH_JOINTS, 3, 3)
                or not rotations.shape[0] or not rotations.is_floating_point()):
            raise ValueError("SMPL-H rotations must be floating point [B,52,3,3]")
        if betas.shape != (rotations.shape[0], NUM_BETAS) or not betas.is_floating_point():
            raise ValueError("SMPL-H betas must be floating point [B,10]")
        template = self.models["male"].v_template
        if rotations.device != template.device or betas.device != template.device:
            raise ValueError("SMPL-H decoder and predicted parameters must be on the same device")
        if not torch.isfinite(rotations).all() or not torch.isfinite(betas).all():
            raise ValueError("SMPL-H parameters must be finite")
        labels = gender_indices(genders, rotations.shape[0], rotations.device)
        rotations = rotations.to(dtype=template.dtype)
        betas = betas.to(dtype=template.dtype)
        ids_list, vertex_list, joint_list = [], [], []
        # Geometry runs in the asset dtype, normally float32, even under AMP.
        with torch.autocast(device_type=template.device.type, enabled=False):
            for label, gender in enumerate(GENDERS):
                ids = torch.nonzero(labels == label, as_tuple=False).flatten()
                if not len(ids):
                    continue
                pose = rotations[ids]
                result = self.models[gender](
                    global_orient=pose[:, :1], body_pose=pose[:, 1:22],
                    left_hand_pose=pose[:, 22:37], right_hand_pose=pose[:, 37:52],
                    betas=betas[ids], pose2rot=False, return_verts=True,
                )
                ids_list.append(ids)
                vertex_list.append(result.vertices)
                joint_list.append(result.joints[:, self.joint_indices])
            order = torch.argsort(torch.cat(ids_list))
            vertices = torch.cat(vertex_list)[order]
            joints = torch.cat(joint_list)[order]
            canonical = canonicalnormalize_vertices_and_joints(vertices, joints)
        return {**canonical, "raw_vertices": vertices, "raw_joints": joints,
                "rotations": rotations, "betas": betas}

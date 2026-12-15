"""Full-mesh visibility followed by synthetic depth/LiDAR/radar augmentation.

All distances are metres. Coordinates are sensor x-right/y-down/z-forward, with
``p_sensor = R @ p_world + t``. No normalization or GT rescaling occurs here.
LiDAR uses angular beam first hits with Open3D; the dependency-light fallback
uses angular bins of rasterized visible surface returns. Radar is a sparse
point-cloud approximation, not RF/RCS/Doppler or through-body simulation.
Missingness uses contiguous projected/angular rectangle or ellipse masks, not
external object meshes. Independent views remain independent partial samples;
this module never fuses views. Optional iid dropout defaults to zero.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from typing import Any, Mapping

import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


@dataclass(frozen=True)
class SensorSimulationConfig:
    modality: str = "depth"
    observation_mode: str = "sampled_points_mesh_visibility"
    visibility_tolerance_m: float = 0.001
    silhouette_tolerance_m: float = 0.0002
    width: int = 192
    height: int = 144
    vertical_fov_deg: float = 55.0
    near_m: float = 0.10
    far_m: float = 20.0
    distance_range_m: tuple[float, float] = (2.5, 5.0)
    azimuth_range_deg: tuple[float, float] = (-180.0, 180.0)
    camera_height_range_m: tuple[float, float] = (1.0, 1.7)
    camera_pitch_range_deg: tuple[float, float] = (-10.0, 10.0)
    up_axis: str = "z"
    occlusion_probability: float = 0.7
    occlusion_count_range: tuple[int, int] = (1, 2)
    occlusion_fraction_range: tuple[float, float] = (0.12, 0.4)
    occlusion_shape: str = "mixed"
    regional_mask: str = "none"
    regional_mask_probability: float = 0.0
    regional_mask_fraction_range: tuple[float, float] = (0.2, 0.45)
    detection_mask_probability: float = 0.0
    detection_count_range: tuple[int, int] = (1, 2)
    detection_fraction_range: tuple[float, float] = (0.15, 0.35)
    detection_shape: str = "ellipse"
    dropout_probability: float = 0.0
    range_noise_std_m: float = 0.003
    range_noise_quadratic: float = 0.0005
    depth_quantization_m: float = 0.002
    angular_noise_std_deg: float = 0.0
    azimuth_noise_std_deg: float | None = None
    elevation_noise_std_deg: float | None = None
    azimuth_bin_deg: float = 0.4
    elevation_bin_deg: float = 1.5
    max_returns: int = 0
    clutter_fraction: float = 0.0
    clutter_margin_m: float = 0.25
    local_outlier_fraction: float = 0.0
    remote_outlier_fraction: float = 0.0
    local_outlier_distance_range_m: tuple[float, float] = (0.02, 0.12)
    remote_outlier_distance_range_m: tuple[float, float] = (0.5, 2.0)
    renderer: str = "auto"
    raycast_threads: int = 1

    def __post_init__(self):
        if self.modality not in {"depth", "lidar", "radar"}:
            raise ValueError("modality must be depth, lidar, or radar")
        if self.observation_mode not in {"mesh_ray_returns", "sampled_points_mesh_visibility"}:
            raise ValueError("invalid observation_mode")
        if not np.isfinite(self.visibility_tolerance_m) or self.visibility_tolerance_m <= 0:
            raise ValueError("visibility_tolerance_m must be finite and positive")
        if self.renderer not in {"auto", "open3d", "numpy", "numba"}:
            raise ValueError("renderer must be auto, open3d, numpy, or numba")
        if self.up_axis not in {"y", "z"}:
            raise ValueError("up_axis must be y or z")
        if self.occlusion_shape not in {"rectangle", "ellipse", "mixed"}:
            raise ValueError("occlusion_shape must be rectangle, ellipse, or mixed")
        if self.detection_shape not in {"rectangle", "ellipse", "mixed"}:
            raise ValueError("invalid detection_shape")
        if self.regional_mask not in {"none", "lower_image", "upper_image", "random_band"}:
            raise ValueError("invalid regional_mask")
        for name in ("width", "height", "max_returns", "raycast_threads"):
            value = getattr(self, name)
            minimum = 0 if name == "max_returns" else (1 if name == "raycast_threads" else 2)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not 1 < self.vertical_fov_deg < 170:
            raise ValueError("vertical_fov_deg must be in (1, 170)")
        if not 0 < self.near_m < self.far_m < np.inf:
            raise ValueError("require finite 0 < near_m < far_m")
        for name in ("distance_range_m", "azimuth_range_deg",
                     "camera_height_range_m", "camera_pitch_range_deg",
                     "occlusion_count_range", "occlusion_fraction_range", "regional_mask_fraction_range",
                     "detection_count_range", "detection_fraction_range", "local_outlier_distance_range_m",
                     "remote_outlier_distance_range_m"):
            value = tuple(getattr(self, name))
            if len(value) != 2 or not np.all(np.isfinite(value)) or value[0] > value[1]:
                raise ValueError(f"invalid ordered pair: {name}")
            object.__setattr__(self, name, value)
        if self.camera_height_range_m[0] <= 0:
            raise ValueError("camera height must be above the mesh-defined virtual ground")
        if not -10 <= self.camera_pitch_range_deg[0] <= self.camera_pitch_range_deg[1] <= 10:
            raise ValueError("camera pitch must remain within [-10, 10] degrees")
        if self.distance_range_m[0] <= self.near_m:
            raise ValueError("camera distance must exceed near_m")
        if any(not isinstance(v, (int, np.integer)) or v < 0 for v in self.occlusion_count_range):
            raise ValueError("occlusion counts must be nonnegative integers")
        if any(not isinstance(v, (int, np.integer)) or v < 0 for v in self.detection_count_range):
            raise ValueError("detection counts must be nonnegative integers")
        if not 0 < self.occlusion_fraction_range[0] <= self.occlusion_fraction_range[1] <= 1:
            raise ValueError("occlusion fractions must be in (0, 1]")
        if not 0 < self.regional_mask_fraction_range[0] <= self.regional_mask_fraction_range[1] <= 1:
            raise ValueError("regional mask fractions must be in (0, 1]")
        if not 0 < self.detection_fraction_range[0] <= self.detection_fraction_range[1] <= 1:
            raise ValueError("detection fractions must be in (0, 1]")
        for name in ("local_outlier_distance_range_m", "remote_outlier_distance_range_m"):
            if getattr(self, name)[0] < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("occlusion_probability", "regional_mask_probability", "dropout_probability", "clutter_fraction",
                     "detection_mask_probability", "local_outlier_fraction", "remote_outlier_fraction"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("range_noise_std_m", "range_noise_quadratic", "depth_quantization_m",
                     "angular_noise_std_deg", "clutter_margin_m", "silhouette_tolerance_m"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("azimuth_noise_std_deg", "elevation_noise_std_deg"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be None or finite and nonnegative")
        for name in ("azimuth_bin_deg", "elevation_bin_deg"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sensor_config(modality: str, **overrides) -> SensorSimulationConfig:
    """Initial augmentation profiles; not calibrated hardware sensor models."""
    if modality == "depth":
        config = SensorSimulationConfig(azimuth_noise_std_deg=0.02, elevation_noise_std_deg=0.02,
            detection_mask_probability=0.25, local_outlier_fraction=0.02, remote_outlier_fraction=0.005)
    elif modality == "lidar":
        config = SensorSimulationConfig(modality="lidar", range_noise_std_m=0.015,
            range_noise_quadratic=0.0002, depth_quantization_m=0,
            azimuth_noise_std_deg=0.03, elevation_noise_std_deg=0.05,
            detection_mask_probability=0.4, local_outlier_fraction=0.03, remote_outlier_fraction=0.01)
    elif modality == "radar":
        config = SensorSimulationConfig(modality="radar", range_noise_std_m=0.06,
            range_noise_quadratic=0.001, depth_quantization_m=0,
            azimuth_noise_std_deg=1.0, elevation_noise_std_deg=2.5, azimuth_bin_deg=3, elevation_bin_deg=5,
            max_returns=128, local_outlier_fraction=0.10, remote_outlier_fraction=0.08,
            detection_mask_probability=0.6,
            regional_mask="lower_image", regional_mask_probability=0.5)
    else:
        raise ValueError("modality must be depth, lidar, or radar")
    return replace(config, **{"observation_mode": "sampled_points_mesh_visibility", **overrides})


@dataclass
class MeshObservation:
    points_m: np.ndarray
    T_sensor_from_world: np.ndarray
    face_indices: np.ndarray
    pixel_indices: np.ndarray  # (row, column), (-1, -1) for clutter.
    is_clutter: np.ndarray
    is_perturbed: np.ndarray
    visible_mask: np.ndarray
    occlusion_mask: np.ndarray
    retained_mask: np.ndarray
    metadata: dict[str, Any]
    candidate_indices: np.ndarray
    candidate_vertex_indices: np.ndarray
    detection_mask: np.ndarray
    outlier_kind: np.ndarray  # 0=surface, 1=local, 2=remote, 3=bounding-box clutter.


def _camera_transform(vertices, config, rng):
    """Human-height camera above min(up), horizontal orbit, zero roll.

    Distance is horizontal standoff. Pitch is independently sampled within ten
    degrees of horizontal.
    """
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    up_index = 2 if config.up_axis == "z" else 1
    up = np.eye(3)[up_index]
    az = np.deg2rad(rng.uniform(*config.azimuth_range_deg))
    horizontal = np.array([np.sin(az), np.cos(az), 0.])
    if config.up_axis == "y":
        horizontal = horizontal[[0, 2, 1]]
    origin = center + rng.uniform(*config.distance_range_m) * horizontal
    origin[up_index] = vertices[:, up_index].min() + rng.uniform(*config.camera_height_range_m)
    pitch = np.deg2rad(rng.uniform(*config.camera_pitch_range_deg))
    forward = -horizontal * np.cos(pitch) + up * np.sin(pitch)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, -rotation @ origin
    return transform


def sample_sensor_transform(vertices_m: np.ndarray,
        config: SensorSimulationConfig | Mapping[str, Any], *,
        seed: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample one rigid view using a view RNG independent of modality corruption.

    Builders should derive the seed from (modality, frame_id, view_id), retain
    the frame's split/group, and reuse this T across target point counts.
    Each view is a separate partial observation; never union different views.
    Only view-related config fields affect this transform.
    """
    if not isinstance(config, SensorSimulationConfig):
        config = SensorSimulationConfig(**dict(config))
    if seed is not None and rng is not None:
        raise ValueError("pass seed or rng, not both")
    vertices = np.asarray(vertices_m, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices) or not np.all(np.isfinite(vertices)):
        raise ValueError("vertices_m must be finite nonempty (V, 3)")
    generator = np.random.default_rng(seed) if rng is None else rng
    return _camera_transform(vertices, config, generator)


def _validate_transform(transform):
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("T_sensor_from_world must be a finite 4x4 rigid transform")
    rotation = transform[:3, :3]
    if not (np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7)
            and np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError("T_sensor_from_world must contain a proper rigid rotation")
    return transform.copy()


def _clip_near(triangles, near):
    """Clip crossing triangles and preserve the original mesh face indices."""
    inside = triangles[:, :, 2] >= near
    whole = np.all(inside, axis=1)
    clipped, ids = [triangles[whole]], [np.flatnonzero(whole)]
    for face_id in np.flatnonzero(np.any(inside, axis=1) & ~whole):
        polygon, previous = [], triangles[face_id, -1]
        for current in triangles[face_id]:
            if (previous[2] >= near) != (current[2] >= near):
                ratio = (near - previous[2]) / (current[2] - previous[2])
                point = previous + ratio * (current - previous)
                point[2] = near
                polygon.append(point)
            if current[2] >= near:
                polygon.append(current)
            previous = current
        for j in range(1, len(polygon) - 1):
            clipped.append(np.array([[polygon[0], polygon[j], polygon[j + 1]]]))
            ids.append(np.array([face_id]))
    return np.concatenate(clipped), np.concatenate(ids).astype(np.int64)


def _rasterize_numpy(triangles, face_ids, height, width, focal, cx, cy, far):
    depth = np.full((height, width), np.inf)
    face_map = np.full((height, width), -1, dtype=np.int64)
    for triangle, face_id in zip(triangles, face_ids):
        xy = triangle[:, :2] / triangle[:, 2:3] * focal + [cx, cy]
        left, right = max(0, int(np.ceil(xy[:, 0].min()))), min(width - 1, int(np.floor(xy[:, 0].max())))
        top, bottom = max(0, int(np.ceil(xy[:, 1].min()))), min(height - 1, int(np.floor(xy[:, 1].max())))
        if left > right or top > bottom:
            continue
        (x0, y0), (x1, y1), (x2, y2) = xy
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-14:
            continue
        yy, xx = np.mgrid[top:bottom + 1, left:right + 1]
        a = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / denominator
        b = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / denominator
        c = 1 - a - b
        inside = (a >= -1e-10) & (b >= -1e-10) & (c >= -1e-10)
        inverse_z = a / triangle[0, 2] + b / triangle[1, 2] + c / triangle[2, 2]
        z = np.divide(1., inverse_z, out=np.full_like(inverse_z, np.inf), where=inverse_z > 0)
        old = depth[top:bottom + 1, left:right + 1]
        update = inside & (z < old) & (z <= far)
        old[update] = z[update]
        face_map[top:bottom + 1, left:right + 1][update] = face_id
    return depth, face_map


def _rasterize_loop(triangles, face_ids, height, width, focal, cx, cy, far):
    # Compiled below; only pixels in each triangle's bounding rectangle are tested.
    depth = np.full((height, width), np.inf)
    face_map = np.full((height, width), -1, dtype=np.int64)
    for i in range(len(triangles)):
        tri = triangles[i]
        x0, y0 = tri[0, 0] / tri[0, 2] * focal + cx, tri[0, 1] / tri[0, 2] * focal + cy
        x1, y1 = tri[1, 0] / tri[1, 2] * focal + cx, tri[1, 1] / tri[1, 2] * focal + cy
        x2, y2 = tri[2, 0] / tri[2, 2] * focal + cx, tri[2, 1] / tri[2, 2] * focal + cy
        left, right = max(0, int(np.ceil(min(x0, x1, x2)))), min(width - 1, int(np.floor(max(x0, x1, x2))))
        top, bottom = max(0, int(np.ceil(min(y0, y1, y2)))), min(height - 1, int(np.floor(max(y0, y1, y2))))
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-14:
            continue
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denominator
                b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denominator
                c = 1 - a - b
                if a < -1e-10 or b < -1e-10 or c < -1e-10:
                    continue
                inverse_z = a / tri[0, 2] + b / tri[1, 2] + c / tri[2, 2]
                if inverse_z <= 0:
                    continue
                z = 1. / inverse_z
                if z < depth[y, x] and z <= far:
                    depth[y, x], face_map[y, x] = z, face_ids[i]
    return depth, face_map


_rasterize_numba = njit(cache=True)(_rasterize_loop) if njit is not None else None


def _render_open3d(vertices, faces, config):
    """Accelerated full-triangle first-hit rays, avoiding raster visibility aliasing."""
    import open3d as o3d

    if config.modality == "depth":
        focal = 0.5 * config.height / np.tan(np.deg2rad(config.vertical_fov_deg) * 0.5)
        cx, cy = (config.width - 1) * 0.5, (config.height - 1) * 0.5
        yy, xx = np.mgrid[:config.height, :config.width]
        directions = np.stack([(xx - cx) / focal, (yy - cy) / focal, np.ones_like(xx)], axis=-1)
        intrinsics = {"projection": "pinhole", "fx": focal, "fy": focal, "cx": cx, "cy": cy}
    else:
        vertical_fov = np.deg2rad(config.vertical_fov_deg)
        horizontal_fov = 2 * np.arctan(config.width / config.height * np.tan(vertical_fov / 2))
        azimuth_step, elevation_step = np.deg2rad([config.azimuth_bin_deg, config.elevation_bin_deg])
        azimuth_bins = np.arange(int(np.ceil(-horizontal_fov / 2 / azimuth_step - 0.5)),
                                 int(np.floor(horizontal_fov / 2 / azimuth_step - 0.5)) + 1)
        elevation_bins = np.arange(int(np.ceil(-vertical_fov / 2 / elevation_step - 0.5)),
                                   int(np.floor(vertical_fov / 2 / elevation_step - 0.5)) + 1)
        if not len(azimuth_bins) or not len(elevation_bins):
            raise ValueError("angular bin width exceeds the configured sensor field of view")
        azimuth, elevation = np.meshgrid((azimuth_bins + 0.5) * azimuth_step,
                                        (elevation_bins + 0.5) * elevation_step)
        directions = np.stack([np.cos(elevation) * np.sin(azimuth), np.sin(elevation),
                               np.cos(elevation) * np.cos(azimuth)], axis=-1)
        intrinsics = {"projection": "angular_beams", "azimuth_bin_deg": config.azimuth_bin_deg,
                      "elevation_bin_deg": config.elevation_bin_deg,
                      "azimuth_centers_deg": np.rad2deg((azimuth_bins + 0.5) * azimuth_step).tolist(),
                      "elevation_centers_deg": np.rad2deg((elevation_bins + 0.5) * elevation_step).tolist()}
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    # Start each ray on the near plane so triangles behind that plane cannot win.
    origins = directions * (config.near_m / directions[..., 2])[..., None]
    rays = np.concatenate([origins, directions], axis=-1).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene(nthreads=config.raycast_threads)
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)))
    hits = scene.cast_rays(o3d.core.Tensor(rays), nthreads=config.raycast_threads)
    distance = hits["t_hit"].numpy()
    face_map = hits["primitive_ids"].numpy().astype(np.int64)
    finite = np.isfinite(distance)
    points = rays[..., :3].astype(np.float64) + rays[..., 3:] * np.where(finite, distance, 0)[..., None]
    valid = finite & (points[..., 2] >= config.near_m - 1e-6) & (points[..., 2] <= config.far_m)
    face_map[~valid] = -1
    intrinsics["width"], intrinsics["height"] = rays.shape[1], rays.shape[0]
    return points, face_map, intrinsics


def _render_surface(vertices, faces, config):
    if config.renderer == "open3d" or (config.renderer == "auto" and find_spec("open3d") is not None):
        points, face_map, intrinsics = _render_open3d(vertices, faces, config)
        return points, face_map, intrinsics, "open3d"
    triangles, face_ids = _clip_near(vertices[faces], config.near_m)
    focal = 0.5 * config.height / np.tan(np.deg2rad(config.vertical_fov_deg) * 0.5)
    cx, cy = (config.width - 1) * 0.5, (config.height - 1) * 0.5
    use_numba = config.renderer != "numpy" and _rasterize_numba is not None
    if config.renderer == "numba" and not use_numba:
        raise RuntimeError("renderer='numba' requires the optional numba package")
    renderer = _rasterize_numba if use_numba else _rasterize_numpy
    depth, face_map = renderer(triangles, face_ids, config.height, config.width, focal, cx, cy, config.far_m)
    yy, xx = np.mgrid[:config.height, :config.width]
    depth = np.where(face_map >= 0, depth, 0)
    points = np.stack([(xx - cx) / focal * depth, (yy - cy) / focal * depth, depth], axis=-1)
    intrinsics = {"projection": "pinhole", "fx": focal, "fy": focal, "cx": cx, "cy": cy,
                  "width": config.width, "height": config.height}
    return points, face_map, intrinsics, "numba" if use_numba else "numpy"


def _angular_selection(points, config):
    if config.modality == "depth" or not len(points):
        return np.arange(len(points))
    az = np.arctan2(points[:, 0], points[:, 2]) / np.deg2rad(config.azimuth_bin_deg)
    el = np.arctan2(points[:, 1], np.linalg.norm(points[:, [0, 2]], axis=1)) / np.deg2rad(config.elevation_bin_deg)
    bins = np.floor(np.column_stack([az, el])).astype(np.int64)
    order = np.argsort(np.linalg.norm(points, axis=1), kind="stable")
    _, first = np.unique(bins[order], axis=0, return_index=True)
    return np.sort(order[first])


def _spatial_occlusion_mask(visible, config, generator):
    """Contiguous regions of the sensor grid; independent of point/face ordering."""
    occluded = np.zeros_like(visible, dtype=bool)
    patches = []
    rows, columns = np.nonzero(visible)
    if not len(rows):
        return occluded, patches
    x0, x1, y0, y1 = columns.min(), columns.max() + 1, rows.min(), rows.max() + 1
    if generator.random() < config.occlusion_probability:
        count = int(generator.integers(config.occlusion_count_range[0], config.occlusion_count_range[1] + 1))
        for _ in range(count):
            fraction_x, fraction_y = generator.uniform(*config.occlusion_fraction_range, size=2)
            w = max(1, int(np.ceil((x1 - x0) * fraction_x)))
            h = max(1, int(np.ceil((y1 - y0) * fraction_y)))
            left = int(generator.integers(x0, max(x0 + 1, x1 - w + 1)))
            top = int(generator.integers(y0, max(y0 + 1, y1 - h + 1)))
            shape = config.occlusion_shape
            if shape == "mixed":
                shape = "rectangle" if generator.integers(2) == 0 else "ellipse"
            if shape == "rectangle":
                occluded[top:top + h, left:left + w] = True
            else:
                yy, xx = np.mgrid[:h, :w]
                inside = ((xx + 0.5 - w / 2) / (w / 2)) ** 2 + ((yy + 0.5 - h / 2) / (h / 2)) ** 2 <= 1
                occluded[top:top + h, left:left + w] |= inside
            patches.append({"kind": "occluder", "shape": shape, "xywh": [left, top, w, h]})
    if config.regional_mask != "none" and generator.random() < config.regional_mask_probability:
        h = max(1, int(np.ceil((y1 - y0) * generator.uniform(*config.regional_mask_fraction_range))))
        if config.regional_mask == "lower_image":
            top = int(y1 - h)
        elif config.regional_mask == "upper_image":
            top = int(y0)
        else:
            top = int(generator.integers(y0, max(y0 + 1, y1 - h + 1)))
        occluded[top:top + h, x0:x1] = True
        patches.append({"kind": "regional_detection_mask", "shape": "rectangle",
                        "region": config.regional_mask, "xywh": [int(x0), top, int(x1 - x0), h]})
    return occluded, patches


def _candidate_mesh_depth_visibility(vertices, faces, candidates, config):
    """Query COMPLETE mesh depth at each candidate's exact subpixel direction.

    Sparse candidates are never a visibility reference. Tiny neighbouring rays
    resolve numerical silhouette misses without moving the returned candidate.
    A closer first hit always rejects a candidate beyond the metric tolerance.
    """
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=config.raycast_threads)
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)))
    count = len(candidates)
    accepted = np.zeros(count, dtype=bool)
    hit_faces = np.full(count, -1, dtype=np.int64)
    hit_depths = np.full(count, np.inf)
    rescued = np.zeros(count, dtype=bool)
    eligible = np.flatnonzero((candidates[:, 2] >= config.near_m) & (candidates[:, 2] <= config.far_m))
    if not len(eligible):
        return accepted, hit_faces, hit_depths, rescued

    def query(targets):
        directions = targets / np.linalg.norm(targets, axis=1, keepdims=True)
        origins = directions * (config.near_m / directions[:, 2])[:, None]
        rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=config.raycast_threads)
        distance = hit["t_hit"].numpy()
        depth = rays[:, 2] + rays[:, 5] * distance
        ids = hit["primitive_ids"].numpy().astype(np.int64)
        return depth, ids

    depth, ids = query(candidates[eligible])
    hit_depths[eligible], hit_faces[eligible] = depth, ids
    accepted[eligible] = np.isfinite(depth) & (np.abs(depth - candidates[eligible, 2]) <= config.visibility_tolerance_m)
    # Probe only a missed/too-deep first hit. Do not rescue candidates hidden by a nearer surface.
    unresolved = eligible[(~np.isfinite(depth)) | (depth > candidates[eligible, 2] + config.visibility_tolerance_m)]
    if config.silhouette_tolerance_m and len(unresolved):
        delta = config.silhouette_tolerance_m
        offsets = np.array([[delta, 0, 0], [-delta, 0, 0], [0, delta, 0], [0, -delta, 0]])
        probes = candidates[unresolved, None] + offsets[None]
        depths, ids = query(probes.reshape(-1, 3))
        depths, ids = depths.reshape(-1, 4), ids.reshape(-1, 4)
        errors = np.abs(depths - candidates[unresolved, 2, None])
        best = np.argmin(errors, axis=1)
        errors_best = errors[np.arange(len(best)), best]
        valid = np.isfinite(errors_best) & (errors_best <= config.visibility_tolerance_m)
        saved = unresolved[valid]
        hit_depths[saved] = depths[np.arange(len(best)), best][valid]
        hit_faces[saved] = ids[np.arange(len(best)), best][valid]
        accepted[saved], rescued[saved] = True, True
    hit_faces[~accepted] = -1
    return accepted, hit_faces, hit_depths, rescued


def _candidate_pixels(points, intrinsics):
    if intrinsics["projection"] == "angular_beams":
        az = np.rad2deg(np.arctan2(points[:, 0], points[:, 2]))
        el = np.rad2deg(np.arctan2(points[:, 1], np.linalg.norm(points[:, [0, 2]], axis=1)))
        xx = (az - intrinsics["azimuth_centers_deg"][0]) / intrinsics["azimuth_bin_deg"]
        yy = (el - intrinsics["elevation_centers_deg"][0]) / intrinsics["elevation_bin_deg"]
    else:
        z = np.where(points[:, 2] != 0, points[:, 2], 1e-20)
        xx = points[:, 0] / z * intrinsics["fx"] + intrinsics["cx"]
        yy = points[:, 1] / z * intrinsics["fy"] + intrinsics["cy"]
    valid = ((xx >= -0.5) & (xx < intrinsics["width"] - 0.5)
             & (yy >= -0.5) & (yy < intrinsics["height"] - 0.5))
    pixels = np.column_stack([np.clip(np.rint(yy), 0, intrinsics["height"] - 1),
                              np.clip(np.rint(xx), 0, intrinsics["width"] - 1)]).astype(np.int64)
    return pixels, valid


def _append_outliers(points, config, generator, intrinsics, reference_points=None):
    """Generate extra observations, separate from perturbing existing returns."""
    pieces, kinds = [], []
    if not len(points):
        return np.empty((0, 3)), np.empty(0, dtype=np.uint8)
    local_count = int(generator.binomial(len(points), config.local_outlier_fraction))
    remote_count = int(generator.binomial(len(points), config.remote_outlier_fraction))
    old_count = int(generator.binomial(len(points), config.clutter_fraction))
    if local_count:
        parents = points[generator.integers(len(points), size=local_count)]
        directions = generator.normal(size=(local_count, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        distances = generator.uniform(*config.local_outlier_distance_range_m, size=local_count)
        local = parents + directions * distances[:, None]
        _, in_view = _candidate_pixels(local, intrinsics)
        valid = (local[:, 2] >= config.near_m) & (np.linalg.norm(local, axis=1) <= config.far_m) & in_view
        pieces.append(local[valid])
        kinds.append(np.full(valid.sum(), 1, dtype=np.uint8))
    if remote_count:
        reference = points if reference_points is None else reference_points
        center = (reference.min(axis=0) + reference.max(axis=0)) / 2
        body_radius = np.linalg.norm(reference - center, axis=1).max()
        directions = generator.normal(size=(remote_count, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        distances = body_radius + generator.uniform(*config.remote_outlier_distance_range_m, size=remote_count)
        remote = center + directions * distances[:, None]
        _, in_view = _candidate_pixels(remote, intrinsics)
        valid = (remote[:, 2] >= config.near_m) & (np.linalg.norm(remote, axis=1) <= config.far_m) & in_view
        pieces.append(remote[valid])
        kinds.append(np.full(valid.sum(), 2, dtype=np.uint8))
    if old_count:
        low, high = points.min(axis=0) - config.clutter_margin_m, points.max(axis=0) + config.clutter_margin_m
        low[2], high[2] = max(low[2], config.near_m), min(high[2], config.far_m)
        pieces.append(generator.uniform(low, high, (old_count, 3)))
        kinds.append(np.full(old_count, 3, dtype=np.uint8))
    return (np.concatenate(pieces), np.concatenate(kinds)) if pieces else (np.empty((0, 3)), np.empty(0, dtype=np.uint8))


def _prepare_candidates(candidates, supplied_ids, vertices, sensor_vertices, faces, transform, config, intrinsics, visible):
    if candidates is None:
        raise ValueError("sampled_points_mesh_visibility requires candidate_points_m")
    candidates = np.asarray(candidates, dtype=np.float64)
    if candidates.ndim != 2 or candidates.shape[1:] != (3,) or not len(candidates) or not np.isfinite(candidates).all():
        raise ValueError("candidate_points_m must be finite nonempty (C, 3) world coordinates")
    vertex_ids = np.full(len(candidates), -1, dtype=np.int64)
    if supplied_ids is not None:
        supplied = np.asarray(supplied_ids)
        if (supplied.shape != (len(candidates),) or not np.issubdtype(supplied.dtype, np.integer)
                or np.any(supplied < 0) or np.any(supplied >= len(vertices))):
            raise ValueError("candidate_vertex_indices must be valid full-mesh vertex indices")
        vertex_ids = supplied.astype(np.int64)
        if not np.allclose(candidates, vertices[vertex_ids], atol=1e-7, rtol=0):
            raise ValueError("candidate_vertex_indices do not match candidate coordinates")
    sensor_points = candidates @ transform[:3, :3].T + transform[:3, 3]
    accepted, face_ids, _, rescued = _candidate_mesh_depth_visibility(sensor_vertices, faces, sensor_points, config)
    pixels, in_view = _candidate_pixels(sensor_points, intrinsics)
    accepted &= in_view
    p = pixels[accepted]
    visible[p[:, 0], p[:, 1]] = True
    return {"points": sensor_points, "pixels": pixels, "accepted": accepted, "faces": face_ids,
            "vertex_ids": vertex_ids, "count": len(candidates), "visible_count": int(accepted.sum()),
            "silhouette_rescues": int((accepted & rescued).sum())}


def simulate_mesh_observation(vertices_m: np.ndarray, faces: np.ndarray,
        config: SensorSimulationConfig | Mapping[str, Any], *, seed: int | None = None,
        rng: np.random.Generator | None = None, T_sensor_from_world: np.ndarray | None = None,
        candidate_points_m: np.ndarray | None = None,
        candidate_vertex_indices: np.ndarray | None = None) -> MeshObservation:
    """Render complete mesh before any target subsampling; never insert hidden GT.

    Empty observations are returned explicitly for the caller to skip/retry with
    recorded provenance. The raw observation has no target count or target IDs.
    """
    if not isinstance(config, SensorSimulationConfig):
        config = SensorSimulationConfig(**dict(config))
    if seed is not None and rng is not None:
        raise ValueError("pass seed or rng, not both")
    generator = np.random.default_rng(seed) if rng is None else rng
    vertices, faces_array = np.asarray(vertices_m, dtype=np.float64), np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices) or not np.all(np.isfinite(vertices)):
        raise ValueError("vertices_m must be finite nonempty (V, 3) metric coordinates")
    if (faces_array.ndim != 2 or faces_array.shape[1:] != (3,) or not len(faces_array)
            or not np.issubdtype(faces_array.dtype, np.integer)
            or faces_array.min() < 0 or faces_array.max() >= len(vertices)):
        raise ValueError("faces must be nonempty integer (F, 3) valid vertex indices")
    transform = (_camera_transform(vertices, config, generator) if T_sensor_from_world is None
                 else _validate_transform(T_sensor_from_world))
    sensor_vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
    point_map, face_map, intrinsics, renderer_name = _render_surface(sensor_vertices, faces_array, config)
    visible = face_map >= 0
    candidate_mode = config.observation_mode == "sampled_points_mesh_visibility"
    candidate_data = {}
    if candidate_mode:
        if renderer_name != "open3d":
            raise ValueError("sampled_points_mesh_visibility requires Open3D")
        candidate_data = _prepare_candidates(candidate_points_m, candidate_vertex_indices, vertices,
            sensor_vertices, faces_array, transform, config, intrinsics, visible)
    elif candidate_points_m is not None or candidate_vertex_indices is not None:
        raise ValueError("candidate arguments require sampled_points_mesh_visibility mode")
    occlusion_config = replace(config, regional_mask="none", regional_mask_probability=0)
    occluded, patches = _spatial_occlusion_mask(visible, occlusion_config, generator)
    detection_config = replace(config, occlusion_probability=config.detection_mask_probability,
        occlusion_count_range=config.detection_count_range, occlusion_fraction_range=config.detection_fraction_range,
        occlusion_shape=config.detection_shape)
    detection_mask, detection_patches = _spatial_occlusion_mask(visible, detection_config, generator)
    for patch in detection_patches:
        patch["kind"] = "regional_detection_mask"
    blocked = occluded | detection_mask
    if candidate_mode:
        pixels_all = candidate_data["pixels"]
        allowed = candidate_data["accepted"] & ~blocked[pixels_all[:, 0], pixels_all[:, 1]]
        base_candidate_ids = np.flatnonzero(allowed)
        points, pixels = candidate_data["points"][allowed].copy(), pixels_all[allowed]
        base_faces, base_vertex_ids = candidate_data["faces"][allowed], candidate_data["vertex_ids"][allowed]
        selected = _angular_selection(points, config)
    else:
        rows, columns = np.nonzero(visible & ~blocked)
        points, pixels = point_map[rows, columns], np.column_stack([rows, columns])
        base_faces = face_map[rows, columns]
        base_candidate_ids = np.full(len(points), -1, dtype=np.int64)
        base_vertex_ids = np.full(len(points), -1, dtype=np.int64)
        selected = np.arange(len(points)) if renderer_name == "open3d" else _angular_selection(points, config)
    selected = selected[generator.random(len(selected)) >= config.dropout_probability]
    if config.max_returns and len(selected) > config.max_returns:
        selected = np.sort(generator.choice(selected, config.max_returns, replace=False))
    points, pixels = points[selected], pixels[selected]
    selected_faces, clean = base_faces[selected], points.copy()
    selected_candidate_ids, selected_vertex_ids = base_candidate_ids[selected], base_vertex_ids[selected]
    if len(points):
        radius = np.linalg.norm(points, axis=1)
        azimuth = np.arctan2(points[:, 0], points[:, 2])
        elevation = np.arctan2(points[:, 1], np.linalg.norm(points[:, [0, 2]], axis=1))
        std_range = config.range_noise_std_m + config.range_noise_quadratic * radius ** 2
        sigma_az = (config.angular_noise_std_deg if config.azimuth_noise_std_deg is None
                    else config.azimuth_noise_std_deg)
        sigma_el = (config.angular_noise_std_deg if config.elevation_noise_std_deg is None
                    else config.elevation_noise_std_deg)
        noisy_radius = radius + generator.normal(size=len(points)) * std_range
        noisy_azimuth = azimuth + generator.normal(size=len(points)) * np.deg2rad(sigma_az)
        noisy_elevation = elevation + generator.normal(size=len(points)) * np.deg2rad(sigma_el)
        # Preserve exact candidate coordinates when every perturbation is zero.
        if np.any(std_range) or sigma_az or sigma_el:
            points = np.column_stack([noisy_radius * np.cos(noisy_elevation) * np.sin(noisy_azimuth),
                noisy_radius * np.sin(noisy_elevation),
                noisy_radius * np.cos(noisy_elevation) * np.cos(noisy_azimuth)])
        if config.modality == "depth" and config.depth_quantization_m:
            z = points[:, 2].copy()
            points *= (np.rint(z / config.depth_quantization_m) * config.depth_quantization_m / z)[:, None]
        valid = (noisy_radius > 0) & (points[:, 2] >= config.near_m) & (points[:, 2] <= config.far_m)
        points, pixels, selected_faces, clean = points[valid], pixels[valid], selected_faces[valid], clean[valid]
        selected_candidate_ids, selected_vertex_ids = selected_candidate_ids[valid], selected_vertex_ids[valid]
    surviving_surface_returns = len(points)
    invalid_reason = None
    if len(points) < 2:
        invalid_reason = "fewer_than_two_real_surface_returns_before_clutter"
        points, clean = points[:0], clean[:0]
        pixels, selected_faces = pixels[:0], selected_faces[:0]
        selected_candidate_ids, selected_vertex_ids = selected_candidate_ids[:0], selected_vertex_ids[:0]
    retained = np.zeros_like(visible)
    retained[pixels[:, 0], pixels[:, 1]] = True
    is_perturbed = np.linalg.norm(points - clean, axis=1) > 1e-10
    count_surface = len(points)
    extra_points, extra_kinds = _append_outliers(points, config, generator, intrinsics, sensor_vertices)
    count_clutter = len(extra_points)
    outlier_kind = np.concatenate([np.zeros(count_surface, dtype=np.uint8), extra_kinds])
    if count_clutter:
        points = np.concatenate([points, extra_points])
        pixels = np.concatenate([pixels, np.full((count_clutter, 2), -1, dtype=np.int64)])
        selected_faces = np.concatenate([selected_faces, np.full(count_clutter, -1, dtype=np.int64)])
        selected_candidate_ids = np.concatenate([selected_candidate_ids, np.full(count_clutter, -1, dtype=np.int64)])
        selected_vertex_ids = np.concatenate([selected_vertex_ids, np.full(count_clutter, -1, dtype=np.int64)])
        is_perturbed = np.concatenate([is_perturbed, np.ones(count_clutter, dtype=bool)])
    is_clutter = outlier_kind != 0
    metadata = {
        "schema_version": 2, "modality": config.modality, "units": "m", "seed": seed,
        "coordinate_convention": "sensor_x_right_y_down_z_forward",
        "transform_convention": "p_sensor = R @ p_world + t",
        "T_sensor_from_world": transform.tolist(), "R": transform[:3, :3].tolist(), "t": transform[:3, 3].tolist(),
        "config": config.to_dict(), "intrinsics": intrinsics,
        "renderer": renderer_name,
        "visibility": ("full_triangle_mesh_first_hit_raycast_before_target_sampling" if renderer_name == "open3d"
                       else "full_triangle_mesh_perspective_z_buffer_before_target_sampling"),
        "occlusion_model": "spatially_correlated_contiguous_masks_not_external_object_meshes",
        "occlusion_space": "azimuth_elevation_grid" if intrinsics["projection"] == "angular_beams" else "projected_image_grid",
        "occlusion_patches": patches,
        "detection_patches": detection_patches,
        "observation_mode": config.observation_mode,
        "candidate_count": candidate_data.get("count", 0),
        "visible_candidates": candidate_data.get("visible_count", 0),
        "silhouette_rescued_candidates": candidate_data.get("silhouette_rescues", 0),
        "occlusion_rectangles_xywh": [p["xywh"] for p in patches if p["shape"] == "rectangle"],
        "regional_mask_semantics": "sensor_image_region_not_anatomical_or_RF_detection_ground_truth",
        "primary_missingness": "full_mesh_self_occlusion_and_spatially_correlated_masks",
        "secondary_iid_dropout_probability": config.dropout_probability,
        "multi_view_fusion": False,
        "angular_sampling": (("nearest_range_visible_candidate_per_angular_bin" if candidate_mode else
                              "exact_angular_grid_first_hit_rays" if renderer_name == "open3d"
                              else "nearest_range_visible_raster_sample_per_angular_bin")
                             if config.modality != "depth" else None),
        "radar_approximation": "sparse_surface_point_returns_no_RF_RCS_Doppler_or_through_body_physics" if config.modality == "radar" else None,
        "visible_surface_pixels": int(visible.sum()), "occluded_surface_pixels": int((visible & occluded).sum()),
        "surface_returns": count_surface, "clutter_returns": count_clutter, "raw_returns": len(points),
        "local_outlier_returns": int(np.sum(outlier_kind == 1)),
        "remote_outlier_returns": int(np.sum(outlier_kind == 2)),
        "detection_masked_surface_pixels": int((visible & detection_mask).sum()),
        "measurement_noise_coordinates": "independent_gaussian_range_azimuth_elevation",
        "surface_returns_before_validity_guard": surviving_surface_returns,
        "invalid_reason": invalid_reason,
        "ground_truth_fallback": False,
    }
    return MeshObservation(points, transform, selected_faces, pixels.astype(np.int64),
                           is_clutter, is_perturbed, visible, occluded, retained, metadata,
                           selected_candidate_ids, selected_vertex_ids, detection_mask, outlier_kind)


def fixed_point_sample(observation_or_points: MeshObservation | np.ndarray, count: int,
                       rng: np.random.Generator, *, return_indices: bool = False):
    """Sample surviving observations only; include all returns before repetition."""
    points = observation_or_points.points_m if isinstance(observation_or_points, MeshObservation) else np.asarray(observation_or_points)
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("count must be a positive integer")
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.all(np.isfinite(points)):
        raise ValueError("observed points must be finite (N, 3)")
    if not len(points):
        raise ValueError("empty sensor observation: retry/skip explicitly, never fill with GT")
    if len(points) >= count:
        indices = rng.choice(len(points), count, replace=False)
    else:
        indices = np.concatenate([np.arange(len(points)), rng.choice(len(points), count - len(points), replace=True)])
        rng.shuffle(indices)
    sampled = points[indices].copy()
    return (sampled, indices) if return_indices else sampled

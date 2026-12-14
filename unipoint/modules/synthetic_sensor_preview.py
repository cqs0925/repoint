"""Metric camera visibility, contiguous occlusion and explicit Gaussian errors."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

from unipoint.datasets.sensor_simulation import (
    SensorSimulationConfig, _candidate_mesh_depth_visibility,
)


def camera_view(vertices, front, azimuth_deg, downward_pitch_deg, distance_m=3.2):
    """Z-up human-height pinhole camera; coordinates x-right/y-down/z-forward."""
    vertices = np.asarray(vertices, dtype=np.float64)
    front = np.asarray(front, dtype=np.float64).copy()
    front[2] = 0
    horizontal_length = np.linalg.norm(front)
    # Full AMASS includes lying/rotated poses. Uniform azimuth remains uniform
    # when the body front is vertical and has no defined horizontal heading.
    front = front/horizontal_length if horizontal_length > 1e-8 else np.array([0., 1., 0.])
    angle = np.deg2rad(azimuth_deg)
    horizontal = np.array([front[0]*np.cos(angle)-front[1]*np.sin(angle),
                           front[0]*np.sin(angle)+front[1]*np.cos(angle), 0.])
    center = (vertices.min(0)+vertices.max(0))/2
    origin = center + distance_m*horizontal
    origin[2] = vertices[:, 2].min()+1.30
    pitch = np.deg2rad(downward_pitch_deg)
    forward = -horizontal*np.cos(pitch)-np.array([0., 0., 1.])*np.sin(pitch)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, -rotation@origin
    return dict(origin_m=origin, transform=transform, azimuth_deg=float(azimuth_deg),
                downward_pitch_deg=float(downward_pitch_deg), height_m=1.30,
                distance_m=float(distance_m), width=1280, height=960, vertical_fov_deg=55.)


def visible_vertices(vertices, faces, camera, min_vertices=600):
    """Full mesh first-hit test at every vertex's exact perspective direction."""
    transform = camera['transform']
    sensor = np.asarray(vertices)@transform[:3, :3].T+transform[:3, 3]
    cfg = SensorSimulationConfig(width=camera['width'], height=camera['height'],
        vertical_fov_deg=camera['vertical_fov_deg'], renderer='open3d',
        visibility_tolerance_m=.001, silhouette_tolerance_m=.0002,
        raycast_threads=1)
    accepted, _, depths, rescued = _candidate_mesh_depth_visibility(sensor, faces, sensor, cfg)
    focal = .5*cfg.height/np.tan(np.deg2rad(cfg.vertical_fov_deg)/2)
    uv = sensor[:, :2]/sensor[:, 2, None]*focal + [cfg.width/2, cfg.height/2]
    in_frame = ((sensor[:, 2] > cfg.near_m) & (sensor[:, 2] < cfg.far_m)
                & (uv[:, 0] >= 0) & (uv[:, 0] < cfg.width)
                & (uv[:, 1] >= 0) & (uv[:, 1] < cfg.height))
    ids = np.flatnonzero(accepted & in_frame)
    if len(ids) < min_vertices:
        raise ValueError(f'Too few visible vertices for this preview: {len(ids)}')
    return ids, uv[ids], dict(in_frame_vertices=int(in_frame.sum()),
        self_hidden_vertices=int((in_frame & ~accepted).sum()),
        silhouette_rescues=int(rescued[ids].sum()),
        max_first_hit_error_m=float(np.abs(depths[ids]-sensor[ids, 2]).max()) if len(ids) else 0.)


def region_occlusion(uv, camera, vertices, seed, shape='rectangle', fraction=.30):
    """One connected image-space foreground patch, shared across noise draws."""
    uv = np.asarray(uv)
    rng = np.random.default_rng(seed)
    lo, hi = uv.min(0), uv.max(0)
    center = lo+(hi-lo)*rng.uniform(.38, .62, 2)
    axes = (hi-lo)*np.array([.48, .25])
    relative = np.abs((uv-center)/axes)
    score = (np.linalg.norm(relative, axis=1) if shape == 'ellipse'
             else np.max(relative, axis=1))
    threshold = float(np.quantile(score, fraction))
    blocked = score <= threshold
    extent = axes*threshold
    if shape == 'ellipse':
        angles = np.linspace(0, 2*np.pi, 49)[:-1]
        boundary = center+np.stack([np.cos(angles), np.sin(angles)], 1)*extent
    else:
        boundary = center+np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*extent
    transform = camera['transform']
    sensor = np.asarray(vertices)@transform[:3, :3].T+transform[:3, 3]
    plane_depth = max(.2, float(sensor[:, 2].min())-.30)
    focal = .5*camera['height']/np.tan(np.deg2rad(camera['vertical_fov_deg'])/2)
    plane = np.column_stack([(boundary-[camera['width']/2, camera['height']/2])
                              /focal*plane_depth, np.full(len(boundary), plane_depth)])
    world = (plane-transform[:3, 3])@transform[:3, :3]
    return blocked, dict(shape=shape, center_uv=center.tolist(), half_extent_uv=extent.tolist(),
        actual_fraction=float(blocked.mean()), plane_vertices_m=world.tolist(),
        decision_coordinates='clean projected vertex before measurement noise')


def outward_vertex_normals(vertices, faces):
    """Area-weighted vertex normals with positive-volume outward orientation."""
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces)
    centered = vertices-vertices.mean(0)
    tri = centered[faces]
    face_normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    signed_volume = np.einsum('ij,ij->i', tri[:, 0], face_normals).sum()/6
    if abs(signed_volume) < 1e-8:
        raise ValueError('Degenerate body surface')
    if signed_volume < 0:
        face_normals *= -1
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    length = np.linalg.norm(normals, axis=1)
    if np.any(length < 1e-12):
        raise ValueError('Undefined vertex normal')
    return normals/length[:, None]


def outward_gaussian_errors(points, normals, uniform_draw, mean_cm, std_cm):
    """N(mu, sigma²) conditioned on positive displacement along outward normals.

    Inverse CDF is equivalent to redrawing negative Gaussian values. Requested
    mu/sigma describe the untruncated Gaussian, not the resulting distribution.
    """
    if mean_cm < 0 or std_cm <= 0:
        raise ValueError('Require nonnegative mean and positive standard deviation')
    uniform = np.asarray(uniform_draw)
    if uniform.shape != (len(points),) or np.any((uniform <= 0) | (uniform >= 1)):
        raise ValueError('One open-interval uniform draw per point is required')
    lower = ndtr(-mean_cm/std_cm)
    probability = np.minimum(lower+(1-lower)*uniform, np.nextafter(1., 0.))
    amplitude = (mean_cm+std_cm*ndtri(probability))/100
    assert np.all(amplitude > 0)
    return np.asarray(points)+amplitude[:, None]*normals, amplitude

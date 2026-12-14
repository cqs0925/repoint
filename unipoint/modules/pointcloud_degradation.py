"""Specified offline observation corruption in physical metres."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import ndtr, ndtri

from unipoint.modules.synthetic_sensor_preview import camera_view, visible_vertices, outward_vertex_normals


def stable_seed(global_seed, sequence_id, original_frame_id, view_id, retry_id):
    key = [int(global_seed), str(sequence_id), int(original_frame_id), int(view_id), int(retry_id)]
    return int.from_bytes(hashlib.sha256(json.dumps(key, ensure_ascii=False,
        separators=(',', ':')).encode()).digest()[:8], 'little')


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def clean_knn(points, k):
    if len(points) < k:
        raise ValueError('Not enough clean visible vertices for the requested neighborhood')
    queried = cKDTree(points).query(points, k=k, workers=1)[1]
    # Tied coincident vertices can displace the queried vertex; explicitly keep self.
    result = np.empty((len(points), k), dtype=np.int64)
    for row, neighbors in enumerate(queried):
        result[row, 0] = row
        result[row, 1:] = neighbors[neighbors != row][:k-1]
    return result


def corrupt_visible(points, uv, config, rng, normals):
    p0 = np.asarray(points, dtype=np.float64)
    mean = float(rng.uniform(config['noise_mean_min_m'], config['noise_mean_max_m']))
    std = np.sqrt(config['noise_variance_per_mean_m'] * mean)
    normals = np.asarray(normals, dtype=np.float64)
    if normals.shape != p0.shape or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-7):
        raise ValueError('Require unit outward normals from the full clean SMPL mesh')
    alpha, k = float(config['noise_corr_weight']), int(config['noise_knn'])
    neighbors = clean_knn(p0, k)
    z, u = rng.standard_normal(len(p0)), rng.standard_normal(len(p0))
    correlated = u[neighbors].sum(axis=1)/np.sqrt(k)
    epsilon = (z+alpha*correlated)/np.sqrt(1+alpha**2)
    # Gaussian copula: preserve spatial dependence while conditioning each
    # marginal length on r >= 0. No clipping atom and no cloud-wise rescaling.
    if std:
        lower = ndtr(-mean/std)
        quantiles = np.clip(lower+(1-lower)*ndtr(epsilon),
                            np.nextafter(lower, 1.), np.nextafter(1., 0.))
        lengths = np.maximum(0., mean+std*ndtri(quantiles))
    else:
        lengths = np.full(len(p0), mean)
    noisy = p0+lengths[:, None]*normals
    enabled = bool(rng.random() < config['occlusion_probability'])
    blocked = np.zeros(len(p0), dtype=bool)
    center = None
    if enabled:
        center = int(rng.integers(len(p0)))
        squared = np.sum((uv-uv[center])**2, axis=1)
        count = int(np.floor(config['occlusion_ratio']*len(p0)))
        if count:
            other = np.flatnonzero(np.arange(len(p0)) != center)
            nearest = other[np.argsort(squared[other], kind='stable')[:count-1]]
            blocked[np.r_[center, nearest]] = True
    retained = np.flatnonzero(~blocked)
    selected = (rng.choice(retained, size=config['num_points'], replace=False)
                if len(retained) >= config['num_points'] else None)
    return dict(strength_m=mean, mean_m=mean, std_m=float(std), lengths_m=lengths,
        normals=normals, neighbors=neighbors, z=z, u=u,
        epsilon=epsilon, noisy=noisy, occlusion_enabled=enabled, mask_center_local_id=center,
        blocked=blocked, retained=retained, selected=selected)


def paired_endpoints(visible_noisy, retained_ids, selected_ids, gt_m):
    """Existing source_frame_v1 normalization shared by input and complete GT."""
    retained = visible_noisy[retained_ids]
    center = retained.mean(0)
    radius = float(np.linalg.norm(retained-center, axis=1).max())
    if radius <= 1e-8:
        raise ValueError('Degenerate retained observation')
    source = ((visible_noisy[selected_ids]-center)/radius).astype(np.float32)
    target = ((np.asarray(gt_m, dtype=np.float64)-center)/radius).astype(np.float32)
    rows, permutation = linear_sum_assignment(cdist(source.astype(np.float64), target.astype(np.float64), 'sqeuclidean'))
    np.testing.assert_array_equal(rows, np.arange(len(source)))
    return dict(source=source, target=target[permutation], center=center,
                radius=radius, target_permutation=permutation)


def generate_view(mesh, faces, front, gt_m, sequence_id, original_frame_id, view_id, config, normals=None):
    if config['sample_with_replacement'] or config['num_points'] != 300:
        raise ValueError('This protocol requires 300 observations without replacement')
    if not (0 <= config['noise_mean_min_m'] <= config['noise_mean_max_m'] and config['noise_variance_per_mean_m'] >= 0):
        raise ValueError('Invalid configured noise bounds')
    if normals is None:
        normals = outward_vertex_normals(mesh, faces)
    for retry_id in range(config['max_view_retries']+1):
        seed = stable_seed(config['global_seed'], sequence_id, original_frame_id, view_id, retry_id)
        rng = np.random.default_rng(seed)
        azimuth = float(rng.uniform(*config['azimuth_deg']))
        pitch = float(rng.uniform(*config['camera_downward_pitch_deg']))
        camera = camera_view(mesh, front, azimuth, pitch, config['camera_distance_m'])
        ids, uv, visibility = visible_vertices(mesh, faces, camera, min_vertices=0)
        if len(ids) < max(config['noise_knn'], config['num_points']):
            continue
        result = corrupt_visible(mesh[ids], uv, config, rng, normals[ids])
        if result['selected'] is None:
            continue
        endpoints = paired_endpoints(result['noisy'], result['retained'], result['selected'], gt_m)
        return dict(**result, endpoints=endpoints, visible_ids=ids, uv=uv, visibility=visibility,
                    camera=camera, seed=seed, retry_id=retry_id)
    raise ValueError(f'Failed view after {config["max_view_retries"]} retries: {sequence_id}/{original_frame_id}/{view_id}')

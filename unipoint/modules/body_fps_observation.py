"""Preview candidate-first observations without changing the published cache recipe."""
import hashlib

import numpy as np

from unipoint.modules.pointcloud_degradation import stable_seed, corrupt_visible, paired_endpoints
from unipoint.modules.synthetic_sensor_preview import camera_view, visible_vertices, outward_vertex_normals


def random_xyz_observation(result, clean_visible, gt_m):
    """Redirect the same lengths uniformly on the sphere, preserving all choices.

    A separate deterministic stream leaves the cameras, scalar lengths, clean
    projected occlusion and final selected vertex IDs identical to the baseline.
    The displacement vector is isotropic; its radius, rather than each XYZ
    component, retains the previously configured truncated normal distribution.
    """
    key = f"{result['seed']}:random_xyz_direction_v1".encode()
    direction_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
    rng = np.random.default_rng(direction_seed)
    directions = rng.standard_normal((len(clean_visible), 3))
    norms = np.linalg.norm(directions, axis=1)
    while np.any(norms == 0):
        directions[norms == 0] = rng.standard_normal((int((norms == 0).sum()), 3))
        norms = np.linalg.norm(directions, axis=1)
    directions /= norms[:, None]
    noisy = np.asarray(clean_visible, dtype=np.float64) + result['lengths_m'][:, None]*directions
    return dict(result, noisy=noisy, noise_directions=directions, direction_seed=direction_seed,
        endpoints=paired_endpoints(noisy, result['retained'], result['selected'], gt_m))


def generate_body_candidate_view(mesh, faces, front, gt_m, sequence_id, frame_id, view_id,
                                 config, candidate_ids, normals=None, noise_direction='outward_normal'):
    """Fixed template FPS IDs -> visible candidates -> noise/mask -> uniform 300.

    Visibility is intersected with the fixed candidate set. The occluding surface
    remains the full 6890-vertex mesh, including its hands, so sparsifying the
    observations never opens holes or exposes back-facing/occluded body regions.
    All-vertex visibility is retained only for the preview's before/after panel.
    """
    candidates = np.asarray(candidate_ids)
    if noise_direction not in ('outward_normal', 'random_xyz'):
        raise ValueError('Unknown noise direction')
    if (candidates.ndim != 1 or candidates.dtype.kind not in 'iu'
            or len(np.unique(candidates)) != len(candidates)
            or candidates.min() < 0 or candidates.max() >= len(mesh)):
        raise ValueError('Require unique valid template vertex IDs')
    if config['num_points'] != 300 or config['sample_with_replacement']:
        raise ValueError('Require 300 points without replacement')
    accepted_candidate = np.zeros(len(mesh), dtype=bool)
    accepted_candidate[candidates] = True
    if normals is None:
        normals = outward_vertex_normals(mesh, faces)
    for retry in range(config['max_view_retries']+1):
        seed = stable_seed(config['global_seed'], sequence_id, frame_id, view_id, retry)
        rng = np.random.default_rng(seed)
        azimuth = float(rng.uniform(*config['azimuth_deg']))
        pitch = float(rng.uniform(*config['camera_downward_pitch_deg']))
        camera = camera_view(mesh, front, azimuth, pitch, config['camera_distance_m'])
        full_ids, full_uv, visibility = visible_vertices(mesh, faces, camera, min_vertices=0)
        keep = accepted_candidate[full_ids]
        ids, uv = full_ids[keep], full_uv[keep]
        if len(ids) < max(config['noise_knn'], config['num_points']):
            continue
        result = corrupt_visible(mesh[ids], uv, config, rng, normals[ids])
        if result['selected'] is None:
            continue
        observation = dict(**result, visible_ids=ids, uv=uv, full_visible_ids=full_ids,
            visibility=visibility, camera=camera, seed=seed, retry_id=retry)
        if noise_direction == 'random_xyz':
            return random_xyz_observation(observation, mesh[ids], gt_m)
        return dict(observation,
            endpoints=paired_endpoints(result['noisy'], result['retained'], result['selected'], gt_m))
    raise ValueError(f'Not enough visible body candidates: {sequence_id}/{frame_id}/{view_id}')

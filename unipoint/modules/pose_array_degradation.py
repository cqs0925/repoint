"""Pose-following sparse lattices, independent of the existing sensor recipe.

First sample 300--500 distinct body vertices; move those observations onto sparse
local lattices around posed body segments. The variable-length raw cloud is
preserved and 300 observations are selected for the existing Bridge contract.
SMPL joint regression here only defines geometric axes, not a fitted target.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from unipoint.modules.pointcloud_degradation import stable_seed, paired_endpoints

# Dominant neutral-template skinning labels, geometric axis joint pair.
PARTS = (
    ('torso', (0, 3, 6, 9, 13, 14), (0, 12)),
    ('head', (12, 15), (12, 15)),
    ('left_upper_arm', (16,), (16, 18)),
    ('right_upper_arm', (17,), (17, 19)),
    ('left_forearm', (18, 20), (18, 20)),
    ('right_forearm', (19, 21), (19, 21)),
    ('left_thigh', (1,), (1, 4)),
    ('right_thigh', (2,), (2, 5)),
    ('left_shin', (4,), (4, 7)),
    ('right_shin', (5,), (5, 8)),
    ('left_foot', (7, 10), (7, 10)),
    ('right_foot', (8, 11), (8, 11)),
)


def _points(value, name, size=None):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not len(value) or not np.isfinite(value).all():
        raise ValueError(f'{name} must be finite [N,3]')
    if size is not None and len(value) != size:
        raise ValueError(f'{name} must contain {size} points')
    return value


def _range(config, name, minimum=0.):
    value = np.asarray(config[name], dtype=np.float64)
    if value.shape != (2,) or not np.isfinite(value).all() or not minimum <= value[0] <= value[1]:
        raise ValueError(f'Invalid {name}')
    return value


def _basis(axis, front, lateral):
    norm = np.linalg.norm(axis)
    if norm < 1e-7:
        raise ValueError('Degenerate body segment axis')
    z = axis/norm
    x = front-z*np.dot(front, z)
    if np.linalg.norm(x) < 1e-7:
        x = lateral-z*np.dot(lateral, z)
    if np.linalg.norm(x) < 1e-7:
        raise ValueError('Cannot determine body-local lattice orientation')
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def generate_pose_array(mesh, gt_m, joints, body_labels, candidate_ids, front,
                        sequence_id, frame_id, view_id, config):
    """Generate one deterministic raw cloud and a source_frame_v1 paired input.

    ``mesh`` and ``joints`` share the posed physical coordinate system; labels
    and candidate IDs refer to the same SMPL mesh topology. Each part receives
    a cubic lattice oriented along its posed axis. A one-to-one assignment of
    dispersed anchors to lattice sites avoids collisions and preserves N.
    This mode intentionally uses full-body candidates without visibility masking.
    """
    if config.get('mode') != 'pose_array' or config.get('coordinate_protocol') != 'source_frame_v1':
        raise ValueError('Require pose_array / source_frame_v1')
    if config['num_points'] != 300 or config.get('visibility') != 'full_body_candidates':
        raise ValueError('This adapter requires 300 training points and full-body candidates')
    mesh, gt, joints = _points(mesh, 'mesh'), _points(gt_m, 'GT', 300), _points(joints, 'joints')
    if len(joints) < 22:
        raise ValueError('Require SMPL joints 0..21')
    labels, candidates = np.asarray(body_labels), np.asarray(candidate_ids)
    if labels.shape != (len(mesh),) or labels.dtype.kind not in 'iu':
        raise ValueError('Invalid body labels')
    if (candidates.ndim != 1 or not len(candidates) or candidates.dtype.kind not in 'iu'
            or candidates.min() < 0 or candidates.max() >= len(mesh)
            or len(np.unique(candidates)) != len(candidates)
            or not np.isin(labels[candidates], np.arange(22)).all()):
        raise ValueError('Require unique valid body-only candidate IDs')
    counts = np.asarray(config['raw_point_count_range'])
    if (counts.shape != (2,) or counts.dtype.kind not in 'iu'
            or not 300 <= counts[0] <= counts[1] <= min(500, len(candidates))):
        raise ValueError('raw_point_count_range must lie within [300, 500] and candidate count')
    spacing_range = _range(config, 'grid_spacing_m', .06)
    spread_range = _range(config, 'radial_spread_m')
    scale_range = _range(config, 'radial_scale', 1.)
    if spacing_range[1] > .3 or spread_range[1] > 1. or scale_range[1] > 3.:
        raise ValueError('Unsupported lattice extent; prevent oversized candidate grids')
    jitter = float(config['grid_jitter_fraction'])
    axial = float(config['axial_jitter_m'])
    if not np.isfinite(jitter) or not 0 <= jitter <= .15 or not np.isfinite(axial) or not 0 <= axial <= .2:
        raise ValueError('Invalid grid or axial jitter')
    for key in ('random_grid_rotation', 'random_grid_phase'):
        if not isinstance(config.get(key, True), bool):
            raise ValueError(f'{key} must be boolean')
    front = np.asarray(front, dtype=np.float64)
    if front.shape != (3,) or not np.isfinite(front).all() or np.linalg.norm(front) < 1e-7:
        raise ValueError('Invalid body front vector')
    seed = stable_seed(config['global_seed'], str(sequence_id)+':pose_array_v1', frame_id, view_id, 0)
    rng = np.random.default_rng(seed)
    count = int(rng.integers(int(counts[0]), int(counts[1])+1))
    anchor_ids = rng.choice(candidates, size=count, replace=False)
    anchors = mesh[anchor_ids]
    spacing = float(rng.uniform(*spacing_range))
    spread = float(rng.uniform(*spread_range))
    radial_scale = float(rng.uniform(*scale_range))
    raw = np.empty_like(anchors)
    grid_points = np.empty_like(anchors)
    grid_indices = np.empty((count, 3), dtype=np.int32)
    part_ids = np.full(count, -1, dtype=np.int16)
    parts = []
    for part_id, (name, members, (start, end)) in enumerate(PARTS):
        selected = np.flatnonzero(np.isin(labels[anchor_ids], members))
        if not len(selected):
            continue
        vertices = mesh[np.isin(labels, members)]
        basis = _basis(joints[end]-joints[start], front, joints[17]-joints[16])
        # Origin on the bone axis; no independent rescaling of GT or body.
        origin = joints[start].copy()
        local = (anchors[selected]-origin)@basis
        full_local = (vertices-origin)@basis
        phi = rng.uniform(0, 2*np.pi)
        if not config.get('random_grid_rotation', True):
            phi = 0.
        twist = np.array([[np.cos(phi), -np.sin(phi), 0], [np.sin(phi), np.cos(phi), 0], [0, 0, 1.]])
        basis = basis@twist
        local, full_local = local@twist, full_local@twist
        radial = local[:, :2]
        length = np.linalg.norm(radial, axis=1)
        angle = rng.uniform(0, 2*np.pi, len(selected))
        direction = np.column_stack([np.cos(angle), np.sin(angle)])
        nonzero = length > 1e-9
        direction[nonzero] = radial[nonzero]/length[nonzero, None]
        query = local.copy()
        query[:, :2] = radial*radial_scale+direction*rng.uniform(0., spread, (len(selected), 1))
        query[:, 2] += rng.uniform(-axial, axial, len(selected))
        phase = rng.uniform(-.5, .5, 3)
        if not config.get('random_grid_phase', True):
            phase[:] = 0.
        radial_bound = float(np.max(np.linalg.norm(full_local[:, :2], axis=1))*radial_scale+spread+spacing)
        lo = np.array([-radial_bound, -radial_bound, full_local[:, 2].min()-axial-spacing])
        hi = np.array([radial_bound, radial_bound, full_local[:, 2].max()+axial+spacing])
        low_i, high_i = np.floor(lo/spacing-phase).astype(int), np.ceil(hi/spacing-phase).astype(int)
        shape = high_i-low_i+1
        if np.prod(shape, dtype=np.int64) > 250000:
            raise ValueError('Body extent produces an oversized lattice')
        lattice_i = np.stack(np.meshgrid(*(np.arange(a,b+1) for a,b in zip(low_i, high_i)), indexing='ij'),axis=-1).reshape(-1,3)
        lattice = (lattice_i+phase)*spacing
        valid = np.linalg.norm(lattice[:, :2], axis=1) <= radial_bound
        lattice_i, lattice = lattice_i[valid], lattice[valid]
        if len(lattice) < len(selected):
            raise ValueError('Too few distinct lattice sites for this body part')
        rows, assigned = linear_sum_assignment(cdist(query, lattice, metric='sqeuclidean'))
        np.testing.assert_array_equal(rows, np.arange(len(selected)))
        site = lattice[assigned]
        local_jitter = rng.uniform(-jitter, jitter, site.shape)*spacing
        grid_points[selected] = site@basis.T+origin
        raw[selected] = (site+local_jitter)@basis.T+origin
        grid_indices[selected] = lattice_i[assigned]
        part_ids[selected] = part_id
        parts.append(dict(part_id=part_id, name=name, count=len(selected),
            origin_m=origin, basis=basis, grid_phase=phase))
    if (np.any(part_ids < 0) or not np.isfinite(raw).all()
            or len(np.unique(raw, axis=0)) != count):
        raise ValueError('Incomplete or duplicate raw observations')
    # Selection uses observations alone. All raw observations define the transform.
    selected = rng.choice(count, size=300, replace=False)
    endpoints = paired_endpoints(raw, np.arange(count), selected, gt)
    return dict(mode='pose_array', seed=seed, raw_points=raw, anchors=anchors,
        anchor_vertex_ids=anchor_ids, selected=selected, part_ids=part_ids,
        grid_points=grid_points, grid_indices=grid_indices, parts=parts,
        spacing_m=spacing, spread_m=spread, radial_scale=radial_scale,
        endpoints=endpoints, raw_count=count, source_vertex_ids=anchor_ids[selected])

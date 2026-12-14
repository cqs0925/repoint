"""Opt-in point budgets for compact pairs; the published 300-point dtype is unchanged."""
from pathlib import Path
import numpy as np
from unipoint.modules.synthetic_pair_storage import PAIR_DTYPE, RECORD, VIEW


def cache_num_points(metadata):
    configured = metadata.get('config', {}).get('num_points', 300)
    value = metadata.get('num_points', configured)
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError('Cache num_points must be a positive uint16-compatible integer')
    if 'num_points' in metadata.get('config', {}) and configured != value:
        raise ValueError('Cache point-count declarations disagree')
    return value


def pair_dtype(num_points=300):
    n = cache_num_points({'num_points': num_points})
    if n == 300:
        return PAIR_DTYPE
    return np.dtype([('record', RECORD), ('source_shard', '<u2'),
        ('inputs', '<f4', (4, n, 3)), ('targets', '<f4', (4, n, 3)),
        ('centers', '<f8', (4, 3)), ('radii', '<f8', (4,)),
        ('source_vertex_ids', '<u2', (4, n)), ('target_permutation', '<u2', (4, n)),
        ('views', VIEW, (4,))], align=True)


def open_point_segment(path, first, count, num_points, mode='r'):
    dtype = pair_dtype(num_points)
    mapped = np.load(Path(path), mmap_mode='r', allow_pickle=False)
    if mapped.ndim != 1 or mapped.dtype != dtype or first < 0 or count < 1 or first + count > len(mapped):
        raise ValueError('Invalid point-count pair segment')
    offset = mapped.offset + first * dtype.itemsize
    del mapped
    return np.memmap(path, dtype=dtype, offset=offset, shape=(count,), mode=mode)

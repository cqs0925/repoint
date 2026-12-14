"""Compact, memory-mappable synthetic pairs: one structured array per dataset."""
from pathlib import Path
import numpy as np

FORMAT = 'unipoint-cached-multiview-pairs-v3'
DATASETS = ('AMASS', 'H36M')
SPLITS = ('train', 'val', 'test')
RECORD = np.dtype([('gt_row', '<u8'), ('source_row', '<u4'), ('sequence_index', '<u4'),
                   ('frame_id', '<i8'), ('split', 'u1')])
VIEW = np.dtype([('seed', '<u8'), ('retry', 'u1'), ('azimuth_deg', '<f4'), ('pitch_deg', '<f4'),
    ('mean_m', '<f4'), ('std_m', '<f4'), ('actual_mean_m', '<f4'), ('actual_std_m', '<f4'),
    ('visible_count', '<u2'), ('retained_count', '<u2'), ('occlusion', '?'), ('mask_center_vertex', '<i4')])
PAIR_DTYPE = np.dtype([('record', RECORD), ('source_shard', '<u2'),
    ('inputs', '<f4', (4, 300, 3)), ('targets', '<f4', (4, 300, 3)),
    ('centers', '<f8', (4, 3)), ('radii', '<f8', (4,)),
    ('source_vertex_ids', '<u2', (4, 300)), ('target_permutation', '<u2', (4, 300)),
    ('views', VIEW, (4,))], align=True)


def open_segment(path, first=0, count=None, mode='r'):
    """Map only a worker's disjoint row range, so flush never spans the full file."""
    mapped = np.load(Path(path), mmap_mode='r', allow_pickle=False)
    if mapped.ndim != 1 or mapped.dtype != PAIR_DTYPE:
        raise ValueError('Invalid compact pair array')
    if count is None:
        count = len(mapped)-first
    if first < 0 or count < 1 or first+count > len(mapped):
        raise ValueError('Invalid row range')
    offset = mapped.offset+first*PAIR_DTYPE.itemsize
    del mapped
    return np.memmap(path, mode=mode, dtype=PAIR_DTYPE, offset=offset, shape=(count,))

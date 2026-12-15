"""Read-only paired endpoints with explicit epoch indices (safe with spawned workers)."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset
from repoint.formats import format_name
from repoint.modules.synthetic_pair_storage import FORMAT as COMPACT_FORMAT, PAIR_DTYPE
from repoint.modules.point_count_pair_storage import cache_num_points, pair_dtype

FORMAT = 'repoint-cached-multiview-pairs-v2'


def validate_cached_views(root, require_full=True):
    """Metadata/stamp validation; call in a compute allocation before submission."""
    root = Path(root).resolve()
    raw = (root/'metadata.json').read_bytes()
    metadata = json.loads(raw)
    if format_name(metadata.get('format')) == 'repoint-mixed-cached-views-v1':
        from repoint.datasets.mixed_cached_views import validate_mixed_cache
        return validate_mixed_cache(root, require_full=require_full)
    if (format_name(metadata.get('format')) not in (FORMAT, COMPACT_FORMAT) or metadata.get('status') != 'complete'
            or metadata.get('coordinate_protocol') != 'source_frame_v1'):
        raise ValueError('Require a complete multiview paired cache')
    if require_full and metadata.get('scope') != 'full':
        raise ValueError('Pilot cache cannot be used for full pretraining')
    if format_name(metadata['format']) == COMPACT_FORMAT:
        if hashlib.sha256((root/'index.npy').read_bytes()).hexdigest() != metadata['index_sha256']:
            raise ValueError('Compact split index changed')
        for info in metadata['datasets']:
            path = root/info['file']; stat = path.stat()
            if [stat.st_size, stat.st_mtime_ns] != info['stamp']:
                raise ValueError('Completed compact array changed')
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if array.dtype != pair_dtype(cache_num_points(metadata)) or array.shape != (info['count'],):
                raise ValueError('Invalid compact array shape/dtype')
        return dict(test_count=metadata['splits']['test']['count'], counts=metadata['counts'],
                    identity_sha256=metadata['identity_sha256'])
    if hashlib.sha256((root/'plan.json').read_bytes()).hexdigest() != metadata['plan_sha256']:
        raise ValueError('Preparation plan changed')
    for info in metadata['splits'].values():
        digest = hashlib.sha256()
        with (root/info['index_file']).open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != info['index_sha256']:
            raise ValueError('Cached split index changed')
    for name, expected in metadata['validation']['chunk_manifest_hashes'].items():
        chunk = root/'chunks'/name
        contents = (chunk/'complete.json').read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError('Completed chunk manifest changed')
        for field, info in json.loads(contents)['files'].items():
            stat = (chunk/f'{field}.npy').stat()
            if [stat.st_size, stat.st_mtime_ns] != info['stamp']:
                raise ValueError('Completed chunk array changed')
    return dict(test_count=metadata['splits']['test']['count'], counts=metadata['counts'],
                identity_sha256=metadata['identity_sha256'])


class FixedViewArray:
    """Array-style slices for existing full-test inference, fixed cached view 0."""
    def __init__(self, root, split, field):
        self.root, self.field = Path(root), field
        self.metadata = json.loads((self.root/'metadata.json').read_text())
        self.compact = format_name(self.metadata.get('format')) == COMPACT_FORMAT
        entry = self.metadata['splits'][split]
        self.index = np.load(self.root/entry['index_file'], mmap_mode='r')
        if self.compact:
            self.index = self.index[entry['offset']:entry['offset']+entry['count']]
        self._arrays = OrderedDict()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return np.asarray([self[i] for i in range(*item.indices(len(self)))])
        chunk, row = map(int, self.index[int(item)])
        if chunk not in self._arrays:
            if self.compact:
                path = self.root/self.metadata['datasets'][chunk]['file']
                self._arrays[chunk] = np.load(path, mmap_mode='r', allow_pickle=False)[self.field]
            else:
                path = self.root/'chunks'/self.metadata['chunks'][chunk]['name']/f'{self.field}.npy'
                self._arrays[chunk] = np.load(path, mmap_mode='r', allow_pickle=False)
            if len(self._arrays) > 4:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(chunk)
        return np.array(self._arrays[chunk][row, 0], copy=True)


def cached_view_index(seed, frame_index, epoch, count=4):
    if epoch < 0:
        raise ValueError('Epoch must be nonnegative')
    key = f'{seed}:{int(frame_index)}:{int(epoch)//count}'.encode()
    number = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
    return int(np.random.default_rng(number).permutation(count)[int(epoch) % count])


class CachedViewDataset(Dataset):
    """Integer indices use fixed view zero; (index, epoch) selects training views.

    The batch sampler carries epoch through the work queue, so persistent worker
    copies never depend on mutable parent-process epoch state. No geometry,
    matching, normalization or observation noise runs in this loading path.
    """
    epoch_indices = True

    def __init__(self, clean_path, source_path, split=None):
        self.path, self.source_path = Path(clean_path).resolve(), Path(source_path).resolve()
        self.root = self.path.parent
        target, source = json.loads(self.path.read_text()), json.loads(self.source_path.read_text())
        self.metadata = json.loads((self.root/'metadata.json').read_text())
        self.compact = format_name(self.metadata.get('format')) == COMPACT_FORMAT
        if (self.metadata.get('status') != 'complete' or format_name(self.metadata.get('format')) not in (FORMAT, COMPACT_FORMAT)
                or self.metadata.get('coordinate_protocol') != 'source_frame_v1'):
            raise ValueError('Require a complete multiview source_frame_v1 cache')
        identity = self.metadata['identity_sha256']
        if any(d.get('format') != self.metadata['format'] or d.get('identity_sha256') != identity for d in (target, source)):
            raise ValueError('Endpoint descriptor identity mismatch')
        self.split = ('val' if split == 'validation' else split) if self.compact else target['split']
        if self.compact:
            if self.split not in ('train', 'val', 'test') or self.path != self.source_path or self.path.name != 'metadata.json':
                raise ValueError('Compact pairs require their shared metadata.json and explicit split')
        elif source['split'] != self.split or target['endpoint'] != 'points' or source['endpoint'] != 'source':
            raise ValueError('Mismatched endpoint descriptors')
        entry = self.metadata['splits'][self.split]
        if not self.compact and ((self.root/entry['points_file']).resolve() != self.path or
                (self.root/entry['source_points_file']).resolve() != self.source_path):
            raise ValueError('Endpoint path differs from manifest')
        self.index_path = self.root/entry['index_file']
        if not self.compact and (target['index_file'] != entry['index_file'] or source['index_file'] != entry['index_file']):
            raise ValueError('Endpoint frame indices differ')
        self.count, self.num_points, self.files = entry['count'], cache_num_points(self.metadata), []
        self.index_offset = entry.get('offset', 0)
        self.views = self.metadata['config']['cached_views_per_frame']
        self.seed = self.metadata['config']['global_seed']
        self.source_dataset = SimpleNamespace(path=self.source_path)
        self.corruption_config = None
        self._index, self._chunks = None, OrderedDict()

    def __len__(self):
        return self.count

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_index'], state['_chunks'] = None, OrderedDict()
        return state

    def signature(self):
        return dict(format=self.metadata['format'], identity_sha256=self.metadata['identity_sha256'],
            path=str(self.path), split=self.split, count=self.count, num_points=self.num_points,
            selection='per-frame-four-epoch-permutation-v1', validation_view=0)

    def locate(self, item):
        if isinstance(item, (tuple, list)):
            index, epoch = map(int, item)
            view = cached_view_index(self.seed, index, epoch, self.views) if self.split == 'train' else 0
        else:
            index, view = int(item), 0
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._index is None:
            self._index = np.load(self.index_path, mmap_mode='r', allow_pickle=False)
            if self.compact:
                self._index = self._index[self.index_offset:self.index_offset+self.count]
            if self._index.shape != (self.count, 2) or self._index.dtype != np.uint32:
                raise ValueError('Invalid cached frame index')
        chunk, row = map(int, self._index[index])
        return chunk, row, view

    def __getitem__(self, item):
        chunk, row, view = self.locate(item)
        if chunk not in self._chunks:
            if self.compact:
                info = self.metadata['datasets'][chunk]
                packed = np.load(self.root/info['file'], mmap_mode='r', allow_pickle=False)
                if packed.dtype != pair_dtype(self.num_points) or packed.shape != (info['count'],):
                    raise ValueError('Invalid compact pair records')
                arrays = dict(source=packed['inputs'], clean=packed['targets'])
                expected = (info['count'], self.views, self.num_points, 3)
            else:
                path = self.root/'chunks'/self.metadata['chunks'][chunk]['name']
                arrays = {key: np.load(path/f'{name}.npy', mmap_mode='r', allow_pickle=False)
                          for key, name in [('source', 'inputs'), ('clean', 'targets')]}
                expected = (self.metadata['chunks'][chunk]['count'], self.views, self.num_points, 3)
            if any(value.shape != expected or value.dtype != np.float32 for value in arrays.values()):
                raise ValueError('Invalid cached endpoint shape or dtype')
            self._chunks[chunk] = arrays
            if len(self._chunks) > 4:
                self._chunks.popitem(last=False)
        self._chunks.move_to_end(chunk)
        return {key: torch.from_numpy(np.array(value[row, view], copy=True))
                for key, value in self._chunks[chunk].items()}

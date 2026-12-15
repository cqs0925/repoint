"""Equal-weight mixtures of two immutable, frame-aligned compact caches."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from repoint.formats import format_name
from repoint.datasets.cached_views import CachedViewDataset, FixedViewArray
from repoint.modules.point_count_pair_storage import cache_num_points

FORMAT = 'repoint-mixed-cached-views-v1'
RULE = 'alternating-frame-parity-two-epochs-with-four-view-per-component-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def component_metadata(root, require_full=True):
    root=Path(root).resolve();m=json.loads((root/'metadata.json').read_text())
    if (format_name(m.get('format'))!=FORMAT or m.get('status')!='complete'
            or m.get('coordinate_protocol')!='source_frame_v1'
            or m.get('selection')!=RULE or m.get('weights')!=[.5,.5]
            or len(m.get('components',[]))!=2):
        raise ValueError('Require a complete aligned 50/50 mixed cache')
    if require_full and m.get('scope')!='full':
        raise ValueError('Pilot mixed cache cannot supply full training')
    components=[]
    for entry in m['components']:
        path=(root / entry['root']).resolve()
        if path==root or sha(path/'metadata.json')!=entry['metadata_sha256']:
            raise ValueError('Mixed component metadata changed')
        c=json.loads((path/'metadata.json').read_text())
        if (format_name(c.get('format'))!='repoint-cached-multiview-pairs-v3' or c.get('status')!='complete'
                or c.get('coordinate_protocol')!='source_frame_v1'
                or c.get('config',{}).get('cached_views_per_frame')!=4
                or (require_full and c.get('scope')!='full')):
            raise ValueError('Mixture requires two completed four-view compact caches')
        components.append((path,c))
    first,second=[c for _,c in components]
    if len({cache_num_points(m), cache_num_points(first), cache_num_points(second)}) != 1:
        raise ValueError('Mixed cache point counts disagree')
    if (first['index_sha256']!=second['index_sha256'] or first['splits']!=second['splits']
            or first['counts']!=second['counts']):
        raise ValueError('Mixture components differ in frame order or splits')
    if first['counts']['train']%2:
        raise ValueError('Exact 50/50 epoch weights require an even training frame count')
    for split in ('train','val','test'):
        expected=first['splits'][split]['count']*(1 if split=='train' else 2)
        if m['splits'][split]['count']!=expected:
            raise ValueError('Mixed split count mismatch')
    return m,components


def validate_mixed_cache(root, require_full=True):
    from repoint.datasets.cached_views import validate_cached_views
    m,components=component_metadata(root,require_full)
    for path,_ in components:
        validate_cached_views(path,require_full=require_full)
    return dict(test_count=m['splits']['test']['count'],counts=m['counts'],identity_sha256=m['identity_sha256'])


class MixedCachedViewDataset(CachedViewDataset):
    """Same frame budget as one cache; each epoch contains exactly 50% of each.

    The modality is (frame index + epoch) % 2. Every frame uses each modality
    once per two epochs; each modality cycles its four cached views over eight
    epochs. Validation/test enumerate both modalities at fixed view zero.
    """
    epoch_indices=True
    def __init__(self, clean_path, source_path, split=None):
        self.path,self.source_path=Path(clean_path).resolve(),Path(source_path).resolve()
        if self.path!=self.source_path or self.path.name!='metadata.json':
            raise ValueError('Mixture requires its shared metadata.json')
        self.root=self.path.parent
        self.metadata,components=component_metadata(self.root,require_full=False)
        self.split='val' if split=='validation' else split
        if self.split not in ('train','val','test'):
            raise ValueError('Explicit mixture split required')
        self.components=[CachedViewDataset(p/'metadata.json',p/'metadata.json',split=self.split) for p,_ in components]
        self.count=self.metadata['splits'][self.split]['count'];self.num_points=cache_num_points(self.metadata)
        self.files=[];self.corruption_config=None;self.source_dataset=SimpleNamespace(path=self.source_path)
    def locate(self,item):
        index,epoch=(map(int,item) if isinstance(item,(tuple,list)) else (int(item),None))
        if not 0<=index<len(self) or (epoch is not None and epoch<0):
            raise IndexError(item)
        if self.split=='train':
            effective_epoch=0 if epoch is None else epoch
            return (index+effective_epoch)%2,index,None if epoch is None else epoch//2
        return index%2,index//2,None
    def __getitem__(self,item):
        component,index,epoch=self.locate(item)
        return self.components[component][index if epoch is None else (index,epoch)]
    def signature(self):
        return dict(format=self.metadata['format'],identity_sha256=self.metadata['identity_sha256'],path=str(self.path),
            split=self.split,count=self.count,num_points=self.num_points,selection=RULE,weights=[.5,.5],
            components=[d.signature() for d in self.components],validation_view=0,
            evaluation_covers_both_components=True)


def mixed_test_inputs(root):
    m,components=component_metadata(root)
    inputs=[];first=0
    for entry,(path,c) in zip(m['components'],components):
        count=c['splits']['test']['count']
        arrays={key:FixedViewArray(path,'test',field) for key,field in
            [('source','inputs'),('target','targets'),('centers','centers'),('radii','radii')]}
        inputs.append(dict(cache=str(path),dataset='AMASS',model_type='SMPL_topology',
            degradation=entry['name'],first=first,count=count,metadata_sha256=entry['metadata_sha256'],arrays=arrays))
        first+=count
    provenance=dict(format=m['format'],identity_sha256=m['identity_sha256'],counts=m['counts'],
        components=m['components'],weights=m['weights'],fixed_view=0,test_used_for_training_or_selection=False)
    return inputs,provenance

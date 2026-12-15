"""Verify and reuse completed native Bridge predictions for a new frozen regressor."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import io
import numpy as np
from repoint.formats import checkpoint_identity
from repoint.datasets.native import sha256_file


def load_archived_bridge(path, cache, checkpoint_sha256, steps, seed):
    path=Path(path).resolve(strict=True)
    count=len(cache.indices)
    with ZipFile(path) as archive:
        def record(name):return json.loads(archive.read(name))
        identity=record('evaluation_identity.json')
        digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        manifest=record('_archive_manifest.json');metrics=record('metrics.json');summary=record('summary.json')
        if manifest.get('completed') is not True or manifest.get('identity_sha256')!=digest:
            raise ValueError('Incomplete or mismatched source archive')
        for value in (metrics,summary):
            if value.get('status')!='complete' or value.get('full_test') is not True or value.get('samples')!=count or value.get('identity_sha256')!=digest:
                raise ValueError('Source archive is not the complete matching test set')
        if summary.get('missing_conditions')!=[]:
            raise ValueError('Source archive has missing conditions')
        for key,value in cache.identity.items():
            if identity.get(key)!=value:raise ValueError('Cache identity changed: '+key)
        if (checkpoint_identity(identity).get('repoint_checkpoint_sha256')!=checkpoint_sha256 or identity.get('steps')!=steps
                or identity.get('seed')!=seed or identity.get('method')!='ddpm'
                or identity.get('endpoint_frame')!='source_frame_v1'):
            raise ValueError('Bridge checkpoint or sampling protocol changed')
        def array(name):
            raw=archive.read(name);actual=hashlib.sha256(raw).hexdigest()
            expected=manifest['files'][name]
            if len(raw)!=expected['size'] or actual!=expected['sha256'] or actual!=metrics['diagnostic_provenance']['evaluation_files_sha256'][name]:
                raise ValueError('Archived array checksum changed: '+name)
            return np.load(io.BytesIO(raw),allow_pickle=False)
        for name,value in [('source_indices',cache.indices),('sensor_radii',cache.sensor_radii),('sensor_centers',cache.sensor_centers)]:
            if not np.array_equal(array(name+'.npy'),value):raise ValueError('Archived order or source frame changed: '+name)
        member=f'original_{steps}/predicted_points.npy'
        points=array(member)
        if points.shape!=cache.points.shape or points.dtype!=np.float32 or not np.isfinite(points).all():
            raise ValueError('Archived Bridge point shape/dtype/values invalid')
        provenance={'archive':str(path),'archive_sha256':sha256_file(path),
            'evaluation_identity_sha256':digest,'points_sha256':manifest['files'][member]['sha256'],
            'samples':count,'network_rerun':False}
    return points,provenance

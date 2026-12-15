"""Content-addressed evaluation feature caches, independent of trained weights."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np

from data.data_io import DEFAULT_SOURCE, processor_path


def cache_path(directory, meta, names):
    source = Path(meta.get('source_root') or DEFAULT_SOURCE)
    # Keep the historical cache key while avoiding filesystem access to its old source tree.
    source_key = os.path.abspath(source) if source.name.casefold() == 'deephashing' else str(source.resolve())
    identity = dict(preprocessing=meta['preprocessing'], processor_sha256=meta['processor_sha256'],
                    raw_dir=str(Path(meta['raw_dir']).resolve()), source_root=source_key,
                    names_sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest())
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    return Path(directory)/f'features_{key}.npz'


def read_cache(directory, meta, names):
    path=cache_path(directory,meta,names)
    if not path.exists():return None
    processor=processor_path(meta.get('source_root'))
    if hashlib.sha256(processor.read_bytes()).hexdigest()!=meta['processor_sha256']:
        raise ValueError('Current processor differs from feature cache/checkpoint')
    with np.load(path,allow_pickle=False) as archive:
        if archive['names'].tolist()!=list(names):raise ValueError('Feature cache names differ')
        if str(archive['processor_sha256'])!=meta['processor_sha256']:raise ValueError('Feature cache processor differs')
        if str(archive['preprocessing'])!=json.dumps(meta['preprocessing'],sort_keys=True):raise ValueError('Feature cache settings differ')
        return archive['x'],archive['y']


def write_cache(directory, meta, names, x, y):
    path=cache_path(directory,meta,names);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,x=x,y=y,names=np.asarray(names),
                        preprocessing=np.asarray(json.dumps(meta['preprocessing'],sort_keys=True)),
                        processor_sha256=np.asarray(meta['processor_sha256']))
    temporary.replace(path)
    return path

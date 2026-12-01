import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(__file__).resolve().parent
OUT = HOME / 'artifacts'
EXPERTS = ('llmprop', 'vector', 'hybrid', 'graph', 'hyde', 'structured')
TARGETS = ('volume', 'band_gap', 'is_gap_direct')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def key(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def verify(mapping, progress=False):
    items = mapping.items()
    if progress:
        from tqdm import tqdm
        items = tqdm(list(items), desc='Read-only fingerprints')
    for path, expected in items:
        if sha(path) != expected:
            raise ValueError('Registered artifact changed: ' + str(path))


def numeric(series):
    import pandas as pd
    s = series.astype(str).str.strip().str.lower().replace({'true': '1', 'false': '0'})
    return pd.to_numeric(s, errors='coerce').to_numpy(float)


def checked_npz(path, context):
    path = Path(path)
    meta = read(str(path) + '.json')
    if meta['context'] != context or meta['sha256'] != sha(path):
        raise ValueError('Checkpoint context/checksum mismatch: ' + str(path))
    return load_npz(path)


def commit_npz(path, context, **arrays):
    npz(path, **arrays)
    save(str(path) + '.json', {'context': context, 'sha256': sha(path)})

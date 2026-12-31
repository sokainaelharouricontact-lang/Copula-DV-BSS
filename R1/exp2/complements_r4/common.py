from __future__ import annotations
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
ORIGINAL = ROOT / 'article5_2/article5_2'
OUT = BASE / 'outputs'
PREFLIGHT = BASE / 'preflight'
sys.path.insert(0, str(ORIGINAL))
import numpy as np
import torch
torch.set_num_threads(1)

def utc():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def _default(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)

def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, default=_default, allow_nan=False)
    _atomic_new(path, lambda stream: stream.write((text+'\n').encode('utf-8')))

def _atomic_new(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(mode='wb', prefix=path.name+'.', suffix='.partial',
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def protocol():
    return read(BASE / 'protocol.json')

def implementation_hashes():
    files = list(BASE.glob('*.py')) + list(BASE.glob('*.json')) + list(BASE.glob('*.ps1'))
    files += list(BASE.glob('README.txt')) + list((ORIGINAL / 'methodes').glob('*.py'))
    return {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in sorted(files)}

def check_lock():
    lock = read(OUT / 'implementation_lock.json')
    current = implementation_hashes()
    if current != lock['files']:
        raise RuntimeError('SHA256 lock mismatch. No automatic relock is permitted.')
    return lock

def rng(seed, stream, column=0):
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream), int(column)]))

def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

def exclusive_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_new(path, lambda stream: np.savez_compressed(stream, **arrays))

import hashlib
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
ROOT = next(p for p in BASE.parents if (p / "R1").is_dir() and (p / "article5_2").is_dir())
REMAIN = ROOT / 'R1/remaining'
OUT = BASE / 'outputs'
STOP = BASE / 'STOP_AFTER_RUN'
FAILED = BASE / 'FAILED'
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

def utc():
    return datetime.now(timezone.utc).isoformat()

def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def cfg():
    return read(BASE / 'protocol.json')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()

def clean(x):
    if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    if hasattr(x,'tolist'): return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x): return None
    return x

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(clean(value),f,indent=2,ensure_ascii=False,allow_nan=False)

def status(value):
    OUT.mkdir(parents=True,exist_ok=True)
    tmp=OUT/'status.tmp'
    tmp.write_text(json.dumps(clean({'utc':utc(),**value}),indent=2),encoding='utf-8')
    tmp.replace(OUT/'status.json')

def verify_inputs():
    manifest=read(BASE/'inputs_manifest.json')
    bad=[p for p,h in manifest['files'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    if bad: raise RuntimeError('Protected input changed; no relock: '+repr(bad))
    return len(manifest['files'])

def verify_lock():
    lock=read(OUT/'validation.lock.json')
    if not lock.get('passed') or lock['manifest_sha256']!=sha(BASE/'inputs_manifest.json'):
        raise RuntimeError('Validation lock missing or incompatible')

def tasks():
    c=cfg()
    for ci,condition in enumerate(c['conditions']):
        for pair in c['pairs']:
            for seed in c['mix_seeds']:
                methods=c['methods']; offset=(ci+pair+seed)%len(methods)
                for method in methods[offset:]+methods[:offset]:
                    yield {'condition':condition,'pair':pair,'seed':seed,'method':method,'group':'test'}

def job_id(job):
    return f"{job['group']}_{job['condition']}_p{job['pair']:02d}_s{job['seed']:02d}_{job['method']}"

def originals():
    snapshot=ROOT/'R1/source_snapshot'
    sys.path.insert(0,str(snapshot))
    from experience_4 import benchmark_utils as helpers
    from methodes import copula_dv_method as dv, keziou_method as kz
    for module,rel in ((helpers,'experience_4/benchmark_utils.py'),(dv,'methodes/copula_dv_method.py'),(kz,'methodes/keziou_method.py')):
        if Path(module.__file__).resolve()!=(snapshot/rel).resolve():
            raise RuntimeError('Unexpected source import: '+str(module.__file__))
    return helpers,dv,kz

def environment():
    import torch
    import numpy,scipy,sklearn
    if sys.version_info[:2]!=(3,10): raise RuntimeError('Python 3.10 required')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if '2060' not in torch.cuda.get_device_name(0): raise RuntimeError('RTX2060 required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return {'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
            'numpy':numpy.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,
            'device':torch.cuda.get_device_name(0),'threads':1,'cpu':os.environ.get('PROCESSOR_IDENTIFIER','unknown')}

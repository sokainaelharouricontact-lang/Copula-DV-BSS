from pathlib import Path
import os
import sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source_snapshot'))
import hashlib,json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from experience_4.run_exp4_dimensionality import make_dependent_scenario_nd
from experience_4.benchmark_utils import evaluate_method,whiten_observations_np
from methodes import copula_dv_method as dv
from methodes import keziou_method as kz
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
OUT=ROOT/'outputs'
PROTOCOL=json.loads((ROOT/'protocol/phase2.json').read_text())

def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else str(a)),encoding='utf-8')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def data(D,seed):
    theta=.9/(D*(D-1)/2)
    result=make_dependent_scenario_nd(4000,D,seed,15.,theta)
    path=OUT/'datasets'/f'D{D}_seed{seed}.npz';path.parent.mkdir(exist_ok=True)
    if not path.exists():np.savez_compressed(path,**result,theta=theta)
    else:
        stored=np.load(path)
        for key in result:assert np.array_equal(stored[key],result[key])
    return result,theta,sha(path)

def metrics(Y,W,S,A):
    row=evaluate_method('temporary',Y,W,S,A);row.pop('Method')
    perm=np.array(row.pop('perm'),dtype=int)
    y=Y[:,perm]-Y[:,perm].mean(0);s=S-S.mean(0)
    alpha=np.sum(y*s,0)/np.maximum(np.sum(y*y,0),1e-30)
    err=s-y*alpha
    row['MSE_legacy']=row.pop('MSE')
    row['MSE_source_aligned']=float(np.mean(err**2))
    row['SNR_source_aligned_dB']=float(np.mean(10*np.log10(np.mean(s*s,0)/np.maximum(np.mean(err*err,0),1e-30))))
    row['sigma_min_W']=float(np.linalg.svd(W,compute_uv=False)[-1])
    row['condition_W']=float(np.linalg.cond(W))
    return row

def warm_cuda():
    if not torch.cuda.is_available():raise RuntimeError('Protocol requires CUDA; no silent CPU replacement')
    x=torch.randn(128,128,device='cuda');(x@x.T).sum().item()
    torch.cuda.synchronize()

def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize(device)

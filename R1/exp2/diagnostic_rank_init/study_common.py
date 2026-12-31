from __future__ import annotations
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, hashlib, tempfile, time
from pathlib import Path
from datetime import datetime, timezone
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
ORIGINAL = ROOT/'article5_2/article5_2'
OUT = BASE/'outputs'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ORIGINAL))
import numpy as np
import torch
torch.set_num_threads(1)
from scipy.special import ndtr
from scipy.stats import laplace, rankdata, kendalltau
from scipy.optimize import linear_sum_assignment
from methodes import copula_dv_method as dv
from methodes._copula_utils import sample_copula_np
from methodes.fastica_method import run_fastica
from methodes.jade_method import run_jade
CFG = json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))

def utc(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def default(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, Path): return str(v)
    raise TypeError(type(v).__name__)

def publish(p, writer):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists(): raise FileExistsError(p)
    with tempfile.NamedTemporaryFile('wb', dir=p.parent, prefix=p.name+'.', suffix='.partial', delete=False) as f:
        temporary=Path(f.name);writer(f);f.flush();os.fsync(f.fileno())
    os.link(temporary,p);temporary.unlink()

def write(p, obj):
    payload=(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=default)+'\n').encode('utf-8')
    publish(p, lambda f:f.write(payload))
def save_npz(p, **arrays): publish(p, lambda f:np.savez_compressed(f,**arrays))
def load_npz(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def sync(): torch.cuda.synchronize()
def rng(seed, stream): return np.random.default_rng(np.random.SeedSequence([seed,stream]))
def normalize(b): return b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-15)
def canonical(b):
    b=normalize(b)
    options=[sign*b[list(perm)] for sign in (1,-1) for perm in ((0,1),(1,0))]
    return max(options,key=lambda v:tuple(v.ravel()))
def ranks(x): return rankdata(x,axis=0)/(len(x)+1)
def fgm(n, seed, stream): return sample_copula_np(n,2,'fgm',.9,rng=rng(seed,stream))[0]

def fingerprints():
    files=list(BASE.glob('*.py'))+list(BASE.glob('*.json'))+list(BASE.glob('*.txt'))+list(BASE.glob('*.ps1'))
    files+=list((ORIGINAL/'methodes').glob('*.py'))
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(files)}

def check_previous():
    path=ROOT/'R1/exp2/complements_r4/outputs/implementation_lock.json'
    for rel,digest in read(path)['files'].items():
        if sha(ROOT/rel)!=digest:raise RuntimeError('Previous study lock mismatch: '+rel)
    path=ROOT/'R1/exp1/outputs/protocol_lock.json'
    lock=read(path)
    for key in ('files','code_fingerprints','fingerprints'):
        if key in lock and isinstance(lock[key],dict):
            for rel,digest in lock[key].items():
                if isinstance(digest,str) and len(digest)==64 and (ROOT/rel).is_file():
                    if sha(ROOT/rel)!=digest:raise RuntimeError('Exp1 lock mismatch: '+rel)
    return True

def verify():
    check_previous()
    if read(OUT/'lock.json')['files']!=fingerprints():raise RuntimeError('Diagnostic SHA256 mismatch; no relock.')

def environment():
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Python 3.10 required')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    name=torch.cuda.get_device_name(0)
    if 'RTX 2060' not in name:raise RuntimeError('Unexpected GPU: '+name)
    return dict(python=sys.version,torch=torch.__version__,gpu=name,executable=sys.executable)

_quantile_cache=None
def tanh_table():
    global _quantile_cache
    if _quantile_cache is None:
        v=np.linspace(-8,8,32001)
        phase=2*np.pi*np.arange(512)/512
        h=np.concatenate([ndtr((part[:,None]-.4*np.sin(phase)[None,:])/.8).mean(axis=1) for part in np.array_split(v,64)])
        keep=np.r_[True,np.diff(h)>0]
        _quantile_cache=(v[keep],h[keep])
    return _quantile_cache

def quantile(u):
    u=np.clip(u,1e-12,1-1e-12);v,h=tanh_table()
    return np.column_stack((laplace.ppf(u[:,0]),np.tanh(np.interp(u[:,1],h,v))))

def paired_sources(n,seed,stream):
    u=fgm(n,seed,stream)
    g=rng(seed,stream+100)
    base=np.column_stack((g.laplace(size=n),np.tanh(.8*g.normal(size=n)+.4*np.sin(g.uniform(0,2*np.pi,n)))))
    order=np.argsort(np.argsort(u,axis=0,kind='stable'),axis=0,kind='stable')
    rm=np.take_along_axis(np.sort(base,axis=0),order,axis=0)
    return {'rank':rm,'quantile':quantile(u)}

def mixing(seed):
    g=rng(seed,10)
    for _ in range(10000):
        a=g.normal(size=(2,2))
        if np.linalg.cond(a)<=15:return a
    raise RuntimeError('No eligible mixing matrix')

def orient(b,x):
    b=normalize(np.asarray(b).copy())
    if b[0,np.argmax(abs(b[0]))]<0:b[0]*=-1
    if kendalltau(*(x@b.T).T).statistic<0:b[1]*=-1
    return b

def build_data(seed):
    d={'A':mixing(seed)}
    for split,n,stream in [('train',CFG['n_train'],20),('test',CFG['n_test'],21),
                           ('dfit',CFG['n_diagnostic_fit'],22),('dtest',CFG['n_diagnostic_test'],23)]:
        pair=paired_sources(n,seed,stream)
        for arm,s in pair.items():d[f'S_{arm}_{split}']=s
    pooled=np.concatenate([d[f'S_{arm}_train']@d['A'].T for arm in CFG['generators']])
    center=pooled.mean(axis=0);centered=pooled-center
    eig,vec=np.linalg.eigh(centered.T@centered/len(centered))
    if eig.min()<=0:raise FloatingPointError('Singular pooled training covariance')
    p=(vec/np.sqrt(eig))@vec.T
    d.update(center=center,P=p,B_true=normalize(np.linalg.inv(p@d['A'])))
    for arm in CFG['generators']:
        for split in ('train','test','dfit','dtest'):
            d[f'X_{arm}_{split}']=(d[f'S_{arm}_{split}']@d['A'].T-center)@p.T
    pooled_x=centered@p.T
    d['B0_identity']=np.eye(2)
    d['B0_fastica']=orient(run_fastica(pooled_x,random_state=seed,max_iter=2000,tol=1e-4)['W'],pooled_x)
    d['B0_jade']=orient(run_jade(pooled_x)['W'],pooled_x)
    g=rng(seed,50)
    for _ in range(10000):
        angle=g.uniform(-np.pi,np.pi,2);b=np.column_stack((np.cos(angle),np.sin(angle)))
        if np.linalg.cond(b)<=15:break
    else:raise RuntimeError('No eligible random initializer')
    d['B0_random']=b
    angle=np.arctan2(d['B_true'][:,1],d['B_true'][:,0])+np.deg2rad(5)*rng(seed,51).choice([-1,1],2)
    d['B0_near_true']=np.column_stack((np.cos(angle),np.sin(angle)))
    for arm in CFG['generators']:
        x=d[f'X_{arm}_train']
        d[f'B_fastica_{arm}']=orient(run_fastica(x,random_state=seed,max_iter=2000,tol=1e-4)['W'],x)
        d[f'B_jade_{arm}']=orient(run_jade(x)['W'],x)
    return d

def dataset(seed):
    path=OUT/'data'/f'{seed}.npz'
    if not path.exists():save_npz(path,**build_data(seed))
    return load_npz(path)

def metrics(b,d,arm,split='test'):
    s=d[f'S_{arm}_{split}'];y=d[f'X_{arm}_{split}']@b.T
    s=s-s.mean(axis=0);y=y-y.mean(axis=0)
    corr=s.T@y/(np.linalg.norm(s,axis=0)[:,None]*np.maximum(np.linalg.norm(y,axis=0)[None,:],1e-300))
    _,cols=linear_sum_assignment(-abs(corr));yy=y[:,cols]
    alpha=(s*yy).sum(axis=0)/np.maximum((s*s).sum(axis=0),1e-300)
    snr=10*np.log10((((alpha*s)**2).mean(axis=0)+1e-14)/(((yy-alpha*s)**2).mean(axis=0)+1e-14))
    w=b@d['P'];gain=abs(w@d['A'])
    amari=((gain/np.maximum(gain.max(axis=0,keepdims=True),1e-300)).sum()+
           (gain/np.maximum(gain.max(axis=1,keepdims=True),1e-300)).sum()-4)/4
    bt=d['B_true'];bn=normalize(b)
    distance=min(np.linalg.norm(bn[list(perm)]*np.array(signs)[:,None]-bt)/np.sqrt(2)
                 for perm in [(0,1),(1,0)] for signs in [(1,1),(1,-1),(-1,1),(-1,-1)])
    singular=np.linalg.svd(b,compute_uv=False)
    return dict(SNR_dB=float(snr.mean()),SNR_per_source=snr.tolist(),Amari=float(amari),
                cond_B=float(np.linalg.cond(b)),sigma_min_B=float(singular[-1]),
                cond_W_raw=float(np.linalg.cond(w)),distance_B_aligned=float(distance))

def copula_diagnostics(y):
    u=ranks(y);out={}
    for bins in (10,20):
        edges=np.linspace(0,1,bins+1);lo=edges[:-1];hi=edges[1:]
        delta=(hi-hi**2)-(lo-lo**2)
        q=np.full((bins,bins),1/bins**2)+.9*delta[:,None]*delta[None,:]
        count=np.histogram2d(u[:,0],u[:,1],bins=[edges,edges])[0];prob=count/len(u);mask=prob>0
        out[f'KL_grid{bins}']=float((prob[mask]*np.log(prob[mask]/q[mask])).sum())
    axis=np.arange(1,20)/20;aa,bb=np.meshgrid(axis,axis,indexing='ij')
    grid=np.column_stack((aa.ravel(),bb.ravel()))
    empirical=(count.cumsum(axis=0).cumsum(axis=1)[:-1,:-1]/len(u)).ravel()
    exact=grid[:,0]*grid[:,1]*(1+.9*(1-grid[:,0])*(1-grid[:,1]))
    out['CDF_RMSE']=float(np.sqrt(np.mean((empirical-exact)**2)))
    return out

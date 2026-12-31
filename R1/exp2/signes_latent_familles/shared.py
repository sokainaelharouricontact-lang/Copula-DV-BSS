import os, sys, time, json, ast, inspect, itertools
from pathlib import Path
from datetime import datetime, timezone
os.environ['PYTHONDONTWRITEBYTECODE']='1'; sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
BASE=Path(__file__).resolve().parent; ROOT=BASE.parents[2]; OUT=BASE/'outputs'
LEGACY=BASE.parent/'complements_r4'
sys.path.insert(0,str(LEGACY))
import common as lc
import data as ld
import references as ref
import methods as lm
from evaluate import evaluate
sys.path.insert(0,str(BASE.parent/'diagnostic_rank_init'))
import study_common as diag
np,torch=lc.np,lc.torch
torch.backends.cuda.matmul.allow_tf32=False
read,write,save_npz,sha,utc,rng=lc.read,lc.write_new,lc.exclusive_npz,lc.sha,lc.utc,lc.rng
CFG=read(BASE/'protocol.json')
def stamp(): return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
def load_npz(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}
def relative(path):return str(Path(path).relative_to(ROOT)).replace('\\','/')
def protected():
    paths=[LEGACY/'outputs/implementation_lock.json',ROOT/'R1/exp1/outputs/protocol_lock.json']
    for name in ('diagnostic_rank_init','origine_snr_signes_multistart','selection_signes_validation'):
        paths.append(BASE.parent/name/'outputs/lock.json')
    paths += [BASE.parent/'diagnostic_rank_init/value_space/outputs/lock.json',BASE.parent/'origine_snr_signes_multistart/reproduction/outputs/lock.json']
    for path in paths:
        lock=read(path)
        for rel,h in lock.get('files',lock.get('code_sha256',{})).items():
            if sha(ROOT/rel)!=h:raise RuntimeError('Protected SHA mismatch: '+rel)
def fingerprints():
    paths=[p for p in BASE.iterdir() if p.suffix in ('.py','.json','.txt','.ps1')]
    return {relative(p):sha(p) for p in sorted(paths)}
def verify():
    protected()
    lock=read(OUT/'lock.json')
    if lock['files']!=fingerprints():raise RuntimeError('Study lock mismatch; no relock')
    for rel,h in lock['inputs'].items():
        if sha(ROOT/rel)!=h:raise RuntimeError('Saved input changed: '+rel)
def environment():
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Python 3.10 required')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    name=torch.cuda.get_device_name(0)
    if 'RTX 2060' not in name:raise RuntimeError(name)
    return dict(python=sys.version,executable=sys.executable,torch=torch.__version__,gpu=name)
def latent_paths(seed):
    stem=f'factor/D2/seed{seed}'
    return LEGACY/'outputs/data'/stem/'data.npz',LEGACY/'outputs/calibration'/stem/'nominal'
def historical(seed,method):return LEGACY/'outputs/results/factor/D2'/f'seed{seed}'/'nominal'/(method+'.json')
def input_hashes():
    files=[]
    for seed in CFG['latent_seeds']:
        data,cal=latent_paths(seed);files += [data,cal/'reference.json',cal/'calibration.npz']
        files += [historical(seed,m) for m in ('DV_param','DV_beta','FastICA','JADE','DVICA8000','Keziou_param120')]
    return {relative(p):sha(p) for p in files}
def target_for_latent(seed,kind):
    _,folder=latent_paths(seed);cal=read(folder/'reference.json')
    if kind=='beta':target=ref.Target('beta',0.,2,load_npz(folder/'calibration.npz')['ranks']);cost=cal['seconds_beta']
    else:target=ref.Target(cal['selected']['family'],cal['selected']['parameter'],2);cost=cal['seconds_parametric']
    return target,cost
def family_target(family):
    from scipy.optimize import brentq
    from methodes._copula_utils import amh_kendall_tau
    tau=CFG['family_kendall_tau']
    params={'fgm':.9,'gaussian':float(np.sin(np.pi*tau/2)),'student_t4':float(np.sin(np.pi*tau/2)),'clayton':2*tau/(1-tau),'gumbel':1/(1-tau)}
    if family=='amh':params[family]=brentq(lambda v:amh_kendall_tau(v)-tau,.001,.999)
    return ref.Target(family,params[family],2)
def cases():
    for seed in CFG['latent_seeds']:
        for kind in ('parametric','beta'):
            yield dict(block='latent',group=kind,seed=seed,id=f'latent/{kind}/{seed}')
    for family in CFG['families']:
        for rep in range(CFG['repetitions']):
            seed=CFG['family_seed_base']+rep
            yield dict(block='families',group=family,seed=seed,id=f'families/{family}/{seed}')
def case_target(case):
    return target_for_latent(case['seed'],case['group']) if case['block']=='latent' else (family_target(case['group']),0.)
def candidate_specs(target):
    out=[]
    for init in CFG['initializers']:
        for order,perm in enumerate(((0,1),(1,0)) if target.family=='beta' else ((0,1),)):
            for k,signs in enumerate(CFG['signs'][target.family]):
                out.append(dict(name=f'{init}_p{order}_s{k}',initializer=init,permutation=perm,order=order,signs=signs))
    return out
def fit_path(case,name):return OUT/'cases'/case['id']/'fits'/(name+'.json')
def fit_dv(x,b0,target,seed,epochs=800):
    started=time.perf_counter();module=lm.private_module('copula_dv_method')
    tree=ast.parse(inspect.getsource(module.run_copula_dv));hits=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='B':
            expected='nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device_t))'
            if ast.dump(node.value)!=ast.dump(ast.parse(expected,mode='eval').body):raise AssertionError('Original initialization changed')
            node.value=ast.parse('nn.Parameter(torch.tensor(_study_initial_B, dtype=torch.float32, device=device_t))',mode='eval').body;hits+=1
    if hits!=1:raise AssertionError(f'Expected one initializer, found {hits}')
    module.__dict__['_study_initial_B']=np.asarray(b0,dtype=float).copy()
    exec(compile(ast.fix_missing_locations(tree),'<private original DV: initializer only>','exec'),module.__dict__)
    def negative(y,d,family,param,generator):
        u=torch.tensor(target.sample(len(y),generator),dtype=torch.float32,device=y.device)
        z=torch.empty_like(y)
        for j in range(d):z[:,j]=torch.sort(y[:,j]).values[torch.argsort(torch.argsort(u[:,j]))]
        return z
    module.build_negative_sample_copula=negative
    r=module.run_copula_dv(x,S_np=None,device='cuda',num_epochs=epochs,hidden_dim=128,batch_size=1024,lr=.001,
        torch_seed=seed,copula_seed=seed+100000,copula_family='gaussian',copula_param=0.,return_best=False)
    lc.sync()
    if r['meta']['has_reference_sources'] or r['mean_snr_hist']:raise AssertionError('Source leakage')
    if not np.isfinite(r['W']).all() or not np.isfinite(r['loss_hist']).all():raise FloatingPointError('Nonfinite training')
    return dict(B=np.asarray(r['W'],dtype=float),loss=np.asarray(r['loss_hist']),seconds=time.perf_counter()-started)

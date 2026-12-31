import os, sys, json, time, hashlib, traceback, ctypes, csv
from pathlib import Path
from datetime import datetime, timezone
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
BASE = Path(__file__).resolve().parent
R1 = BASE.parents[1]
CAMPAIGN = BASE.parent/'dependance_forte_q3'
OUT = BASE/'outputs'
sys.path.insert(0, str(CAMPAIGN))
import study
er = study.env()
import numpy as np
import torch
from scipy import stats
from methodes import keziou_method as kz
import densites_copules as densities
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False

SETTINGS = [
    dict(name='historical',cdf='survival',lr=1.,power=.8,h=1.,H=1.),
    dict(name='paper_step',cdf='survival',lr=.1,power=0.,h=1.,H=1.),
    dict(name='forward_01',cdf='forward',lr=.1,power=0.,h=1.,H=1.),
    dict(name='forward_decay',cdf='forward',lr=.1,power=.8,h=1.,H=1.),
    dict(name='forward_003',cdf='forward',lr=.03,power=0.,h=1.,H=1.),
    dict(name='forward_hhalf',cdf='forward',lr=.1,power=0.,h=.5,H=1.),
    dict(name='forward_Hhalf',cdf='forward',lr=.1,power=0.,h=1.,H=.5),
]
PLAN = dict(
    purpose='Exploratory Keziou audit, not a replacement for the frozen campaign',
    dimensions=[2,5],families=['clayton','gumbel','student_t4'],tau=.55,N=4000,
    development_seeds=[221200701],confirmation_seeds=[221200711,221200712,221200713],
    development_updates=30,confirmation_updates=60,settings=SETTINGS,
    initialization='identity',preprocessing='historical observation standardization',
    selection='Minimize mean final Amari over six development cells among the five forward-CDF settings; ties by mean SNR then name. One common setting, frozen before confirmation. Development source scores are used for tuning; confirmation scores are not.',
    cdf='Increasing CDF is chosen for consistency with the forward generating reference, not from recovery scores. Survival and paper-step controls remain separate.',
    checkpoint='Fixed final iteration, no source-based stopping or checkpoint selection',
    confirmation='Historical and selected setting, paired on three fresh seeds per cell; descriptive pilot, no population superiority claim',
    preservation='All campaign code, original methods, manuscript and campaign result files hashed before/after',
    stop='STOP_AFTER_RUN in this directory stops after a completed fit; no retries or deletions',
)

def utc(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_new(p, value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item() if hasattr(a,'item') else str(a))
def sync(): torch.cuda.synchronize()

def protected():
    files=[R1/f for f in read(CAMPAIGN/'outputs/lock.json')['files']]
    files += list((CAMPAIGN/'outputs/e1_copula_dv').rglob('*'))
    files += list((CAMPAIGN/'outputs/e2_keziou').rglob('*'))
    files += list((R1/'source_snapshot/methodes').rglob('*.py'))
    files += list((R1.parent/'article5_2/article5_2/methodes').rglob('*.py'))
    for name in ('DV_ICA_clean.tex','DV_ICA_clean.pdf','Supplementary_material.tex','Supplementary_material.pdf'):
        files.append(R1/'SOUMISSION_R1'/name)
    return {str(p.relative_to(R1.parent)).replace('\\','/'):sha(p) for p in sorted(set(files)) if p.is_file()}

def verify():
    study.check_lock()
    old=read(OUT/'protected_before.json')['files']; now=protected()
    changed=[p for p,h in old.items() if now.get(p)!=h]
    if changed: raise RuntimeError('Protected files changed: '+str(changed))
    if read(BASE/'protocol.json')!=PLAN: raise RuntimeError('Protocol differs')
    if sha(__file__)!=read(OUT/'code_lock.json')['audit.py']: raise RuntimeError('Audit source differs')
    return len(old)

def reference_log(u,family,param):
    a=np.clip(u.detach().cpu().numpy(),1e-8,1-1e-8)
    return np.maximum(np.nan_to_num(densities.logpdf(family,a,param),nan=study.LOG_EPS,neginf=study.LOG_EPS),study.LOG_EPS)

def components(y,x,h,H,family,param,cdf):
    u=kz._marginal_cdf_t(y,h)
    df=kz._dFhat_dB_t(y,x,h)
    if cdf=='forward': u=1-u;df=-df
    density=kz._copula_density_t(u,H).clamp_min(kz.EPS)
    dc=kz._grad_copula_t(u,H,df)
    entropy=(dc/density[:,None,None]).mean(0)
    ref=(study.reference_score(u,family,param)[:,:,None]*df).mean(0)
    value=float(density.log().mean())-float(reference_log(u,family,param).mean())
    return entropy-ref,dict(objective=value,gradient_entropy_norm=float(entropy.norm()),
        gradient_reference_norm=float(ref.norm()),u_min=float(u.min()),u_max=float(u.max()),
        density_floor_count=int((density<=kz.EPS).sum()))

def bandwidths(y,cfg):
    h=kz._bandwidth_marginal_t(y)*cfg['h']
    u=kz._marginal_cdf_t(y,h)
    return h,kz._bandwidth_copula_t(u)*cfg['H']

def objective_fixed(b,x,h,H,family,param,cdf):
    u=kz._marginal_cdf_t(x@b.T,h)
    if cdf=='forward':u=1-u
    return float(kz._copula_density_t(u,H).clamp_min(kz.EPS).log().mean())-float(reference_log(u,family,param).mean())

def audit():
    if not (BASE/'protocol.json').exists():write_new(BASE/'protocol.json',PLAN)
    if not (OUT/'protected_before.json').exists():write_new(OUT/'protected_before.json',dict(utc=utc(),files=protected()))
    if not (OUT/'code_lock.json').exists():write_new(OUT/'code_lock.json',{'audit.py':sha(__file__)})
    verify()
    checks=[]
    with torch.no_grad():
        for d in PLAN['dimensions']:
            for family in PLAN['families']:
                sc,param=study.make_case(family,.55,d,221200700)
                x=torch.as_tensor(sc['X_np'][:96],dtype=torch.float64)
                x=kz._centreduit_t(x);b=torch.eye(d,dtype=x.dtype)
                h,H=bandwidths(x,SETTINGS[0])
                native,_=components(x,x,h,H,family,param,'survival')
                original=study.gradient_ext(x,x,h,H,family,param)
                rec=dict(D=d,family=family,numerical_sample_size=96,
                    native_vs_campaign_gradient_max_abs=float((native-original).abs().max()))
                for cdf in ['survival','forward']:
                    grad,_=components(x,x,h,H,family,param,cdf)
                    errors=[]
                    for eps in [1e-5,1e-6]:
                        fd=torch.zeros_like(b)
                        for i in range(d):
                            for j in range(d):
                                bp=b.clone();bm=b.clone();bp[i,j]+=eps;bm[i,j]-=eps
                                fd[i,j]=(objective_fixed(bp,x,h,H,family,param,cdf)-objective_fixed(bm,x,h,H,family,param,cdf))/(2*eps)
                        errors.append(float((fd-grad).norm()/grad.norm().clamp_min(1e-12)))
                    rec[cdf+'_frozen_bandwidth_fd_relative_errors']=errors
                    if max(errors)>2e-3:raise RuntimeError('Gradient finite-difference audit failed: '+str(rec))
                v=objective_fixed(b,x,h,H,family,param,'survival')
                reflected=objective_fixed(-b,x,h,H,family,param,'forward')
                rec['global_reflection_objective_abs_error']=abs(v-reflected)
                rec['native_vs_forward_objective_difference_at_identity']=v-objective_fixed(b,x,h,H,family,param,'forward')
                if abs(v-reflected)>1e-8:raise RuntimeError('Reflection identity failed')
                checks.append(rec);print('AUDIT',d,family,rec,flush=True)
    write_new(OUT/'mathematical_checks.json',dict(utc=utc(),checks=checks,
        scope='Frozen marginal and copula bandwidths. This does not certify the total derivative of a bandwidth-recomputed objective, statistical consistency, or convergence.',
        prior_audit='R1/gumbel_comparators/outputs/keziou_audit_summary.json'))
    print('FUNCTIONAL AUDIT PASSED',flush=True)

def fit(x_np,family,param,cfg,updates):
    sync();start=time.perf_counter()
    xraw=torch.as_tensor(x_np,dtype=torch.float64,device='cuda')
    scale=xraw.std(0,unbiased=False).clamp_min(1e-8)
    x=kz._centreduit_t(xraw);d=x.shape[1];b=torch.eye(d,dtype=x.dtype,device=x.device)
    states=[(b/scale[None,:]).cpu().numpy()];trace=[]
    with torch.no_grad():
        for k in range(updates):
            y=x@b.T;h,H=bandwidths(y,cfg)
            grad,diagnostic=components(y,x,h,H,family,param,cfg['cdf'])
            step=cfg['lr']/(k+1)**cfg['power']
            rec=dict(iteration=k,step=step,gradient_norm=float(grad.norm()),
                condition_B=float(torch.linalg.cond(b)),**diagnostic)
            b=b-step*grad
            if not bool(torch.isfinite(b).all()):raise FloatingPointError('Non-finite separator')
            sync();rec['elapsed_seconds']=time.perf_counter()-start
            states.append((b/scale[None,:]).cpu().numpy());trace.append(rec)
        y=x@b.T;h,H=bandwidths(y,cfg)
        value=objective_fixed(b,x,h,H,family,param,cfg['cdf'])
        trace.append(dict(iteration=updates,objective=value,condition_B=float(torch.linalg.cond(b)),elapsed_seconds=time.perf_counter()-start))
    sync()
    return np.stack(states),trace,time.perf_counter()-start

def evaluate_diagnostic(sc,states,family,param,cfg):
    scores=[study.score(er,sc,w) for w in states]
    x=torch.as_tensor(sc['X_np'],device='cuda',dtype=torch.float64)
    x=kz._centreduit_t(x)
    true_w=np.linalg.inv(sc['A_eff_np'])
    btrue=torch.as_tensor(true_w,device='cuda',dtype=torch.float64)
    diagnostic={}
    with torch.no_grad():
        for label,b in [('true_separator',btrue),('negative_true_separator',-btrue),('initial',torch.eye(x.shape[1],device='cuda',dtype=x.dtype)),('final',torch.as_tensor(states[-1],device='cuda',dtype=x.dtype))]:
            h,H=bandwidths(x@b.T,cfg)
            diagnostic[label]=objective_fixed(b,x,h,H,family,param,cfg['cdf'])
    return scores,diagnostic

def run(stage):
    verify()
    if 'RTX 2060' not in torch.cuda.get_device_name(0):raise RuntimeError('Unexpected GPU')
    if not (OUT/'mathematical_checks.json').exists():raise RuntimeError('Run audit first')
    if stage=='development':settings=SETTINGS;seeds=PLAN['development_seeds'];updates=PLAN['development_updates']
    elif stage=='confirmation':
        selection=read(OUT/'selection_frozen.json')
        settings=[SETTINGS[0],selection['setting']];seeds=PLAN['confirmation_seeds'];updates=PLAN['confirmation_updates']
    else:raise ValueError(stage)
    torch.zeros(128,device='cuda').sin();sync()
    done=0;total=len(PLAN['dimensions'])*len(PLAN['families'])*len(seeds)*len(settings)
    start=time.perf_counter()
    for seed in seeds:
        for d in PLAN['dimensions']:
            for family in PLAN['families']:
                sc,param=study.make_case(family,PLAN['tau'],d,seed)
                densities.logpdf(family,np.full((2,d),.5),param)
                for cfg in settings:
                    done+=1;name=f'D{d}_{family}_seed{seed}_{cfg["name"]}'
                    target=OUT/stage/(name+'.json')
                    if target.exists():continue
                    if (BASE/'STOP_AFTER_RUN').exists():print('STOP_AFTER_RUN: clean stop',flush=True);return
                    print(utc(),stage,done,'/',total,name,'START',flush=True)
                    try:
                        torch.cuda.empty_cache()
                        states,trace,seconds=fit(sc['X_np'],family,param,cfg,updates)
                        diagnostic_start=time.perf_counter()
                        scores,objective_diagnostic=evaluate_diagnostic(sc,states,family,param,cfg)
                        diagnostic_seconds=time.perf_counter()-diagnostic_start
                        result=dict(utc=utc(),stage=stage,D=d,family=family,tau=PLAN['tau'],seed=seed,param=param,
                            setting=cfg,updates=updates,fit_seconds=seconds,postfit_diagnostic_seconds=diagnostic_seconds,
                            final=scores[-1],initial=scores[0],scores_every_update=scores,trace=trace,
                            oracle_objectives_diagnostic_only=objective_diagnostic)
                        target.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(target.with_suffix('.npz'),states=states)
                        write_new(target,result)
                        print(utc(),stage,done,'/',total,name,'DONE SNR',round(scores[-1]['SNR_dB'],3),'Amari',round(scores[-1]['Amari'],5),'seconds',round(seconds,2),'total_elapsed',round(time.perf_counter()-start,1),flush=True)
                    except Exception:
                        write_new(OUT/'errors'/(name+'.json'),dict(utc=utc(),traceback=traceback.format_exc()))
                        (BASE/'STOP_AFTER_RUN').touch();raise
    write_new(OUT/(stage+'_completed.json'),dict(utc=utc(),wall_seconds=time.perf_counter()-start,protected_files_verified=verify()))

def select():
    verify()
    rows=[read(p) for p in (OUT/'development').glob('*.json')]
    if len(rows)!=42:raise RuntimeError(f'Development incomplete: {len(rows)}/42')
    summary=[]
    for cfg in SETTINGS:
        r=[x for x in rows if x['setting']['name']==cfg['name']]
        summary.append(dict(setting=cfg,mean_Amari=float(np.mean([x['final']['Amari'] for x in r])),
            mean_SNR=float(np.mean([x['final']['SNR_dB'] for x in r])),cases=len(r)))
    eligible=[r for r in summary if r['setting']['cdf']=='forward']
    selected=min(eligible,key=lambda r:(r['mean_Amari'],-r['mean_SNR'],r['setting']['name']))
    write_new(OUT/'selection_frozen.json',dict(utc=utc(),**selected,all_settings=summary,
        development_hashes={p.name:sha(p) for p in (OUT/'development').glob('*.json')},
        confirmation_has_not_started=not list((OUT/'confirmation').glob('*.json'))))
    print('FROZEN SELECTION',json.dumps(selected),flush=True)

def final_audit():
    write_new(OUT/'integrity_final.json',dict(utc=utc(),protected_files_verified=verify(),
        originals_modified=False,existing_results_replaced=False))

def main():
    command=sys.argv[1]
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if command=='audit':audit()
        elif command in ('development','confirmation'):run(command)
        elif command=='select':select()
        elif command=='integrity':final_audit()
        else:raise ValueError(command)
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':main()

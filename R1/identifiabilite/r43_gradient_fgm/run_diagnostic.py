import os,sys
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,json,csv,hashlib,time,math,importlib.util
from datetime import datetime,timezone
import numpy as np
import torch
from scipy.special import roots_legendre
from scipy.stats import qmc,t
torch.set_num_threads(1)
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2];DT=torch.float64
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def csvsave(p,rows):
    if not rows:return
    with p.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
spec=importlib.util.spec_from_file_location('population',BASE.parent/'population/diagnostic_population.py')
pop=importlib.util.module_from_spec(spec);spec.loader.exec_module(pop)
INPUTS={}
def track(p):INPUTS[str(p.relative_to(ROOT))]=sha(p);return p
def npz(p):
    track(p)
    with np.load(p) as z:return {k:z[k] for k in z.files}
def norm(b):return b/np.linalg.norm(b,axis=1,keepdims=True)
def canonical(b):
    b=norm(b);return max([s*b[list(p)] for s in (1,-1) for p in ((0,1),(1,0))],key=lambda a:tuple(a.ravel()))
def matrix(a):return np.column_stack((np.cos(a),np.sin(a)))
def uniforms(n,seed,sobol=False):
    x=qmc.Sobol(2,scramble=True,seed=seed).random_base2(int(np.log2(n))) if sobol else np.random.default_rng(seed).random((n,2))
    u,w=x.T;a=.9*(1-2*u);v=2*w/(1+a+np.sqrt((1+a)**2-4*a*w));return np.column_stack((u,v))
def sources(law,u):return np.column_stack((pop.laplace_ppf(u[:,0]),law.ppf(u[:,1])))
class Net(torch.nn.Module):
    def __init__(self,weights):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(2,128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,1))
        self.load_state_dict({k:torch.tensor(v) for k,v in weights.items()});self.double().eval()
        for p in self.parameters():p.requires_grad_(False)
    def forward(self,y):return self.net(y).ravel()
def contexts(seed):
    old=ROOT/'R1/exp2/diagnostic_rank_init';d=npz(old/'outputs/data'/f'{seed}.npz')
    recpath=old/'outputs/fits'/str(seed)/'quantile/identity/result.json';rec=read(track(recpath));sp=recpath.parent/rec['state_file']
    assert sha(sp)==rec['state_sha256'];state=npz(sp)
    L=d['P']@d['A'];mu=d['P']@d['center']
    for name,key in [('true','B_true'),('FastICA','B_fastica_quantile')]:
        p=old/'value_space/outputs/results'/f'{seed}_quantile_{name}_native_0.json';r=read(track(p));sp=p.with_suffix('.npz');assert sha(sp)==r['state_sha256'];z=npz(sp)
        yield name,canonical(d[key]),L,mu,Net({k[8:]:v for k,v in z.items() if k.startswith('critic__')})
    for epoch in (400,800):
        i=list(state['steps']).index(epoch)
        yield 'trajectory_'+str(epoch),norm(state['B_history'][i].astype(float)),L,mu,Net({k[8:]:v[i] for k,v in state.items() if k.startswith('critic__')})
class Reference:
    def __init__(self,law,L,mu,angles,order,points):
        self.law=law;self.L=L;self.mu=mu;self.angles=angles;self.order=order;self.points=points;self.tables=[]
        x,w=roots_legendre(order);self.nodes=(x+1)/2;self.weights=w/2
        self.mean_y=float(np.sum(self.weights*law.ppf(self.nodes)))
        self.ky=float(np.sum(self.weights*law.ppf(self.nodes)*(1-2*self.nodes)))
        for angle in angles:
            row=np.array([np.cos(angle),np.sin(angle)]);a,b=row@L
            if min(abs(a),abs(b))<1e-11:self.tables.append(None);continue
            extent=24*abs(a)+abs(b);z=np.linspace(-extent,extent,points)
            F,f,v=self.marginal(z,angle)
            keep=np.r_[True,np.diff(F)>0]
            self.tables.append((F[keep],z[keep],v[keep]))
    def marginal(self,z,angle):
        row=np.array([np.cos(angle),np.sin(angle)]);dr=np.array([-np.sin(angle),np.cos(angle)])
        a,b=row@self.L;ap,bp=dr@self.L;z=np.asarray(z)
        if abs(b)<1e-11:
            x=z/a;F=pop.laplace_cdf(x);f=pop.laplace_pdf(x)/abs(a)
            velocity=ap*x+bp*(self.mean_y+.9*(1-2*pop.laplace_cdf(x))*self.ky)
            return (F if a>0 else 1-F),f,velocity
        if abs(a)<1e-11:
            y=z/b;F=self.law.cdf(y);f=self.law.pdf(y)/abs(b)
            return (F if b>0 else 1-F),f,ap*(-.75)*.9*(1-2*F)+bp*y
        Fs=[];fs=[];vs=[]
        for zz in np.array_split(z,max(1,math.ceil(len(z)/256))):
            split=self.law.cdf(zz/b);fc=np.zeros(len(zz));pc=fc.copy();vc=fc.copy()
            for lower,width in ((0*split,split),(split,1-split)):
                u=lower[:,None]+width[:,None]*self.nodes;y=self.law.ppf(u);x=(zz[:,None]-b*y)/a;Fx=pop.laplace_cdf(x)
                cond=Fx+.9*Fx*(1-Fx)*(1-2*u)
                dens=pop.laplace_pdf(x)*(1+.9*(1-2*Fx)*(1-2*u))/abs(a)
                fc+=width*((cond if a>0 else 1-cond)@self.weights);pc+=width*(dens@self.weights)
                vc+=width*((dens*(ap*x+bp*y))@self.weights)
            Fs.append(fc);fs.append(pc);vs.append(vc/np.maximum(pc,1e-300))
        return np.concatenate(Fs),np.concatenate(fs),np.concatenate(vs)
    def get(self,u):
        z=np.empty_like(u);v=np.empty_like(u)
        for j,angle in enumerate(self.angles):
            row=np.array([np.cos(angle),np.sin(angle)]);dr=np.array([-np.sin(angle),np.cos(angle)]);a,b=row@self.L
            if self.tables[j] is None:
                coefficient=a if abs(b)<1e-11 else b;p=u[:,j] if coefficient>0 else 1-u[:,j]
                zz=coefficient*(pop.laplace_ppf(p) if abs(b)<1e-11 else self.law.ppf(p));_,_,vv=self.marginal(zz,angle)
            else:
                F,Z,V=self.tables[j];zz=np.interp(u[:,j],F,Z);vv=np.interp(u[:,j],F,V)
            z[:,j]=zz-row@self.mu;v[:,j]=vv-dr@self.mu
        return z,v
def objective(net,a,x,u,mode,ref=None):
    B=torch.stack((torch.cos(a),torch.sin(a)),dim=1);positive=x@B.T
    if mode=='shared_rank':
        ranks=torch.argsort(torch.argsort(torch.tensor(u,dtype=DT),dim=0),dim=0)
        negative=torch.gather(torch.sort(positive,dim=0).values,0,ranks)
    else:
        q,v=ref;negative=torch.tensor(q,dtype=DT)+(a-a.detach())*torch.tensor(v,dtype=DT)
    tp=net(positive);tq=net(negative);clip=float(((tp.abs()>8).sum()+(tq.abs()>8).sum()).detach())/(2*len(x))
    value=tp.clamp(-8,8).mean()-torch.log(torch.exp(tq.clamp(-8,8)).mean()+1e-14)
    return value,clip
def evaluate(net,angles,x,u,mode,ref=None):
    a=torch.tensor(angles,dtype=DT,requires_grad=True);val,clip=objective(net,a,torch.tensor(x,dtype=DT),u,mode,ref)
    grad=torch.autograd.grad(val,a)[0].detach().numpy();return float(val.detach()),grad,clip
def kl(law,L,angles,n,order,seed):
    s,lp,_=pop.sample(law,n,seed);integ=pop.MarginalIntegrator(law,s,lp,L,order)
    return integ.evaluate(matrix(angles))['fgm_exact']['KL_estimate']
def klgrad(law,L,a,n,order,seed,h):
    out=[]
    for j in range(2):
        v=np.zeros(2);v[j]=h;out.append((kl(law,L,a+v,n,order,seed)-kl(law,L,a-v,n,order,seed))/(2*h))
    return np.array(out)
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['smoke','full'],default='full');args=p.parse_args()
    assert sys.version_info[:2]==(3,10)
    before=read(BASE.parent/'protected_before.json')
    for rel,h in before['files'].items():assert sha(ROOT/rel)==h,rel
    cfg=read(track(BASE/'protocol.json'));track(BASE.parent/'population/diagnostic_population.py');track(Path(__file__))
    out=BASE/'outputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f');out.mkdir(parents=True)
    start=time.perf_counter();law=pop.TanhLaw(128,131073);rows=[];summaries=[];precision=[];checks=[];steps=[]
    smoke=args.mode=='smoke';seeds=cfg['seeds'][:1] if smoke else cfg['seeds']
    for seed in seeds:
        for name,B,L,mu,net in contexts(seed):
            if smoke and name!='FastICA':continue
            a=np.arctan2(B[:,1],B[:,0]);sid=dict(seed=seed,context=name)
            print(json.dumps(dict(**sid,stage='start',seconds=time.perf_counter()-start)),flush=True)
            coarse=Reference(law,L,mu,a,128 if smoke else 256,2049 if smoke else 8193)
            fine=Reference(law,L,mu,a,256 if smoke else 512,4097 if smoke else 16385)
            n0,n1=(1024,2048) if smoke else (8192,16384)
            order0,order1=(128,256) if smoke else (256,512)
            levels=[(n0,order0,1930000000,.002),(n1,order1,1930000000,.002),(n1,order1,1930000000,.001),(n1,order1,1930000001,.001)]
            gs=[]
            for n,q,s,h in levels:
                g=klgrad(law,L,a,n,q,s,h);gs.append(g);precision.append(dict(**sid,kind='KL_gradient',n=n,order=q,scramble=s,step=h,value0=float(g[0]),value1=float(g[1])))
            gkl=gs[-1];gvariation=max(float(np.linalg.norm(g-gkl)) for g in gs[-3:])
            pops=[]
            for n,s,ref in [(2*n0,1940000000,coarse),(2*n1,1940000000,fine),(2*n1,1940000001,fine)]:
                u=uniforms(n,s,True);x=sources(law,uniforms(n,s+20,True))@L.T-mu
                val,g,clip=evaluate(net,a,x,u,'population_reference',ref.get(u));pops.append(g)
                precision.append(dict(**sid,kind='fixed_critic_gradient',n=n,order=ref.order,scramble=s,step=0,value0=float(g[0]),value1=float(g[1])))
            gcritic=pops[-1];cvariation=max(float(np.linalg.norm(g-gcritic)) for g in pops[:-1])
            uq=np.column_stack((np.linspace(.02,.98,31),np.linspace(.02,.98,31)));zz,vv=fine.get(uq)
            for j in range(2):
                row=np.array([np.cos(a[j]),np.sin(a[j])]);dr=np.array([-np.sin(a[j]),np.cos(a[j])]);z=zz[:,j]+row@mu
                _,f,v=fine.marginal(z,a[j]);h=1e-5
                dF=(fine.marginal(z,a[j]+h)[0]-fine.marginal(z,a[j]-h)[0])/(2*h)
                residual=dF+f*v
                checks.append(dict(**sid,kind='implicit_CDF_derivative',coordinate=j,step=h,error=float(np.max(abs(residual)))))
            batches=[256] if smoke else cfg['batches'];repeats=3 if smoke else cfg['repeats']
            for batch in batches:
                group={mode:[] for mode in ('shared_rank','population_reference')}
                for rep in range(repeats):
                    rs=1950000000+rep*10000+batch;u=uniforms(batch,rs);x=sources(law,uniforms(batch,rs+1))@L.T-mu
                    ref=fine.get(u)
                    for mode in group:
                        val,g,clip=evaluate(net,a,x,u,mode,ref);group[mode].append(g)
                        rows.append(dict(**sid,batch=batch,repeat=rep,reference=mode,objective=val,g0=float(g[0]),g1=float(g[1]),clip_fraction=clip))
                    if rep==0:
                        for h in (1e-4,1e-5,1e-6):
                            errors=[]
                            for j in range(2):
                                shift=np.zeros(2);shift[j]=h
                                vp=evaluate(net,a+shift,x,u,'shared_rank')[0];vm=evaluate(net,a-shift,x,u,'shared_rank')[0]
                                errors.append(abs((vp-vm)/(2*h)-group['shared_rank'][0][j]))
                            checks.append(dict(**sid,kind='rank_program_FD_batch'+str(batch),coordinate=-1,step=h,error=float(max(errors))))
                for mode,gg in group.items():
                    gg=np.asarray(gg);mean=gg.mean(0);sd=gg.std(0,ddof=1);ci=t.ppf(.975,repeats-1)*sd/np.sqrt(repeats)
                    cosine=float(np.dot(mean,gkl)/(np.linalg.norm(mean)*np.linalg.norm(gkl))) if min(np.linalg.norm(mean),np.linalg.norm(gkl))>1e-10 and name!='true' else None
                    summaries.append(dict(**sid,batch=batch,reference=mode,n=repeats,mean_g0=float(mean[0]),mean_g1=float(mean[1]),CI0_low=float(mean[0]-ci[0]),CI0_high=float(mean[0]+ci[0]),CI1_low=float(mean[1]-ci[1]),CI1_high=float(mean[1]+ci[1]),KL_g0=float(gkl[0]),KL_g1=float(gkl[1]),critic_g0=float(gcritic[0]),critic_g1=float(gcritic[1]),bias_norm_vs_KL=float(np.linalg.norm(mean-gkl)),RMSE_vs_KL=float(np.sqrt(np.mean(np.sum((gg-gkl)**2,axis=1)))),bias_norm_vs_fixed_critic=float(np.linalg.norm(mean-gcritic)),RMSE_vs_fixed_critic=float(np.sqrt(np.mean(np.sum((gg-gcritic)**2,axis=1)))),critic_gradient_gap=float(np.linalg.norm(gcritic-gkl)),cosine_with_KL=cosine,KL_numerical_variation=gvariation,critic_numerical_variation=cvariation,KL_direction_resolved=bool(np.linalg.norm(gkl)>5*gvariation and name!='true')))
                    if batch==batches[-1] and np.linalg.norm(mean)>1e-10:
                        for h in (.001,.005):
                            for s in (1930000000,1930000001):
                                j0=kl(law,L,a,n1,order1,s);jnew=kl(law,L,a-h*mean/np.linalg.norm(mean),n1,order1,s)
                                steps.append(dict(**sid,reference=mode,angular_step=h,scramble=s,KL_before=j0,KL_after=jnew,difference=jnew-j0))
            csvsave(out/f'individual_{seed}_{name}.csv',[r for r in rows if r['seed']==seed and r['context']==name])
            print(json.dumps(dict(**sid,stage='complete',seconds=time.perf_counter()-start)),flush=True)
    csvsave(out/'summary.csv',summaries);csvsave(out/'numerical_precision.csv',precision);csvsave(out/'derivative_checks.csv',checks);csvsave(out/'descent_checks.csv',steps)
    changed=[rel for rel,h in before['files'].items() if sha(ROOT/rel)!=h]
    inputs_changed=[rel for rel,h in INPUTS.items() if sha(ROOT/rel)!=h]
    assert not changed and not inputs_changed
    save(out/'audit.json',dict(mode=args.mode,seconds=time.perf_counter()-start,contexts=len({(r['seed'],r['context']) for r in rows}),evaluations=len(rows),training_fits=0,protected_files_checked=len(before['files']),changed=changed,inputs=INPUTS,inputs_changed=inputs_changed,python=sys.version,torch=torch.__version__,device='CPU',threads=1,limitations='Numerical FGM references; frozen critics and finite contexts; conditional batch CIs; not a theorem of rank-gradient consistency or Adam convergence.'))
    print(json.dumps(dict(out=str(out),seconds=time.perf_counter()-start)),flush=True)
if __name__=='__main__':main()

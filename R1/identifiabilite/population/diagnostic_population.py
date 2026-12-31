from __future__ import annotations
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,json,math,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.special import ndtr,ndtri,roots_legendre
from scipy.optimize import brentq
from scipy.stats import qmc

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
THETA=.9;RHO=math.sin(math.pi*.2/2)
TARGETS=('fgm_exact','gaussian_tau','amh_tau','independence')
FLOOR=1e-300;CDF_EPS=1e-14

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write_csv(path,rows):
    if not rows:return
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def write_json(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def normalize(b):return b/np.linalg.norm(b,axis=1,keepdims=True)
def laplace_cdf(x):return np.where(x<=0,.5*np.exp(np.minimum(x,0)),1-.5*np.exp(np.minimum(-x,0)))
def laplace_pdf(x):return .5*np.exp(-np.abs(x))
def laplace_ppf(u):return np.where(u<=.5,np.log(2*np.maximum(u,FLOOR)),-np.log(2*np.maximum(1-u,FLOOR)))

class TanhLaw:
    def __init__(self,phases=64,points=65537):
        self.phases=phases;self.phase=.4*np.sin(2*np.pi*np.arange(phases)/phases)
        latent=np.linspace(-8,8,points-2)
        cdfs=[];pdfs=[]
        for v in np.array_split(latent,64):
            z=(v[:,None]-self.phase[None,:])/.8
            cdfs.append(ndtr(z).mean(axis=1))
            pdfs.append((np.exp(-z*z/2)/math.sqrt(2*math.pi)/.8).mean(axis=1))
        y=np.tanh(latent);fy=np.concatenate(cdfs);density=np.concatenate(pdfs)/(1-y*y)
        self.y=np.r_[-1.,y,1.];self.f=np.r_[0.,density,0.];self.F=np.r_[0.,fy,1.]
        keep=np.r_[True,np.diff(self.F)>0];self.inverse_y=self.y[keep];self.inverse_F=self.F[keep]
    def cdf(self,y):return np.interp(y,self.y,self.F,left=0.,right=1.)
    def pdf(self,y):return np.interp(y,self.y,self.f,left=0.,right=0.)
    def ppf(self,u):return np.interp(u,self.inverse_F,self.inverse_y)
    def exact_latent_cdf(self,v,phases=512):
        phase=.4*np.sin(2*np.pi*np.arange(phases)/phases)
        return ndtr((np.asarray(v)[...,None]-phase)/.8).mean(axis=-1)

def amh_tau(theta):return 1-2/(3*theta)-2*(1-theta)**2*np.log1p(-theta)/(3*theta**2)
AMH=float(brentq(lambda x:amh_tau(x)-.2,.2,.9999,xtol=1e-14))

def reference_logdensity(u,v,target):
    if target=='independence':return np.zeros(np.broadcast_shapes(np.shape(u),np.shape(v)))
    if target=='fgm_exact':return np.log(np.maximum(1+THETA*(1-2*u)*(1-2*v),FLOOR))
    if target=='gaussian_tau':
        z1=ndtri(np.clip(u,CDF_EPS,1-CDF_EPS));z2=ndtri(np.clip(v,CDF_EPS,1-CDF_EPS))
        return -.5*np.log1p(-RHO*RHO)+(2*RHO*z1*z2-RHO*RHO*(z1*z1+z2*z2))/(2*(1-RHO*RHO))
    if target=='amh_tau':
        numerator=(1+AMH)*u*v+(1-AMH)*(u*(1-v)+(1-u)*v)+(1-AMH)**2*(1-u)*(1-v)
        denominator=1-AMH*(1-u)*(1-v)
        return np.log(np.maximum(numerator,FLOOR))-3*np.log(denominator)
    raise ValueError(target)

def sample(law,n,seed):
    if n&(n-1):raise ValueError('Sobol N must be a power of two')
    u,w=qmc.Sobol(2,scramble=True,seed=seed).random_base2(int(math.log2(n))).T
    a=THETA*(1-2*u)
    v=2*w/(1+a+np.sqrt((1+a)**2-4*a*w))
    s=np.column_stack((laplace_ppf(u),law.ppf(v)))
    p=laplace_pdf(s[:,0])*law.pdf(s[:,1])*(1+THETA*(1-2*laplace_cdf(s[:,0]))*(1-2*law.cdf(s[:,1])))
    return s,np.log(np.maximum(p,FLOOR)),dict(source_density_floor_count=int((p<FLOOR).sum()),sobol_seed=seed,n=n)

class MarginalIntegrator:
    def __init__(self,law,s,logps,L,order):
        self.law=law;self.s=s;self.logps=logps;self.L=L;self.order=order
        nodes,weights=roots_legendre(order);self.nodes=(nodes+1)/2;self.weights=weights/2
        self.cache={};self.diagnostics=[]
    def marginal(self,row):
        row=np.asarray(row,dtype=float);row=row/np.linalg.norm(row)
        key=tuple(np.round(row,14))
        if key in self.cache:return self.cache[key]
        a,b=row@self.L;z=self.s@np.array([a,b])
        if abs(b)<1e-12:
            F=laplace_cdf(z/a);f=laplace_pdf(z/a)/abs(a)
            if a<0:F=1-F
        elif abs(a)<1e-12:
            F=self.law.cdf(z/b);f=self.law.pdf(z/b)/abs(b)
            if b<0:F=1-F
        else:
            F=np.empty(len(z));f=np.empty(len(z))
            for start in range(0,len(z),256):
                zz=z[start:start+256]
                split=self.law.cdf(zz/b)
                fsum=np.zeros(len(zz));Fsum=np.zeros(len(zz))
                for lower,width in ((np.zeros(len(zz)),split),(split,1-split)):
                    v=lower[:,None]+width[:,None]*self.nodes[None,:]
                    y=self.law.ppf(v);x=(zz[:,None]-b*y)/a
                    Fx=laplace_cdf(x);slope=1+THETA*(1-2*Fx)*(1-2*v)
                    conditional=Fx+THETA*Fx*(1-Fx)*(1-2*v)
                    if a<0:conditional=1-conditional
                    Fsum+=width*(conditional@self.weights)
                    fsum+=width*((laplace_pdf(x)*slope/abs(a))@self.weights)
                F[start:start+len(zz)]=Fsum;f[start:start+len(zz)]=fsum
        diagnostics=dict(a=float(a),b=float(b),row0=float(row[0]),row1=float(row[1]),quadrature_order=self.order,
            law_phases=self.law.phases,law_grid_points=len(self.law.y),
            n=len(z),density_floor_count=int((f<FLOOR).sum()),cdf_outside_count=int(((F<0)|(F>1)).sum()),
            gaussian_CDF_clip_count=int(((F<CDF_EPS)|(F>1-CDF_EPS)).sum()),minimum_density=float(f.min()),
            minimum_CDF=float(F.min()),maximum_CDF=float(F.max()))
        result=dict(row=row,F=F,logf=np.log(np.maximum(f,FLOOR)),diagnostics=diagnostics)
        self.cache[key]=result;self.diagnostics.append(diagnostics);return result
    def evaluate(self,B):
        B=normalize(np.asarray(B));det=float(np.linalg.det(B@self.L))
        if abs(np.linalg.det(B))<1e-6:raise ValueError('Near singular separator excluded by declared determinant threshold')
        one,two=self.marginal(B[0]),self.marginal(B[1])
        base=self.logps-math.log(abs(det))-one['logf']-two['logf']
        result={}
        for target in TARGETS:
            terms=base-reference_logdensity(one['F'],two['F'],target)
            result[target]=dict(KL_estimate=float(terms.mean()),integrand_SD=float(terms.std(ddof=1)),
                negative_integrand_fraction=float((terms<0).mean()),minimum_integrand=float(terms.min()),maximum_integrand=float(terms.max()))
        return result
    def grid(self,angles1,angles2):
        rows1=np.column_stack((np.cos(np.deg2rad(angles1)),np.sin(np.deg2rad(angles1))))
        rows2=np.column_stack((np.cos(np.deg2rad(angles2)),np.sin(np.deg2rad(angles2))))
        m1=[self.marginal(row) for row in rows1];m2=[self.marginal(row) for row in rows2]
        f2=np.stack([m['F'] for m in m2]);logf2=np.array([m['logf'].mean() for m in m2]);logdetL=math.log(abs(np.linalg.det(self.L)))
        arrays={t:np.full((len(rows1),len(rows2)),np.nan) for t in TARGETS}
        for i,row in enumerate(rows1):
            determinants=row[0]*rows2[:,1]-row[1]*rows2[:,0]
            base=self.logps.mean()-m1[i]['logf'].mean()-logf2-logdetL-np.log(np.maximum(np.abs(determinants),FLOOR))
            for target in TARGETS:
                values=base-reference_logdensity(m1[i]['F'][None,:],f2,target).mean(axis=1)
                values[np.abs(determinants)<1e-6]=np.nan;arrays[target][i]=values
        return arrays

def archived(seed):
    datafile=ROOT/'R1/exp2/signes_latent_familles/outputs/data/families'/str(seed)/'fgm/observations.npz'
    with np.load(datafile) as z:data={k:z[k] for k in z.files}
    L=data['P']@data['A'];true=normalize(np.linalg.inv(L))
    matrices={'true_separator':true,'identity':np.eye(2),'FastICA':normalize(data['B0_fastica'])}
    provenance={str(datafile.relative_to(ROOT)):sha(datafile)}
    ab=ROOT/'R1/exp2/r41ab_signes_calibration/outputs'
    for target in TARGETS:
        selection=ab/'cases'/target/str(seed)/'selection.json';chosen=read(selection)['choices']['30']
        fitpath=ab/'fits'/target/str(seed)/(chosen+'.json');fit=read(fitpath)
        state=ROOT/fit['state_path']
        if sha(state)!=fit['state_sha256']:raise RuntimeError('Archived separator SHA256 mismatch: '+str(state))
        with np.load(state) as z:matrices['selected_'+target]=normalize(z['B'])
        for path in (selection,fitpath,state):provenance[str(path.relative_to(ROOT))]=sha(path)
    return L,matrices,provenance

def quantile_audit(law,fine_law):
    p=np.unique(np.r_[np.geomspace(1e-10,1e-2,25),np.linspace(.02,.98,101),1-np.geomspace(1e-10,1e-2,25)])
    latent=np.linspace(-8,8,32001)
    oldcdf=np.concatenate([law.exact_latent_cdf(v,512) for v in np.array_split(latent,64)])
    keep=np.r_[True,np.diff(oldcdf)>0]
    rows=[]
    for u in p:
        root=brentq(lambda x:float(law.exact_latent_cdf(x,512))-float(u),-12,12,xtol=1e-12)
        truth=math.tanh(root);new=float(law.ppf(u));fine=float(fine_law.ppf(u));old=float(np.tanh(np.interp(u,oldcdf[keep],latent[keep])))
        rows.append(dict(probability=float(u),brent512phase_quantile=truth,new64phase_table_quantile=new,
            old512phase_table_quantile=old,new_absolute_error=abs(new-truth),old_absolute_error=abs(old-truth),
            fine128phase_table_quantile=fine,fine_absolute_error=abs(fine-truth),
            cdf64_minus512_at_root=float(law.exact_latent_cdf(root,64)-u)))
    return rows

def plot_grids(out,seed,kind,angles1,angles2,arrays,truth):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    trueangles=np.rad2deg(np.arctan2(truth[:,1],truth[:,0]))
    for ax,target in zip(axes.ravel(),TARGETS):
        values=arrays[target]
        mesh=ax.pcolormesh(angles1,angles2,values.T,shading='auto',cmap='viridis')
        index=np.unravel_index(np.nanargmin(values),values.shape)
        ax.scatter([angles1[index[0]]],[angles2[index[1]]],c='red',marker='o',s=25,label='grid minimum')
        ax.scatter([trueangles[0]],[trueangles[1]],c='white',edgecolors='black',marker='*',s=100,label='true separator')
        ax.set_title(target);ax.set_xlabel('First row angle (degrees)');ax.set_ylabel('Second row angle (degrees)')
        fig.colorbar(mesh,ax=ax,label='Numerical population KL (nat)')
    fig.suptitle(f'Seed {seed}: {kind}; numerical integration, not neural DV')
    fig.savefig(out/f'landscape_{kind}_{seed}.png',dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('smoke','full'),default='full');p.add_argument('--out',type=Path)
    args=p.parse_args()
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Python3.10 required')
    out=args.out or BASE/'outputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    law=TanhLaw();fine_law=TanhLaw(phases=128,points=131073)
    qa=quantile_audit(law,fine_law);write_csv(out/'quantile_audit.csv',qa)
    seeds=[1820000000] if args.mode=='smoke' else [1820000000,1820000001,1820000002]
    n=512 if args.mode=='smoke' else 4096;order=64 if args.mode=='smoke' else 128
    sources,logps,sample_meta=sample(law,n,1910000000)
    metrics=[];marginals=[];minima=[];all_provenance={};checks=[];refinement=[]
    for seed in seeds:
        L,matrices,provenance=archived(seed);all_provenance.update(provenance)
        integrator=MarginalIntegrator(law,sources,logps,L,order)
        for name,B in matrices.items():
            for target,result in integrator.evaluate(B).items():metrics.append(dict(seed=seed,separator=name,target=target,stage='baseline',n=n,quadrature_order=order,law_phases=law.phases,law_grid_points=len(law.y),sobol_seed=1910000000,**result))
        if args.mode=='full':
            angles=np.arange(-180,180,5,dtype=float)
            trueangles=np.rad2deg(np.arctan2(matrices['true_separator'][:,1],matrices['true_separator'][:,0]))
            local1=trueangles[0]+np.arange(-20,20.01,2.5);local2=trueangles[1]+np.arange(-20,20.01,2.5)
            for kind,a1,a2 in [('global',angles,angles),('local',local1,local2)]:
                arrays=integrator.grid(a1,a2)
                np.savez_compressed(out/f'landscape_{kind}_{seed}.npz',angles1=a1,angles2=a2,**arrays)
                for target in TARGETS:
                    idx=np.unravel_index(np.nanargmin(arrays[target]),arrays[target].shape)
                    aa=np.deg2rad([a1[idx[0]],a2[idx[1]]]);B=np.column_stack((np.cos(aa),np.sin(aa)))
                    name=f'{kind}_grid_minimum_{target}';matrices[name]=B
                    minima.append(dict(seed=seed,grid=kind,target=target,row1_angle_degrees=float(a1[idx[0]]),row2_angle_degrees=float(a2[idx[1]]),
                        minimum_KL_estimate=float(arrays[target][idx]),negative_grid_cells=int((arrays[target]<0).sum()),
                        evaluated_grid_cells=int(np.isfinite(arrays[target]).sum())))
                plot_grids(out,seed,kind,a1,a2,arrays,matrices['true_separator'])
                print(json.dumps(dict(seed=seed,stage=kind,elapsed_seconds=time.perf_counter()-start)),flush=True)
            for nref,qref,seedref in [(8192,256,1910000000),(16384,512,1910000000),(16384,512,1910000001)]:
                sref,lpref,_=sample(fine_law,nref,seedref);ri=MarginalIntegrator(fine_law,sref,lpref,L,qref)
                for name,B in matrices.items():
                    for target,result in ri.evaluate(B).items():refinement.append(dict(seed=seed,separator=name,target=target,stage='refinement',n=nref,quadrature_order=qref,law_phases=fine_law.phases,law_grid_points=len(fine_law.y),sobol_seed=seedref,**result))
                marginals.extend([dict(seed=seed,stage='refinement',sobol_seed=seedref,**d) for d in ri.diagnostics])
                print(json.dumps(dict(seed=seed,stage='refinement',n=nref,quadrature=qref,sobol_seed=seedref,elapsed_seconds=time.perf_counter()-start)),flush=True)
        marginals.extend([dict(seed=seed,stage='baseline',sobol_seed=1910000000,**d) for d in integrator.diagnostics])
        truefgm=next(r for r in metrics if r['seed']==seed and r['separator']=='true_separator' and r['target']=='fgm_exact')
        checks.append(dict(seed=seed,true_FGM_KL=truefgm['KL_estimate'],absolute_error=abs(truefgm['KL_estimate']),passes=abs(truefgm['KL_estimate'])<1e-9))
        np.savez_compressed(out/f'evaluated_separators_{seed}.npz',L=L,**matrices)
        print(json.dumps(dict(seed=seed,stage='complete',elapsed_seconds=time.perf_counter()-start)),flush=True)
    write_csv(out/'individual_population_metrics.csv',metrics);write_csv(out/'refinement_population_metrics.csv',refinement)
    write_csv(out/'marginal_numerical_diagnostics.csv',marginals);write_csv(out/'grid_minima.csv',minima)
    write_csv(out/'true_separator_checks.csv',checks)
    differences=[]
    for rows in (metrics,refinement):
        truth={(r['seed'],r['target'],r['n'],r['quadrature_order'],r['sobol_seed']):r['KL_estimate'] for r in rows if r['separator']=='true_separator'}
        for r in rows:
            differences.append(dict(seed=r['seed'],separator=r['separator'],target=r['target'],n=r['n'],quadrature_order=r['quadrature_order'],law_phases=r['law_phases'],law_grid_points=r['law_grid_points'],sobol_seed=r['sobol_seed'],difference_KL_minus_true=r['KL_estimate']-truth[(r['seed'],r['target'],r['n'],r['quadrature_order'],r['sobol_seed'])]))
    write_csv(out/'population_differences_vs_true.csv',differences)
    audit=dict(mode=args.mode,python=sys.version,executable=sys.executable,source_sha256=sha(__file__),training_fits=0,
        phases=64,tanh_grid_points=len(law.y),tanh_grid='65535 equally spaced latent coordinates[-8,8], tanh transform, plus endpoints-1,+1',
        refinement_phases=128,refinement_tanh_grid_points=len(fine_law.y),
        archive_coordinate_convention='families run_study.py->diag.quantile: Laplace ppf default scale1 and raw tanh(.8Z+.4sinPhi), no source standardization; P from raw observation covariance. L=P@A and ignored centering is a copula-invariant translation.',
        source_model='Ideal continuous FGM(.9), Laplace and tanh(.8Normal+.4sinUniformPhase), numerically integrated',
        quantile_new_max_abs_error=max(r['new_absolute_error'] for r in qa),quantile_old_max_abs_error=max(r['old_absolute_error'] for r in qa),
        quantile_fine_max_abs_error=max(r['fine_absolute_error'] for r in qa),
        quantile_audit_n=len(qa),parameters=dict(theta=THETA,gaussian_rho=RHO,amh_theta=AMH),sample=sample_meta,
        seconds=time.perf_counter()-start,all_true_separator_checks_passed=all(r['passes'] for r in checks),
        total_evaluated_marginal_density_floor_count=sum(r['density_floor_count'] for r in marginals),
        total_evaluated_marginal_CDF_clip_count=sum(r['gaussian_CDF_clip_count'] for r in marginals),
        input_files=all_provenance,limitations='Numerical population integration, not certified exact KL, global minimization or original neural DV. QMC rows are dependent; no IID standard errors. Grid minima oracle diagnostic only.')
    write_json(out/'audit.json',audit)
    print(json.dumps(dict(out=str(out),seconds=audit['seconds'],true_checks=audit['all_true_separator_checks_passed'])),flush=True)

if __name__=='__main__':main()

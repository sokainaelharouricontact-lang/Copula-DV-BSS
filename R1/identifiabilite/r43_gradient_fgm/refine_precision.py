import run_diagnostic as d
import numpy as np
import torch,time,json,csv
from datetime import datetime,timezone
def readcsv(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def streamed(net,a,x,q,v):
    total=gp=ge=None;nt=len(x);sv=se=0.;sp=np.zeros(2);sq=np.zeros(2)
    for start in range(0,nt,2048):
        n=min(2048,nt-start);sl=slice(start,start+n);aa=torch.tensor(a,dtype=d.DT,requires_grad=True)
        B=torch.stack((torch.cos(aa),torch.sin(aa)),dim=1)
        tp=net(torch.tensor(x[sl],dtype=d.DT)@B.T).clamp(-8,8).mean()
        tq=net(torch.tensor(q[sl],dtype=d.DT)+(aa-aa.detach())*torch.tensor(v[sl],dtype=d.DT)).clamp(-8,8)
        eq=torch.exp(tq).mean();sp+=n*torch.autograd.grad(tp,aa)[0].detach().numpy();sq+=n*torch.autograd.grad(eq,aa)[0].detach().numpy()
        sv+=n*float(tp.detach());se+=n*float(eq.detach())
    return sv/nt-np.log(se/nt+1e-14),sp/nt-sq/(se+nt*1e-14)
def main():
    start=time.perf_counter();run=max(p for p in (d.BASE/'outputs').iterdir() if (p/'audit.json').exists() and d.read(p/'audit.json')['mode']=='full')
    summary=readcsv(run/'summary.csv')
    chosen={(int(r['seed']),r['context']) for r in summary if float(r['critic_numerical_variation'])>.01}
    out=d.BASE/'precision_followup'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f');out.mkdir(parents=True)
    law=d.pop.TanhLaw(128,131073);critic=[];cdf=[]
    for seed in d.read(d.BASE/'protocol.json')['seeds']:
        for name,B,L,mu,net in d.contexts(seed):
            a=np.arctan2(B[:,1],B[:,0])
            if name=='true':
                for order in (512,2048,4096):
                    ref=d.Reference(law,L,mu,a,order,16385)
                    u=np.column_stack((np.linspace(.02,.98,31),np.linspace(.02,.98,31)));z,_=ref.get(u)
                    for j in (0,1):
                        zz=z[:,j]+np.array([np.cos(a[j]),np.sin(a[j])])@mu;_,f,v=ref.marginal(zz,a[j])
                        for h in (.001,.0003,.0001,.00001):
                            derivative=(ref.marginal(zz,a[j]+h)[0]-ref.marginal(zz,a[j]-h)[0])/(2*h)
                            cdf.append(dict(seed=seed,coordinate=j,order=order,step=h,max_residual=float(np.max(abs(derivative+f*v)))))
            if (seed,name) in chosen:
                ref=d.Reference(law,L,mu,a,512,16385)
                for n,rs in [(65536,1940000000),(131072,1940000000),(131072,1940000001)]:
                    u=d.uniforms(n,rs,True);x=d.sources(law,d.uniforms(n,rs+20,True))@L.T-mu;q,v=ref.get(u)
                    val,g=streamed(net,a,x,q,v);critic.append(dict(seed=seed,context=name,n=n,scramble=rs,objective=val,g0=float(g[0]),g1=float(g[1])))
                print(json.dumps(dict(seed=seed,context=name,seconds=time.perf_counter()-start)),flush=True)
    d.csvsave(out/'critic_refinement.csv',critic);d.csvsave(out/'pure_projection_CDF_checks.csv',cdf)
    d.save(out/'audit.json',dict(seconds=time.perf_counter()-start,training_fits=0,reason='Observed fixed-critic gradient variation above0.01 and near-pure CDF finite-difference residual; numerical follow-up, not a preplanned hypothesis test.',selected_contexts=sorted(chosen),source_run=str(run),source_hash=d.sha(__file__),inputs=d.INPUTS))
    print(json.dumps(dict(out=str(out),seconds=time.perf_counter()-start)),flush=True)
if __name__=='__main__':main()

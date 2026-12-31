import run_diagnostic as d
import sys,time,json
from pathlib import Path
import numpy as np
import torch
from datetime import datetime,timezone
sys.path.insert(0,str(d.ROOT/'article5_2/article5_2'))
from methodes import copula_dv_method as original
def main():
    start=time.perf_counter();law=d.pop.TanhLaw(128,131073);rows=[];fd=[]
    original_path=Path(original.__file__);original_hash=d.sha(original_path)
    out=d.BASE/'float32_checks'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f');out.mkdir(parents=True)
    for seed in d.read(d.BASE/'protocol.json')['seeds']:
        for name,B,L,mu,net64 in d.contexts(seed):
            net=original.DVTestFunction(2,128).float().eval()
            net.load_state_dict({k:v.float() for k,v in net64.state_dict().items()})
            for p in net.parameters():p.requires_grad_(False)
            angles=np.arctan2(B[:,1],B[:,0])
            for batch in (256,1024,4096):
                rs=1960000000+batch
                x=d.sources(law,d.uniforms(batch,rs))@L.T-mu
                u,_=original.sample_copula_np(batch,n_src=2,family='fgm',param=.9,rng=np.random.default_rng(rs+1))
                vals=[];grads=[];negatives=[]
                for use_original in (True,False):
                    a=torch.tensor(angles,dtype=torch.float32,requires_grad=True)
                    b=torch.stack((torch.cos(a),torch.sin(a)),dim=1);y=torch.tensor(x,dtype=torch.float32)@b.T
                    if use_original:negative=original.build_negative_sample_copula(y,2,'fgm',.9,np.random.default_rng(rs+1))
                    else:
                        ranks=torch.argsort(torch.argsort(torch.tensor(u,dtype=torch.float32),dim=0),dim=0)
                        negative=torch.gather(torch.sort(y,dim=0).values,0,ranks)
                    val=net(y).clamp(-8,8).mean()-torch.log(original.clamp_exp_torch(net(negative).clamp(-8,8)).mean()+original.EPS)
                    grads.append(torch.autograd.grad(val,a)[0].detach().numpy());vals.append(float(val.detach()));negatives.append(negative.detach().numpy())
                v64,g64,_=d.evaluate(net64,angles,x,u,'shared_rank')
                for step in (1e-7,1e-8):
                    for j in (0,1):
                        shift=np.zeros(2);shift[j]=step
                        plus=d.evaluate(net64,angles+shift,x,u,'shared_rank')[0]
                        minus=d.evaluate(net64,angles-shift,x,u,'shared_rank')[0]
                        center_order=np.argsort(x@d.matrix(angles).T,axis=0)
                        crossings=sum(int((np.argsort(x@d.matrix(angles+sign*shift).T,axis=0)!=center_order).sum()) for sign in (-1,1))
                        fd.append(dict(seed=seed,context=name,batch=batch,coordinate=j,step=step,gradient=float(g64[j]),central_difference=(plus-minus)/(2*step),absolute_error=abs((plus-minus)/(2*step)-g64[j]),rank_order_positions_changed=crossings))
                ranks32=torch.argsort(torch.argsort(torch.tensor(u,dtype=torch.float32),dim=0),dim=0).numpy()
                ranks64=torch.argsort(torch.argsort(torch.tensor(u,dtype=torch.float64),dim=0),dim=0).numpy()
                rows.append(dict(seed=seed,context=name,batch=batch,negative_max_abs_difference=float(np.max(abs(negatives[0]-negatives[1]))),objective_original_minus_reconstructed=vals[0]-vals[1],gradient_max_abs_difference=float(np.max(abs(grads[0]-grads[1]))),float32_float64_gradient_norm_difference=float(np.linalg.norm(grads[0]-g64)),float32_float64_objective_difference=vals[0]-v64,rank_positions_differing_32_vs64=int((ranks32!=ranks64).sum())))
    d.csvsave(out/'individual.csv',rows)
    d.csvsave(out/'fine_step_FD.csv',fd)
    assert d.sha(original_path)==original_hash
    result=dict(seconds=time.perf_counter()-start,n_checks=len(rows),training_fits=0,original_source=str(original_path),original_source_SHA256=original_hash,max_original_reconstruction_gradient_error=max(r['gradient_max_abs_difference'] for r in rows),max_float32_float64_gradient_difference=max(r['float32_float64_gradient_norm_difference'] for r in rows),total_rank_position_differences=sum(r['rank_positions_differing_32_vs64'] for r in rows),scope='CPU float32 original negative sampler and critic primitives vs reconstructed expression; not bitwise GPU execution, not optimizer convergence.',inputs=d.INPUTS)
    d.save(out/'audit.json',result);print(json.dumps(dict(out=str(out),**result)))
if __name__=='__main__':main()

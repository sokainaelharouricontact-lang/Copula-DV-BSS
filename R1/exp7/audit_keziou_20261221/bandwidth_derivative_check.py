import audit as a
from post_audit import verify_computation

def main():
    verify_computation();rows=[];cfg=a.SETTINGS[2]
    with a.torch.no_grad():
        for d in [2,5]:
            for family in a.PLAN['families']:
                sc,param=a.study.make_case(family,.55,d,221200700)
                raw=a.torch.as_tensor(sc['X_np'][:96],dtype=a.torch.float64)
                scale=raw.std(0,unbiased=False);x=a.kz._centreduit_t(raw)
                btrue=a.torch.as_tensor(a.np.linalg.inv(sc['A_eff_np']),dtype=x.dtype)*scale[None,:]
                for label,b in [('identity',a.torch.eye(d,dtype=x.dtype)),('true_separator',btrue)]:
                    y=x@b.T;h,H=a.bandwidths(y,cfg)
                    frozen,_=a.components(y,x,h,H,family,param,'forward')
                    def value(mat):
                        hh,HH=a.bandwidths(x@mat.T,cfg)
                        return a.objective_fixed(mat,x,hh,HH,family,param,'forward')
                    fds=[]
                    for eps in [1e-5,1e-6]:
                        fd=a.torch.zeros_like(b)
                        for i in range(d):
                            for j in range(d):
                                bp=b.clone();bm=b.clone();bp[i,j]+=eps;bm[i,j]-=eps
                                fd[i,j]=(value(bp)-value(bm))/(2*eps)
                        fds.append(fd)
                    full=fds[-1]
                    rows.append(dict(D=d,family=family,point=label,N=96,
                        frozen_norm=float(frozen.norm()),recomputed_bandwidth_gradient_norm=float(full.norm()),
                        relative_difference=float((full-frozen).norm()/full.norm().clamp_min(1e-12)),
                        cosine=float((full*frozen).sum()/(full.norm()*frozen.norm()).clamp_min(1e-12)),
                        finite_difference_stability=float((fds[0]-fds[1]).norm()/full.norm().clamp_min(1e-12))))
    a.write_new(a.OUT/'bandwidth_derivative_check.json',dict(utc=a.utc(),checks=rows,
        scope='No training. The code implements the printed frozen-bandwidth derivative. Recomputing plug-in bandwidths each iteration does not make it the total derivative of the fully adaptive scalar objective. These controls do not isolate the performance impact.',
        source_sha256=a.sha(__file__)))
    for row in rows:print(row)

if __name__=='__main__':main()

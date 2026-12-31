import audit as a

def main():
    a.verify();rows=[]
    cfg=a.read(a.OUT/'selection_frozen.json')['setting']
    with a.torch.no_grad():
        for d in [2,5]:
            for fam in a.PLAN['families']:
                sc,param=a.study.make_case(fam,.55,d,221200700)
                x=a.kz._centreduit_t(a.torch.as_tensor(sc['X_np'][:128],dtype=a.torch.float64))
                b=a.torch.eye(d,dtype=x.dtype);c=-b.clone()
                maximum=0.
                for k in range(10):
                    for mat,cdf in [(b,'forward'),(c,'survival')]:
                        y=x@mat.T;h,H=a.bandwidths(y,cfg)
                        grad,_=a.components(y,x,h,H,fam,param,cdf)
                        mat-=cfg['lr']/(k+1)**cfg['power']*grad
                    maximum=max(maximum,float((b+c).abs().max()))
                rows.append(dict(D=d,family=fam,N=128,updates=10,setting=cfg,
                    forward_identity_vs_native_negative_identity_max_abs=maximum))
                if maximum>1e-6:raise RuntimeError(str(rows[-1]))
    a.write_new(a.OUT/'reflection_trajectory_check.json',dict(utc=a.utc(),checks=rows,
        interpretation='Increasing-CDF identity runs can equivalently be expressed using the historical survival-CDF algorithm with start -I, followed by a global output sign inversion. No source information is needed.',
        scope='Algebraic equivalence plus six small numerical checks; not a new performance comparison',
        source_sha256=a.sha(__file__)))
    print(rows)

if __name__=='__main__':main()

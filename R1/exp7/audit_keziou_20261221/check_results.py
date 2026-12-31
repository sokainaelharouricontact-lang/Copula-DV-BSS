import audit as a
from post_audit import verify_computation
from scipy.optimize import linear_sum_assignment
from experience_4.benchmark_utils import EPS

def main():
    verify_computation();cache={};checks=[]
    selection=a.read(a.OUT/'selection_frozen.json')
    assert selection['confirmation_has_not_started'] is True
    for stage,count in [('development',42),('confirmation',36)]:
        files=sorted((a.OUT/stage).glob('*.json'));assert len(files)==count
        for p in files:
            r=a.read(p);key=(r['D'],r['family'],r['seed'])
            if key not in cache:cache[key]=a.study.make_case(r['family'],r['tau'],r['D'],r['seed'])[0]
            sc=cache[key];states=a.np.load(p.with_suffix('.npz'))['states'];w=states[-1]
            assert len(states)==r['updates']+1
            s=sc['S_np'];x=sc['X_np'];y=(x-x.mean(0))@w.T
            yc=y-y.mean(0);ss=s-s.mean(0)
            corr=yc.T@ss/(a.np.linalg.norm(yc,axis=0)[:,None]*a.np.linalg.norm(ss,axis=0)[None,:])
            ix,jx=linear_sum_assignment(-a.np.abs(corr));perm=a.np.empty(r['D'],dtype=int);perm[jx]=ix
            yp=y[:,perm];alpha=(yp*s).sum(0)/((s*s).sum(0)+EPS)
            target=s*alpha;err=yp-target
            source_snr=10*a.np.log10(((target*target).mean(0)+EPS)/((err*err).mean(0)+EPS))
            snr=float(source_snr.mean())
            prod=a.np.abs(w@sc['A_eff_np']);d=r['D']
            amari=float(max(0.,((prod/(prod.max(1)[:,None]+EPS)).sum()-d+
                (prod/(prod.max(0)[None,:]+EPS)).sum()-d)/(2*d*(d-1)+EPS)))
            snr_error=abs(snr-r['final']['SNR_dB']);amari_error=abs(amari-r['final']['Amari'])
            assert snr_error<1e-6,(p,snr_error)
            assert amari_error<1e-12,(p,amari_error)
            if stage=='confirmation':
                assert r['utc']>selection['utc']
                if r['setting']['name']!='historical':assert r['setting']==selection['setting']
                assert r['seed'] not in a.PLAN['development_seeds']
            checks.append(dict(file=str(p.relative_to(a.BASE)),SNR_recalculation_abs_error=snr_error,
                Amari_recalculation_abs_error=amari_error,sourcewise_SNR_dB=source_snr.tolist()))
    a.write_new(a.OUT/'metrics_independent_check.json',dict(utc=a.utc(),fits_checked=len(checks),checks=checks,
        max_SNR_abs_error=max(r['SNR_recalculation_abs_error'] for r in checks),
        max_Amari_abs_error=max(r['Amari_recalculation_abs_error'] for r in checks),
        selection_precedes_confirmation=True,source_sha256=a.sha(__file__)))
    print('Independently checked',len(checks),'saved separators; max SNR error',max(r['SNR_recalculation_abs_error'] for r in checks))

if __name__=='__main__':main()

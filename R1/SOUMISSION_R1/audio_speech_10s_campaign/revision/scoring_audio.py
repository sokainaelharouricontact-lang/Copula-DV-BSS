import warnings
import sys
import numpy as np
from common_audio import originals, REMAIN

def score(w,scenario,bss=False):
    helpers,_,_=originals()
    s=scenario['S_np']; x=scenario['X_np']; a=scenario['A_eff_np']
    y=(x-x.mean(0))@w.T; old=helpers.evaluate_method('',y,w,s,a)
    perm=np.asarray(old['perm'],dtype=int); yy=y[:,perm]-y[:,perm].mean(0); ss=s-s.mean(0)
    target=ss*np.sum(ss*yy,axis=0)/np.maximum(np.sum(ss*ss,axis=0),1e-30)
    si=10*np.log10(np.maximum(np.sum(target**2,axis=0),1e-30)/np.maximum(np.sum((yy-target)**2,axis=0),1e-30))
    gain=w[perm]@a; desired=ss*np.diag(gain); interference=ss@gain.T-desired
    sir=10*np.log10(np.maximum(np.sum(desired**2,axis=0),1e-30)/np.maximum(np.sum(interference**2,axis=0),1e-30))
    alpha=np.sum(ss*yy,0)/np.maximum(np.sum(yy*yy,0),1e-30)
    mse=np.mean((ss-yy*alpha)**2,axis=0)
    signs=np.sign(np.sum(ss*yy,0)); preserved=bool(signs[0]==signs[1])
    row={'SNR_dB':float(old['SNR(dB)']),'SI_SDR_dB':float(si.mean()),'Amari':float(old['Amari']),
         'MSE_legacy':float(old['MSE']),'MSE_source_aligned':float(mse.mean()),'abs_r':float(old['|r|']),
         'SIR_linear_dB':float(sir.mean()),'condition_W':float(np.linalg.cond(w)),
         'alignment_preserves_gaussian':preserved,
         'SI_SDR_per_source':si.tolist(),'SIR_linear_per_source':sir.tolist(),'MSE_per_source':mse.tolist(),
         'permutation':perm.tolist(),'signs':signs.tolist(),'BSS_SDR_dB':None,'BSS_SIR_dB':None,'BSS_SAR_dB':None}
    if bss:
        sys.path.insert(0,str(REMAIN/'vendor'))
        import mir_eval
        if mir_eval.__version__!='0.8.2': raise RuntimeError('mir_eval 0.8.2 required')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',FutureWarning)
            sdr,sir_b,sar,p_b=mir_eval.separation.bss_eval_sources(ss.T,y.T,compute_permutation=True)
        row.update(BSS_SDR_dB=float(sdr.mean()),BSS_SIR_dB=float(sir_b.mean()),BSS_SAR_dB=float(sar.mean()),
                   BSS_SDR_per_source=sdr.tolist(),BSS_SIR_per_source=sir_b.tolist(),BSS_SAR_per_source=sar.tolist(),
                   BSS_permutation=p_b.tolist(),BSS_filter_length=512)
    return row

import time
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata, norm, kendalltau, spearmanr
from scipy.signal import hilbert
from common_audio import REMAIN, OUT, cfg, read, save, sha, originals

def load_sources(condition,pair,group='test'):
    folder='music_pairs' if condition=='natural_music' else 'audio_pairs'
    key='S' if condition=='natural_music' else condition.removeprefix('speech_')
    path=REMAIN/'data'/folder/f'{group}_{pair}.npz'
    with np.load(path,allow_pickle=False) as z: s=z[key].copy()
    if s.ndim!=2 or s.shape[1]!=2 or not np.isfinite(s).all() or min(s.std(0))<=0:
        raise ValueError('Invalid audio data: '+str(path))
    return s,sha(path)

def ranks(s):
    return rankdata(s,axis=0,method='average')/(len(s)+1.)

def fit_gaussian(samples):
    zz=[norm.ppf(ranks(s)) for s in samples]
    q=float(np.mean([np.mean(np.sum(z*z,axis=1)) for z in zz]))
    c=float(np.mean([np.mean(z[:,0]*z[:,1]) for z in zz]))
    def objective(r):
        return .5*(np.log1p(-r*r)+(q-2*r*c)/(1-r*r)-q)
    fit=minimize_scalar(objective,bounds=(-1+1e-6,1-1e-6),method='bounded',options={'xatol':1e-6})
    if not fit.success or not np.isfinite(fit.fun): raise RuntimeError('Gaussian calibration failed')
    return float(fit.x)

def make_scenario(job):
    helpers,_,_=originals()
    s,digest=load_sources(job['condition'],job['pair'],job['group'])
    from audio_mixing import make_audio_mixing_matrix
    mix_seed=int(job['seed'])
    a=make_audio_mixing_matrix(mix_seed,cond_max=12.)
    raw=s@a.T; scale=raw.std(0); x=(raw-raw.mean(0))/scale
    return {'S_np':s,'X_np':x,'A_eff_np':a/scale[:,None],'A_true_np':a,'input_sha256':digest,'mix_seed':mix_seed}

def calibrate():
    path=OUT/'calibration_references.json'
    if path.exists(): return read(path)
    rows={}
    for condition in cfg()['conditions']:
        t=time.perf_counter()
        arrays=[load_sources(condition,p,'calibration')[0] for p in range(2)]
        rows[condition]={'rho':fit_gaussian(arrays),'seconds':time.perf_counter()-t,
                         'calibration_inputs':[load_sources(condition,p,'calibration')[1] for p in range(2)]}
    save(path,rows)
    return rows

def dependence(s):
    envelope=np.column_stack([np.convolve(np.abs(hilbert(s[:,j])),np.ones(401)/401,mode='same') for j in range(2)])
    result={}
    for label,a in [('raw',s),('absolute',np.abs(s)),('envelope',envelope)]:
        result['kendall_'+label]=float(kendalltau(a[:,0],a[:,1]).statistic)
        result['spearman_'+label]=float(spearmanr(a[:,0],a[:,1]).statistic)
    return result

def reference_quality(s,rho):
    u=ranks(s); z=norm.ppf(u)
    logc=-.5*np.log1p(-rho*rho)-(rho*rho*(z*z).sum(1)-2*rho*z[:,0]*z[:,1])/(2*(1-rho*rho))
    rng=np.random.default_rng(2412244000)
    ref=norm.cdf(rng.multivariate_normal([0.,0.],[[1.,rho],[rho,1.]],size=100000))
    grid=np.linspace(.05,.95,19); errors=[]; independence=[]
    for a in grid:
        for b in grid:
            empirical=np.mean((u[:,0]<=a)&(u[:,1]<=b))
            model=np.mean((ref[:,0]<=a)&(ref[:,1]<=b))
            errors.append(empirical-model); independence.append(empirical-a*b)
    return {'gaussian_mean_log_density':float(logc.mean()),'gaussian_cdf_grid_rmse':float(np.sqrt(np.mean(np.square(errors)))),
            'independence_cdf_grid_rmse':float(np.sqrt(np.mean(np.square(independence)))),
            'cdf_reference_mc_samples':100000,'rho_test_diagnostic':fit_gaussian([s])}

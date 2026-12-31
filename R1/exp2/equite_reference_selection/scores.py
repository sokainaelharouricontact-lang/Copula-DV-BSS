from infra import *
from scipy.spatial.distance import pdist,cdist

@torch.no_grad()
def kernel_mean(u,v,chunk=512):
    u=torch.as_tensor(u,dtype=torch.float64,device='cuda');v=torch.as_tensor(v,dtype=torch.float64,device='cuda')
    vv=(v*v).sum(1)[None,:];total=torch.zeros((),dtype=torch.float64,device='cuda')
    for part in u.split(chunk):
        dist=torch.clamp((part*part).sum(1)[:,None]+vv-2*part@v.T,min=0.)
        for sigma in CFG['MMD_sigmas']:total+=torch.exp(-dist/(2*sigma*sigma)).sum()/len(CFG['MMD_sigmas'])
    return float(total.item()/(len(u)*len(v)))

def mmd(u,v,vv=None,uu=None):
    vv=kernel_mean(v,v) if vv is None else vv
    uu=kernel_mean(u,u) if uu is None else uu
    value=uu+vv-2*kernel_mean(u,v)
    if value < -1e-11:raise FloatingPointError('Negative biased MMD beyond roundoff')
    return float(max(0.,value))

def cpu_mmd(u,v):
    def mix(d):return sum(np.exp(-d/(2*s*s)).sum() for s in CFG['MMD_sigmas'])/len(CFG['MMD_sigmas'])
    uu=(2*mix(pdist(u,'sqeuclidean'))+len(u))/len(u)**2
    vv=(2*mix(pdist(v,'sqeuclidean'))+len(v))/len(v)**2
    return float(uu+vv-2*mix(cdist(u,v,'sqeuclidean'))/(len(u)*len(v)))

def grid_cached(seed,name,reference,bins):
    folder=OUT/'grids'/str(seed)/name;path=folder/f'{bins}.npz'
    if not path.exists():save_npz(path,q=target_grid(reference,bins))
    return load_npz(path)['q']

def reference_sample(seed,name,reference):
    path=OUT/'reference_samples'/str(seed)/(name+'.npz')
    if not path.exists():save_npz(path,u=reference.sample(4000,rng(seed,CFG['target_sample_stream'])))
    return load_npz(path)['u']

def rank_scores(u,grids,reference_sample,vv,uu=None):
    values={};times={}
    for bins,q in grids.items():
        started=time.perf_counter();edges=np.linspace(0,1,bins+1)
        prob=np.histogram2d(u[:,0],u[:,1],bins=[edges,edges])[0]/len(u);mask=prob>0
        values[f'KL{bins}']=float((prob[mask]*np.log(prob[mask]/q[mask])).sum());times[f'KL{bins}']=time.perf_counter()-started
        if bins==20:
            started=time.perf_counter();delta=(prob.cumsum(0).cumsum(1)-q.cumsum(0).cumsum(1))[:-1,:-1]
            values['CDF']=float(np.sqrt(np.mean(delta**2)));times['CDF']=time.perf_counter()-started
    started=time.perf_counter();values['MMD']=mmd(u,reference_sample,vv,uu);times['MMD']=time.perf_counter()-started
    if not np.isfinite(list(values.values())).all():raise FloatingPointError('Nonfinite independent selection score')
    return dict(values=values,seconds=times)

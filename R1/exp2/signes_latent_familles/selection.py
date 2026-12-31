import time
from shared import np,ref
from scipy.special import betainc
from scipy.integrate import quad
from scipy.stats import norm,t

def target_grid(target,bins=10):
    edges=np.linspace(0,1,bins+1);f,p=target.family,target.param
    if f=='beta':
        n=len(target.beta_ranks)
        delta=[np.diff(betainc(target.beta_ranks[:,j,None],n+1-target.beta_ranks[:,j,None],edges[None,:]),axis=1) for j in range(2)]
        q=delta[0].T@delta[1]/n
    elif f in ('gaussian','student_t4'):
        quant=norm.ppf(edges) if f=='gaussian' else t.ppf(edges,4)
        q=np.empty((bins,bins))
        for i in range(bins):
            for j in range(bins):
                def integrand(x):
                    scale=np.sqrt(1-p*p) if f=='gaussian' else np.sqrt((4+x*x)*(1-p*p)/5)
                    a,b=(quant[j]-p*x)/scale,(quant[j+1]-p*x)/scale
                    return (norm.cdf(b)-norm.cdf(a))*norm.pdf(x) if f=='gaussian' else (t.cdf(b,5)-t.cdf(a,5))*t.pdf(x,4)
                q[i,j]=quad(integrand,quant[i],quant[i+1],epsabs=2e-10,epsrel=2e-9)[0]
    else:
        u,v=np.meshgrid(edges,edges,indexing='ij');c=np.zeros_like(u)
        ok=(u>0)&(v>0);a,b=u[ok],v[ok]
        if f=='fgm':c[ok]=a*b*(1+p*(1-a)*(1-b))
        elif f=='clayton':c[ok]=(a**(-p)+b**(-p)-1)**(-1/p)
        elif f=='gumbel':c[ok]=np.exp(-((-np.log(a))**p+(-np.log(b))**p)**(1/p))
        elif f=='amh':c[ok]=a*b/(1-p*(1-a)*(1-b))
        else:raise ValueError(f)
        q=np.diff(np.diff(c,axis=0),axis=1)
    if np.min(q)<-1e-10 or abs(q.sum()-1)>1e-6:raise AssertionError('Invalid copula cell probabilities')
    q=np.maximum(q,1e-15);q/=q.sum()
    if np.max(abs(q.sum(0)-1/bins))>1e-6 or np.max(abs(q.sum(1)-1/bins))>1e-6:raise AssertionError('Nonuniform copula grid margins')
    return q

def validation_score(b,x_validation,q):
    started=time.perf_counter();u=ref.pseudo(x_validation@b.T);bins=len(q)
    prob=np.histogram2d(u[:,0],u[:,1],bins=[np.linspace(0,1,bins+1)]*2)[0]/len(u)
    mask=prob>0
    kl=float((prob[mask]*np.log(prob[mask]/q[mask])).sum())
    cdf=float(np.sqrt(np.mean((prob.cumsum(0).cumsum(1)[:-1,:-1]-q.cumsum(0).cumsum(1)[:-1,:-1])**2)))
    return dict(KL10=kl,CDF_RMSE_grid10=cdf,seconds=time.perf_counter()-started)

def choose(scores,names):return min(names,key=lambda name:scores[name]['KL10'])

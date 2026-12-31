from environment_remaining import *
from scipy.stats import rankdata, norm, laplace
from scipy.optimize import minimize_scalar
from statsmodels.distributions.copula.api import ClaytonCopula, StudentTCopula, GumbelCopula
from methodes import _copula_utils as cu


def ranks(y):
    return rankdata(np.asarray(y), axis=0)/(len(y)+1.)


def sample(size,d,family,param,rng):
    if family=='clayton':
        return ClaytonCopula(theta=param,k_dim=d).rvs(size,random_state=rng)
    if family=='student_t4':
        corr=np.full((d,d),param);np.fill_diagonal(corr,1.)
        return StudentTCopula(corr=corr,df=4,k_dim=d).rvs(size,random_state=rng)
    return cu.sample_copula_np(size,d,family,param,rng=rng)[0]


def negative(y,d,family,param,rng):
    if family in cu.SUPPORTED_COPULA_FAMILIES:
        return dv.build_negative_sample_copula(y,d,family,param,rng)
    u=torch.tensor(sample(len(y),d,family,param,rng),dtype=torch.float32,device=y.device)
    out=torch.empty_like(y)
    for j in range(d):
        order=torch.argsort(torch.argsort(u[:,j]));out[:,j]=torch.sort(y[:,j])[0][order]
    return out


def parameter(family,tau):
    if family=='clayton':return 2*tau/(1-tau)
    if family=='student_t4':return float(np.sin(np.pi*tau/2))
    return cu.copula_param_from_kendall_tau(family,tau)


def logpdf(u,family,param):
    if family=='gaussian':
        d=u.shape[1];z=norm.ppf(np.clip(u,1e-14,1-1e-14))
        logdet=(d-1)*np.log1p(-param)+np.log1p((d-1)*param)
        quad=np.sum(z*z,1)/(1-param)-param*np.sum(z,1)**2/((1-param)*(1+(d-1)*param))
        return -.5*(logdet+quad-np.sum(z*z,1))
    if family=='gumbel':return GumbelCopula(theta=param,k_dim=u.shape[1]).logpdf(u)
    if family=='amh':
        a,b=u.T;den=1-param*(1-a)*(1-b)
        num=1+param*(a+b+a*b-2)+param**2*(1-a)*(1-b)
        return np.log(num)-3*np.log(den)
    if family=='clayton':return ClaytonCopula(theta=param,k_dim=u.shape[1]).logpdf(u)
    if family=='student_t4':
        d=u.shape[1];r=np.full((d,d),param);np.fill_diagonal(r,1.)
        return StudentTCopula(corr=r,df=4,k_dim=d).logpdf(u)
    return np.log(np.clip(cu.copula_density_np(u,family,param),1e-300,None))


def fit_ranks(y,families=('fgm',)):
    u=ranks(y);d=y.shape[1];candidates=[];eps=1e-6
    if 'gaussian' in families:
        z=norm.ppf(u);z_sq=float(np.sum(z*z));z_sum_sq=float(np.sum(np.sum(z,1)**2))
    for family in families:
        if family=='fgm':bounds=(-1/(d*(d-1)/2)+eps,1/(d*(d-1)/2)-eps)
        elif family=='gaussian':bounds=(-1/(d-1)+eps,1-eps)
        elif family=='amh':
            if d!=2:continue
            bounds=(-1+eps,1-eps)
        elif family=='gumbel':bounds=(eps,1-eps)
        else:raise ValueError(family)
        def unpack(v):return 1/(1-v) if family=='gumbel' else v
        def fun(v):
            if family=='gaussian':
                logdet=(d-1)*np.log1p(-v)+np.log1p((d-1)*v)
                quad=z_sq/(1-v)-v*z_sum_sq/((1-v)*(1+(d-1)*v))
                return .5*(len(u)*logdet+quad-z_sq)
            with np.errstate(all='ignore'):a=logpdf(u,family,unpack(v))
            return -float(np.sum(a)) if np.isfinite(a).all() else 1e100
        fit=minimize_scalar(fun,bounds=bounds,method='bounded',options={'xatol':1e-6})
        candidates.append({'family':family,'param':unpack(float(fit.x)),
                           'nll':float(fit.fun),'aic':2+2*float(fit.fun),'success':bool(fit.success)})
    if len(families)>1:candidates.append({'family':'fgm','param':0.,'nll':0.,'aic':0.,'success':True})
    return min(candidates,key=lambda a:a['aic']),candidates


def direct_sources(n,d,seed,family,tau,profile='laplace_tanh'):
    rng=np.random.default_rng(seed);p=parameter(family,tau)
    u=np.clip(sample(n,d,family,p,rng),1e-12,1-1e-12)
    if profile=='bounded_uniform':s=2*u-1
    elif profile=='laplace_tanh':
        s=np.column_stack([laplace.ppf(u[:,j]) if j%2==0 else np.tanh(norm.ppf(u[:,j])) for j in range(d)])
    else:raise ValueError(profile)
    s=(s-s.mean(0))/s.std(0)
    from experience_4.benchmark_utils import make_dense_mixing_matrix
    a=make_dense_mixing_matrix(d,rng,cond_max=15.)
    x=s@a.T;scale=x.std(0);x=(x-x.mean(0))/scale
    return {'S_np':s,'X_np':x,'A_true_np':a,'A_eff_np':a/scale[:,None]},p

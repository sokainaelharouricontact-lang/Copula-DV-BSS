from common import *
import math,time
from copulas_remaining import negative,fit_ranks

def contrast(tp,tq,kind='DV'):
    tp=torch.clamp(tp,min=-8.,max=8.)
    tq=torch.clamp(tq,min=-8.,max=8.)
    if kind=='DV':return tp.mean()-torch.log(dv.clamp_exp_torch(tq).mean()+dv.EPS)
    if kind=='NWJ':return tp.mean()-torch.exp(tq-1.).mean()
    if kind=='InfoNCE_PQ':
        return (tp.reshape(-1)-torch.logaddexp(tp.reshape(-1),torch.logsumexp(tq.reshape(-1),dim=0))+math.log(tq.numel()+1)).mean()
    raise ValueError(kind)

def train(X,theta,method='DV',min_steps=800,target_seconds=0.,batch=1024,hidden=128,
          lr_k=1.,power_k=.8,device='cuda',max_steps=10000,torch_seed=42,copula_seed=1234,normalize_rows=True,family="fgm",joint_families=None):
    sync(device);wall_start=time.perf_counter();segment=wall_start
    n,d=X.shape
    is_kernel=method.startswith('Keziou')
    if is_kernel:
        xt=torch.as_tensor(np.asarray(X,dtype=np.float64),dtype=torch.float64,device=device)
        scale=xt.std(dim=0,unbiased=False).clamp_min(1e-8)
        x=kz._centreduit_t(xt)
        transform=np.diag(1/scale.cpu().numpy())
        B=torch.eye(d,dtype=torch.float64,device=device)
        y=x@B.T
        rng=torch.Generator(device=device);rng.manual_seed(torch_seed)
        critic=None
    else:
        xwhite,_,transform,_=whiten_observations_np(X,np.eye(d))
        torch.manual_seed(torch_seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(torch_seed)
        x=torch.tensor(xwhite.astype(np.float32),dtype=torch.float32,device=device)
        copula_rng=np.random.default_rng(copula_seed)
        critic=dv.DVTestFunction(d,hidden).to(device)
        B=torch.nn.Parameter(torch.eye(d,dtype=torch.float32,device=device))
        optT=torch.optim.Adam(critic.parameters(),lr=.001)
        optB=torch.optim.Adam([B],lr=.001)
        schT=torch.optim.lr_scheduler.MultiStepLR(optT,milestones=[300],gamma=.1)
        schB=torch.optim.lr_scheduler.MultiStepLR(optB,milestones=[300],gamma=.1)
    sync(device);elapsed=time.perf_counter()-segment
    records=[];matrices=[]
    def record(step,objective=None,grad=None,h=None,H=None):
        b=B.detach().cpu().numpy().astype(np.float64)
        singular=np.linalg.svd(b,compute_uv=False)
        row={'iteration':step,'method_seconds':elapsed,'objective':objective,
             'gradient_norm':grad,'sigma_min_B':float(singular[-1]),
             'condition_B':float(singular[0]/max(singular[-1],1e-300)), 'reference_family':family,'reference_param':float(theta)}
        if h is not None:
            for j in range(d):row[f'h{j+1}']=float(h[j]);row[f'H{j+1}']=float(H[j])
        records.append(row);matrices.append(b@transform)
    record(0)
    finite=True
    for step in range(1,max_steps+1):
        segment=time.perf_counter()
        if joint_families is not None:
            fit,_=fit_ranks((x@B.T).detach().cpu().numpy(),joint_families)
            family,theta=fit["family"],fit["param"]
        if is_kernel:
            with torch.no_grad():
                if method=='Keziou_mini' and batch<n:
                    idx=torch.randperm(n,generator=rng,device=device)[:batch]
                    xb=x.index_select(0,idx);yb=xb@B.T
                else:xb=x;yb=y
                h=kz._bandwidth_marginal_t(yb)
                u=kz._marginal_cdf_t(yb,h)
                H=kz._bandwidth_copula_t(u)
                gradient=kz._gradient_klm_t(yb,xb,h,H,theta_pair=theta,copula_family=family,copula_param=theta)
                mu=lr_k/(step**power_k)
                B=B-mu*gradient
                y=x@B.T
                objective=None
        else:
            xb=dv.sample_batch_torch(x,batch);yb=(xb@B.T).detach()
            neg=negative(yb,d,family,theta,copula_rng)
            value=contrast(critic(yb),critic(neg),method)
            optT.zero_grad(set_to_none=True);(-value).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(),5.);optT.step()
            for param in critic.parameters():param.requires_grad_(False)
            xb=dv.sample_batch_torch(x,batch);yb=xb@B.T
            neg=negative(yb,d,family,theta,copula_rng)
            value=contrast(critic(yb),critic(neg),method)
            optB.zero_grad(set_to_none=True);value.backward()
            gradient=B.grad.detach().clone()
            torch.nn.utils.clip_grad_norm_([B],5.);optB.step()
            with torch.no_grad():
                if normalize_rows:B.div_(torch.linalg.norm(B,dim=1,keepdim=True).clamp_min(1e-6))
            for param in critic.parameters():param.requires_grad_(True)
            schT.step();schB.step()
        sync(device);elapsed+=time.perf_counter()-segment
        finite=bool(torch.isfinite(B).all())
        if not finite:break
        objective=None if is_kernel else float(value.item())
        record(step,objective,float(torch.linalg.norm(gradient)),
               h.cpu().numpy() if is_kernel else None,H.cpu().numpy() if is_kernel else None)
        if step>=min_steps and elapsed>=target_seconds:break
    sync(device)
    return {'trace':pd.DataFrame(records),'W_history':np.stack(matrices),'wall_seconds':time.perf_counter()-wall_start,
            'method_seconds':elapsed,'finite':finite,'completed':finite and step>=min_steps and elapsed>=target_seconds,
            'critic_parameters':sum(p.numel() for p in critic.parameters()) if critic else 0,
            'critic':critic,'preprocess':transform,'B_final':B.detach().cpu().numpy()}

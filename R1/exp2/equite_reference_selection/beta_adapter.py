from infra import *
from scipy.special import betaln

class BetaDensity:
    def __init__(self, ranks, device='cuda', clip=1e-8, chunk=256):
        r=np.asarray(ranks,dtype=float);self.n=len(r);self.clip=clip;self.chunk=chunk
        self.a=torch.as_tensor(r-1,dtype=torch.float64,device=device)
        self.b=torch.as_tensor(self.n-r,dtype=torch.float64,device=device)
        self.normalizer=torch.as_tensor(betaln(r,self.n+1-r).sum(1),dtype=torch.float64,device=device)
    def evaluate(self,u,score=True):
        values=[];gradients=[]
        for part in u.split(self.chunk):
            v=part.clamp(self.clip,1-self.clip)
            logits=v.log()@self.a.T+torch.log1p(-v)@self.b.T-self.normalizer
            values.append(torch.logsumexp(logits,dim=1)-np.log(self.n))
            if score:
                weights=torch.softmax(logits,dim=1)
                gradients.append((weights@self.a)/v-(weights@self.b)/(1-v))
        return torch.cat(values),torch.cat(gradients) if score else None
    def survival_score(self,u,*args,**kwargs):
        return -self.evaluate(1-u)[1]

def module_for(reference):
    if reference.family!='beta':return lm.keziou_module(reference),None
    module=lm.private_module('keziou_method');density=BetaDensity(reference.beta_ranks)
    module._reference_log_density_score_t=density.survival_score
    return module,density

@torch.no_grad()
def fit(x_np,b0,reference,epochs=120,budget_seconds=None):
    torch.cuda.synchronize();outer=time.perf_counter()
    module,density=module_for(reference)
    raw=torch.as_tensor(x_np,dtype=torch.float64,device='cuda')
    std=raw.std(dim=0,unbiased=False).clamp_min(1e-8)
    x=module._centreduit_t(raw)
    b=torch.as_tensor(b0,dtype=torch.float64,device='cuda')*std[None,:]
    y=x@b.T;states=[np.asarray(b0).copy()];elapsed=[time.perf_counter()-outer]
    gradnorm=[];objective=[]
    for epoch in range(epochs):
        h=module._bandwidth_marginal_t(y);u=module._marginal_cdf_t(y,h);H=module._bandwidth_copula_t(u)
        grad=module._gradient_klm_t(y,x,h,H,theta_pair=0.,copula_family='gaussian',copula_param=0.)
        b=b-grad/((epoch+1)**.8);y=x@b.T
        torch.cuda.synchronize();duration=time.perf_counter()-outer
        states.append((b/std[None,:]).cpu().numpy().copy());elapsed.append(duration)
        gradnorm.append(float(torch.linalg.norm(grad)))
        if not np.isfinite(states[-1]).all() or not np.isfinite(gradnorm[-1]):raise FloatingPointError('Nonfinite Keziou iterate')
        if budget_seconds is not None and duration>budget_seconds:break
    index=len(states)-1 if budget_seconds is None else max(i for i,t in enumerate(elapsed) if t<=budget_seconds)
    return dict(B=states[index],B_history=np.asarray(states),elapsed=np.asarray(elapsed),gradnorm=np.asarray(gradnorm),
                selected_step=index,seconds=time.perf_counter()-outer,selected_seconds=elapsed[index],budget_seconds=budget_seconds,
                reference=reference.description(),source_inputs=False)

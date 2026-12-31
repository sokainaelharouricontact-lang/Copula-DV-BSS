from environment_remaining import *
from copulas_remaining import sample
import time


def train_many(Xs,param,family='fgm',steps=800,device='cuda',batch=1024,hidden=128):
    sync(device);start=time.perf_counter();r=len(Xs);n,d=Xs[0].shape
    assert all(x.shape==(n,d) for x in Xs)
    inputs=[];transforms=[]
    for xx in Xs:
        xw,_,q,_=whiten_observations_np(xx,np.eye(d));inputs.append(xw);transforms.append(q)
    torch.manual_seed(42)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
    x=torch.tensor(np.array(inputs).astype(np.float32),device=device)
    original=dv.DVTestFunction(d,hidden).to(device)
    linear=[layer for layer in original.modules() if isinstance(layer,torch.nn.Linear)]
    assert len(linear)==4
    weights=[torch.nn.Parameter(a.weight.detach()[None].repeat(r,1,1)) for a in linear]
    biases=[torch.nn.Parameter(a.bias.detach()[None,None].repeat(r,1,1)) for a in linear]
    critic_params=[p for pair in zip(weights,biases) for p in pair]
    b=torch.nn.Parameter(torch.eye(d,device=device)[None].repeat(r,1,1))
    ot=torch.optim.Adam(critic_params,lr=.001);ob=torch.optim.Adam([b],lr=.001)
    st=torch.optim.lr_scheduler.MultiStepLR(ot,[300],gamma=.1);sb=torch.optim.lr_scheduler.MultiStepLR(ob,[300],gamma=.1)
    rng=np.random.default_rng(1234);history=[[] for _ in range(r)];states=[[] for _ in range(r)]
    def critic(y):
        for j,(w,bias) in enumerate(zip(weights,biases)):
            y=torch.bmm(y,w.transpose(1,2))+bias
            if j<3:y=torch.relu(y)
        return y.clamp(-8.,8.)
    def draw():
        index=torch.randint(0,n,(min(batch,n),),device=device)
        return x.index_select(1,index)
    def negative(y):
        u=torch.tensor(sample(y.shape[1],d,family,param,rng),dtype=torch.float32,device=device)
        rank=torch.argsort(torch.argsort(u,dim=0),dim=0)
        return torch.gather(torch.sort(y,dim=1).values,1,rank[None].expand(r,-1,-1))
    def value(y):
        tq=critic(negative(y));tp=critic(y)
        return tp.mean(dim=(1,2))-torch.log(torch.exp(tq).mean(dim=(1,2))+dv.EPS)
    def clip(parameters):
        norms=torch.stack([torch.linalg.vector_norm(p.grad.reshape(r,-1),dim=1) for p in parameters],dim=1)
        factor=(5./(torch.linalg.vector_norm(norms,dim=1)+1e-6)).clamp(max=1.)
        for p in parameters:p.grad.mul_(factor.reshape((r,)+(1,)*(p.ndim-1)))
    def record(step,objective=None,gradient=None):
        sync(device);elapsed=time.perf_counter()-start
        arr=b.detach().cpu().numpy().astype(float)
        for j in range(r):
            s=np.linalg.svd(arr[j],compute_uv=False)
            history[j].append({'iteration':step,'method_seconds':np.nan,'shared_group_wall_seconds':elapsed,
                               'objective':None if objective is None else float(objective[j]),
                               'gradient_norm':None if gradient is None else float(gradient[j]),
                               'sigma_min_B':float(s[-1]),'condition_B':float(s[0]/max(s[-1],1e-300))})
            states[j].append(arr[j]@transforms[j])
    record(0)
    for step in range(1,steps+1):
        y=torch.bmm(draw(),b.transpose(1,2)).detach();objective=value(y)
        ot.zero_grad(set_to_none=True);(-objective.sum()).backward();clip(critic_params);ot.step()
        for p in critic_params:p.requires_grad_(False)
        y=torch.bmm(draw(),b.transpose(1,2));objective=value(y)
        ob.zero_grad(set_to_none=True);objective.sum().backward();grad=torch.linalg.vector_norm(b.grad.reshape(r,-1),dim=1).detach()
        clip([b]);ob.step()
        with torch.no_grad():b.div_(torch.linalg.norm(b,dim=2,keepdim=True).clamp_min(1e-6))
        for p in critic_params:p.requires_grad_(True)
        st.step();sb.step();record(step,objective.detach().cpu().numpy(),grad.cpu().numpy())
    return [{'trace':pd.DataFrame(history[j]),'W_history':np.stack(states[j]),'completed':True,'finite':True,
             'method_seconds':None,'wall_seconds':time.perf_counter()-start,'critic_parameters':sum(p.numel() for p in original.parameters()),
             'shared_group_size':r,'execution':'independent vectorized fixed-update fits; no individual runtime inference'} for j in range(r)]


def validate(device='cpu',steps=3):
    from extended_training import train as serial
    from copulas_remaining import direct_sources
    xs=[direct_sources(128,5,90000+i,'gumbel',.5)[0]['X_np'] for i in range(2)]
    many=train_many(xs,2.,family='gumbel',steps=steps,device=device)
    errors=[]
    for i in range(2):
        single=serial(xs[i],2.,family='gumbel',min_steps=steps,max_steps=steps,device=device)
        errors.append(float(np.max(np.abs(single['W_history']-many[i]['W_history']))))
    tolerance=2e-5 if steps==3 else 2e-3
    record={'device':device,'steps':steps,'max_W_errors':errors,'tolerance':tolerance,'passed':max(errors)<tolerance}
    save_json(RESULTS/f'vectorization_validation_{device}_{steps}.json',record);print(record)
    assert record['passed'],record

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--steps',type=int,default=3)
    a=p.parse_args();validate(a.device,a.steps)

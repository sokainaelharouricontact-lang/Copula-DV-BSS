from environment_remaining import *
import time


def power_whiten(z,r):
    z=z-z.mean(0);c=z.T@z/len(z);w=torch.zeros_like(c)
    for j in range(z.shape[1]):
        v=r[:,j:j+1]
        for _ in range(50):v=c@v;v=v/torch.linalg.norm(v)
        eigen=torch.linalg.norm(c@v);outer=v@v.T
        c=c-eigen*outer;w=w+outer/torch.sqrt(eigen)
    return z@w.T,w


def loss_all(net,z,permutations):
    terms=[]
    for i in range(z.shape[1]):
        rest=torch.cat([z[:,:i],z[:,i+1:]],1);single=z[:,i:i+1]
        perm=permutations[i]
        joint=torch.cat([single,rest],1);negative=torch.cat([single[perm],rest],1)
        terms.append(net(joint).mean()-torch.log(torch.exp(net(negative)).mean()))
    return sum(terms)


def train(X,seconds,device='cuda',max_estimator_steps=2001,seed=42):
    sync(device);start=time.perf_counter();segment=start;elapsed=0.
    torch.manual_seed(seed);np_rng=np.random.default_rng(seed)
    x=torch.tensor(np.asarray(X,dtype=np.float32),device=device);d=x.shape[1]
    encoder=torch.nn.Linear(d,d).to(device);torch.nn.init.xavier_uniform_(encoder.weight);torch.nn.init.zeros_(encoder.bias)
    r=torch.tensor(np_rng.normal(size=(d,d)).astype(np.float32),device=device)
    permutations=[torch.tensor(np.argsort(np_rng.permutation(len(x))),device=device) for _ in range(d)]
    layers=[]
    for j in range(7):
        layer=torch.nn.Linear(d if j==0 else 64,64).to(device)
        torch.nn.init.xavier_uniform_(layer.weight);torch.nn.init.constant_(layer.bias,.1);layers.append(layer)
        if j<6:layers.append(torch.nn.LeakyReLU(.2))
    net=torch.nn.Sequential(*layers).to(device)
    om=torch.optim.NAdam(net.parameters(),lr=.005);oe=torch.optim.NAdam(encoder.parameters(),lr=.005)
    rows=[];states=[];enc_steps=0
    def record(k):
        nonlocal segment,elapsed
        sync(device);elapsed+=time.perf_counter()-segment
        with torch.no_grad():_,white=power_whiten(encoder(x),r);w=(white@encoder.weight).cpu().numpy().astype(float)
        finite=np.isfinite(w).all()
        if finite:
            s=np.linalg.svd(w,compute_uv=False)
            rows.append({'iteration':enc_steps,'estimator_steps':k,'method_seconds':elapsed,'sigma_min_B':float(s[-1]),'condition_B':float(s[0]/max(s[-1],1e-300))});states.append(w)
        sync(device);segment=time.perf_counter();return finite
    finite=record(0)
    for k in range(max_estimator_steps):
        with torch.no_grad():z,_=power_whiten(encoder(x),r)
        value=-loss_all(net,z,permutations)+.0005*sum((p*p).sum() for p in net.parameters())
        om.zero_grad(set_to_none=True);value.backward();om.step()
        if k%7==0:
            for p in net.parameters():p.requires_grad_(False)
            z,_=power_whiten(encoder(x),r);objective=loss_all(net,z,permutations)
            oe.zero_grad(set_to_none=True);objective.backward();oe.step();enc_steps+=1
            for p in net.parameters():p.requires_grad_(True)
            finite=record(k+1)
            if not finite or elapsed>=seconds:break
    return {'trace':pd.DataFrame(rows),'W_history':np.stack(states),'finite':finite,
            'completed':finite,'method_seconds':elapsed,'wall_seconds':time.perf_counter()-start,'critic_parameters':sum(p.numel() for p in net.parameters())}


def validate():
    z=np.random.default_rng(889).normal(size=(200,3));r=np.random.default_rng(42).normal(size=(3,3))
    zc=z-z.mean(0);c=zc.T@zc/len(z);w=np.zeros((3,3))
    for j in range(3):
        v=r[:,j:j+1].copy()
        for _ in range(50):v=c@v;v/=np.linalg.norm(v)
        e=np.linalg.norm(c@v);o=v@v.T;c-=e*o;w+=o/np.sqrt(e)
    zz=torch.tensor(z,dtype=torch.float64,requires_grad=True)
    y,wt=power_whiten(zz,torch.tensor(r,dtype=torch.float64))
    err=float(np.max(np.abs(wt.detach().numpy()-w)));assert err<1e-10
    (y.sin().sum()).backward();assert torch.isfinite(zz.grad).all()
    save_json(RESULTS/'gbica_port_validation.json',{'power_whitening_numpy_max_error':err,'finite_autograd':True,
        'source':'https://github.com/wiskott-lab/gradient-based-ica-GrICA','framework_port_not_bitwise_TF1_replication':True,'passed':True})

if __name__=='__main__':validate()

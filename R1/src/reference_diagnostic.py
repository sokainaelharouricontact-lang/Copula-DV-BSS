from common import *
from training import contrast
import math,time,argparse

RHO=math.sin(math.pi*.30/2)
C0=np.array([[1.,RHO],[RHO,1.]])
SETTINGS=json.loads((ROOT/'protocol/reference_details.json').read_text())

def rotation(phi):
    c,s=torch.cos(phi),torch.sin(phi)
    return torch.stack([torch.stack([c,-s]),torch.stack([s,c])])

def exact(phi):
    p=torch.tensor(float(phi),dtype=torch.float64,requires_grad=True)
    M=rotation(p);C=torch.tensor(C0,dtype=torch.float64)
    cov=M@C@M.T
    sd=torch.sqrt(torch.diag(cov));corr=cov/(sd[:,None]*sd[None,:])
    value=.5*(torch.trace(torch.linalg.solve(C,corr))-2+torch.linalg.slogdet(C)[1]-torch.linalg.slogdet(corr)[1])
    grad=torch.autograd.grad(value,p)[0]
    return float(value),float(grad)

def validate_exact():
    errors=[]
    for degrees in (-75,-30,-15,0,15,30,75):
        p=math.radians(degrees);v,g=exact(p);eps=1e-5
        fd=(exact(p+eps)[0]-exact(p-eps)[0])/(2*eps)
        errors.append(abs(g-fd))
    assert max(errors)<1e-7
    assert abs(exact(0)[0])<1e-12
    L=np.linalg.cholesky(C0);preservation=[]
    for angle in np.linspace(-math.pi,math.pi,17):
        O=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        M=L@O@np.linalg.inv(L)
        preservation.append(float(np.max(np.abs(M@C0@M.T-C0))))
    assert max(preservation)<1e-12
    nodes,weights=np.polynomial.hermite.hermgauss(40)
    z=np.stack(np.meshgrid(nodes,nodes),axis=-1).reshape(-1,2)*math.sqrt(2)
    w=torch.tensor(np.outer(weights,weights).reshape(-1)/math.pi,dtype=torch.float64)
    base=torch.tensor(z@np.linalg.cholesky(C0).T,dtype=torch.float64)
    p0=math.pi/6;M0=rotation(torch.tensor(p0,dtype=torch.float64))
    c=torch.tensor(C0,dtype=torch.float64);cp=M0@c@M0.T
    ds=torch.diag(torch.sqrt(torch.diag(cp)));cq=ds@c@ds
    precision=torch.linalg.inv(cp)-torch.linalg.inv(cq)
    constant=.5*(torch.linalg.slogdet(cq)[1]-torch.linalg.slogdet(cp)[1])
    def optimal_critic(y):return constant-.5*torch.einsum('ni,ij,nj->n',y,precision,y)
    p=torch.tensor(p0,dtype=torch.float64,requires_grad=True);M=rotation(p)
    yp=base@M.T;yq=base*torch.sqrt(torch.diag(M@c@M.T))
    value=torch.sum(w*optimal_critic(yp))-torch.log(torch.sum(w*torch.exp(optimal_critic(yq))))
    derivative=torch.autograd.grad(value,p)[0]
    value_error=abs(float(value)-exact(p0)[0]);gradient_error=abs(float(derivative)-exact(p0)[1])
    assert value_error<1e-8 and gradient_error<1e-8
    result={'passed':True,'analytic_gradient_vs_central_difference_max_error':max(errors),
            'KL_at_true_coordinates':exact(0)[0],
            'nonidentifiability_covariance_preservation_max_error':max(preservation),
            'optimal_DV_critic_Gauss_Hermite_value_error':value_error,
            'optimal_DV_critic_Gauss_Hermite_gradient_error':gradient_error}
    dump(OUT/'reference/analytic_validation.json',result)
    print('ANALYTIC VALIDATION',result,flush=True)

def one_reference(degrees,seed):
    folder=OUT/'reference'/f'phi{degrees}_seed{seed}'
    if (folder/'summary.csv').exists() and (folder/'metadata.json').exists():
        metadata=json.loads((folder/'metadata.json').read_text())
        assert metadata['reference_protocol_sha256']==sha(ROOT/'protocol/reference_details.json'),'Reference protocol differs from cached result'
        return
    folder.mkdir(parents=True,exist_ok=True)
    angle=math.radians(degrees);truth,truegrad=exact(angle)
    device='cuda';np_rng=np.random.default_rng(seed)
    S=np_rng.multivariate_normal(np.zeros(2),C0,size=4000).astype(np.float32)
    st=torch.tensor(S,device=device)
    phi=torch.tensor(angle,device=device)
    y=st@rotation(phi).T
    torch.manual_seed(42+seed);torch.cuda.manual_seed_all(42+seed)
    model=dv.DVTestFunction(2,128).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[300],gamma=.1)
    rng=np.random.default_rng(1234+seed)
    losses=[];start=time.perf_counter()
    for step in range(800):
        batch=dv.sample_batch_torch(y,1024)
        ref=dv.build_negative_sample_copula(batch,2,'gaussian',RHO,rng)
        obj=contrast(model(batch),model(ref),'DV')
        opt.zero_grad(set_to_none=True);(-obj).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();scheduler.step()
        losses.append(float(obj))
    sync(device);train_seconds=time.perf_counter()-start
    for p in model.parameters():p.requires_grad_(False)
    chol=torch.tensor(np.linalg.cholesky(C0),dtype=torch.float32,device=device)
    covariance=torch.tensor(C0,dtype=torch.float32,device=device)
    samples=[]
    for size in SETTINGS['eval_batch_sizes']:
        generator=torch.Generator(device=device);generator.manual_seed(200000+seed*10000+size)
        evalrng=np.random.default_rng(300000+seed*10000+size)
        for repeat in range(SETTINGS['eval_repeats']):
            sources=torch.randn(size,2,device=device,generator=generator)@chol.T
            independent=torch.randn(size,2,device=device,generator=generator)@chol.T
            for mode in ('original_shared_rank_matching','independent_exact_gaussian_Q'):
                parameter=torch.tensor(angle,device=device,requires_grad=True)
                M=rotation(parameter);positive=sources@M.T
                if mode=='original_shared_rank_matching':
                    negative=dv.build_negative_sample_copula(positive,2,'gaussian',RHO,evalrng)
                else:
                    sigma=M@covariance@M.T
                    sd=torch.sqrt(torch.diag(sigma))
                    negative=independent*sd
                value=contrast(model(positive),model(negative),'DV')
                gradient=torch.autograd.grad(value,parameter)[0]
                samples.append({'angle_degrees':degrees,'seed':seed,'batch':size,'repeat':repeat,'reference_mode':mode,
                                'learned_objective':float(value),'learned_gradient':float(gradient),
                                'exact_KL':truth,'exact_gradient':truegrad})
    frame=pd.DataFrame(samples)
    frame['objective_error']=frame.learned_objective-frame.exact_KL
    frame['gradient_error']=frame.learned_gradient-frame.exact_gradient
    frame.to_csv(folder/'evaluation_batches.csv',index=False)
    summaries=[]
    for (size,mode),g in frame.groupby(['batch','reference_mode']):
        summaries.append({'angle_degrees':degrees,'seed':seed,'batch':int(size),'reference_mode':mode,
                          'exact_KL':truth,'exact_gradient':truegrad,'objective_mean':g.learned_objective.mean(),
                          'objective_sd':g.learned_objective.std(ddof=1),'objective_bias':g.objective_error.mean(),
                          'gradient_mean':g.learned_gradient.mean(),'gradient_sd':g.learned_gradient.std(ddof=1),
                          'gradient_bias':g.gradient_error.mean(),'gradient_rmse':np.sqrt(np.mean(g.gradient_error**2)),
                          'critic_steps':800,'train_seconds':train_seconds})
    pd.DataFrame(summaries).to_csv(folder/'summary.csv',index=False)
    np.savez_compressed(folder/'critic_trace.npz',objective=losses)
    torch.save(model.state_dict(),folder/'critic.pt')
    dump(folder/'metadata.json',{'oracle_diagnostic_only':True,'sources_used_to_train_separator':False,
                                'fixed_separator_angle':degrees,'seed':seed,'reference_protocol_sha256':sha(ROOT/'protocol/reference_details.json')})
    print('REFERENCE DONE',degrees,seed,'KL',round(truth,5),flush=True)

def landscapes():
    folder=OUT/'reference';folder.mkdir(exist_ok=True)
    if not (folder/'gaussian_landscape.csv').exists():
        rows=[]
        for a in np.linspace(-60,60,81):
            for b in np.linspace(-60,60,81):
                ar,br=np.deg2rad([a,b]);M=np.array([[np.cos(ar),np.sin(ar)],[np.sin(br),np.cos(br)]])
                if abs(np.linalg.det(M))<1e-6:continue
                cov=M@C0@M.T;sd=np.sqrt(np.diag(cov));corr=cov/sd[:,None]/sd[None,:]
                val=.5*(np.trace(np.linalg.solve(C0,corr))-2+np.linalg.slogdet(C0)[1]-np.linalg.slogdet(corr)[1])
                rows.append({'a_degrees':a,'b_degrees':b,'KL':val,'condition':np.linalg.cond(M)})
        pd.DataFrame(rows).to_csv(folder/'gaussian_landscape.csv',index=False)
    if not (folder/'fgm_empirical_landscape.csv').exists():
        scenario,theta,digest=data(2,0)
        s=torch.tensor(scenario['S_np'],dtype=torch.float64,device='cuda')
        rows=[]
        with torch.no_grad():
            for a in np.linspace(-60,60,17):
                for b in np.linspace(-60,60,17):
                    ar,br=np.deg2rad([a,b]);M=np.array([[np.cos(ar),np.sin(ar)],[np.sin(br),np.cos(br)]])
                    if abs(np.linalg.det(M))<1e-6:continue
                    y=s@torch.tensor(M,dtype=torch.float64,device='cuda').T
                    h=kz._bandwidth_marginal_t(y);u=kz._marginal_cdf_t(y,h);H=kz._bandwidth_copula_t(u)
                    density=kz._copula_density_t(u,H).clamp_min(kz.EPS)
                    target=kz._fgm_reference_density_t(u,theta).clamp_min(kz.EPS)
                    value=torch.log(density/target).mean()
                    rows.append({'a_degrees':a,'b_degrees':b,'empirical_KDE_criterion':float(value),
                                 'condition':float(np.linalg.cond(M)),'dataset_sha256':digest})
                print('FGM LANDSCAPE row',a,flush=True)
        pd.DataFrame(rows).to_csv(folder/'fgm_empirical_landscape.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--validate-only',action='store_true');args=parser.parse_args()
    validate_exact()
    if not args.validate_only:
        warm_cuda()
        for seed in SETTINGS['training_seeds']:
            for angle in SETTINGS['rotation_angles_degrees']:one_reference(angle,seed)
        landscapes()
        pd.concat([pd.read_csv(p) for p in (OUT/'reference').glob('phi*/summary.csv')],ignore_index=True).to_csv(OUT/'reference/summary.csv',index=False)

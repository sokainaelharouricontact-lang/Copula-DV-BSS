from study_common import *

def objective(net,y,negative):
    tj=torch.clamp(net(y),min=-8.,max=8.).mean()
    ti=torch.clamp(net(negative),min=-8.,max=8.)
    return tj-torch.log(dv.clamp_exp_torch(ti).mean()+dv.EPS)

def fit_separator(x,b0,seed,epochs=None,save_critics=False):
    cfg=CFG['training'];epochs=epochs or cfg['epochs']
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    xt=torch.tensor(x.astype(np.float32),device='cuda')
    net=dv.DVTestFunction(2,cfg['hidden']).cuda()
    b=torch.nn.Parameter(torch.tensor(b0,dtype=torch.float32,device='cuda'))
    opt_t=torch.optim.Adam(net.parameters(),lr=cfg['lr']);opt_b=torch.optim.Adam([b],lr=cfg['lr'])
    milestones=dv.build_training_milestones(epochs,cfg['milestones'])
    st=torch.optim.lr_scheduler.MultiStepLR(opt_t,list(milestones),gamma=cfg['gamma'])
    sb=torch.optim.lr_scheduler.MultiStepLR(opt_b,list(milestones),gamma=cfg['gamma'])
    generator=np.random.default_rng(seed+100000)
    trace=[];history=[];steps=[];critics=[]
    def snapshot(k):
        steps.append(k);history.append(b.detach().cpu().numpy().copy())
        if save_critics:critics.append({key:v.detach().cpu().numpy().copy() for key,v in net.state_dict().items()})
    snapshot(0);sync();started=time.perf_counter()
    for epoch in range(epochs):
        xb=dv.sample_batch_torch(xt,cfg['batch']);yb=(xb@b.T).detach()
        neg=dv.build_negative_sample_copula(yb,2,'fgm',.9,generator)
        value=objective(net,yb,neg)
        opt_t.zero_grad(set_to_none=True);(-value).backward()
        tg=torch.nn.utils.clip_grad_norm_(net.parameters(),5.0);opt_t.step()
        for param in net.parameters():param.requires_grad_(False)
        xb=dv.sample_batch_torch(xt,cfg['batch']);yb=xb@b.T
        neg=dv.build_negative_sample_copula(yb,2,'fgm',.9,generator)
        value=objective(net,yb,neg)
        opt_b.zero_grad(set_to_none=True);value.backward()
        gradient=b.grad.detach().clone()
        tangent=gradient-(gradient*b.detach()).sum(dim=1,keepdim=True)*b.detach()/b.detach().square().sum(dim=1,keepdim=True)
        bg=torch.nn.utils.clip_grad_norm_([b],5.0);opt_b.step()
        with torch.no_grad():b.div_(torch.linalg.norm(b,dim=1,keepdim=True).clamp_min(1e-6))
        for param in net.parameters():param.requires_grad_(True)
        st.step();sb.step()
        trace.append([epoch+1,float(value.item()),float(bg.item()),float(tangent.norm().item()),float(tg.item()),opt_b.param_groups[0]['lr']])
        if (epoch+1)%cfg['snapshot_every']==0 or epoch+1==epochs:snapshot(epoch+1)
    sync();elapsed=time.perf_counter()-started
    result=dict(B=b.detach().cpu().numpy().astype(np.float64),trace=np.array(trace),B_history=np.array(history),steps=np.array(steps),seconds=elapsed)
    if save_critics:
        result['critics']={key:np.stack([state[key] for state in critics]) for key in critics[0]}
    if not np.isfinite(result['B']).all() or not np.isfinite(result['trace']).all():raise FloatingPointError('Nonfinite separator/trace')
    return result

def current_critic_dv(x,b,critic_arrays,index,seed):
    net=dv.DVTestFunction(2,CFG['training']['hidden']).cuda()
    net.load_state_dict({k:torch.as_tensor(v[index],device='cuda') for k,v in critic_arrays.items()})
    with torch.no_grad():
        y=torch.as_tensor(x@b.T,dtype=torch.float32,device='cuda')
        negative=dv.build_negative_sample_copula(y,2,'fgm',.9,rng(seed,90))
        return float(objective(net,y,negative).item())

def fixed_critic(u_fit,u_test,seed,epochs=None):
    cfg=CFG['fixed_critic'];epochs=epochs or cfg['epochs']
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=dv.DVTestFunction(2,cfg['hidden']).cuda()
    fit=torch.tensor(u_fit,dtype=torch.float32,device='cuda')
    test=torch.tensor(u_test,dtype=torch.float32,device='cuda')
    generator=rng(seed,100)
    target_test=torch.tensor(fgm(len(u_test),seed,101),dtype=torch.float32,device='cuda')
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'])
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[m for m in cfg['milestones'] if m<epochs],gamma=.1)
    trace=[];sync();started=time.perf_counter()
    for k in range(epochs):
        u=dv.sample_batch_torch(fit,cfg['batch'])
        target=torch.tensor(sample_copula_np(len(u),2,'fgm',.9,rng=generator)[0],dtype=torch.float32,device='cuda')
        value=objective(net,u,target)
        opt.zero_grad(set_to_none=True);(-value).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();scheduler.step()
        trace.append(float(value.item()))
    with torch.no_grad():
        dv_test=float(objective(net,test,target_test).item())
        dv_fit=float(objective(net,fit,target_test).item())
    sync()
    if not np.isfinite([dv_test,dv_fit]+trace).all():raise FloatingPointError('Nonfinite fixed critic')
    return dict(DV_test=dv_test,DV_fit=dv_fit,seconds=time.perf_counter()-started,trace=np.array(trace)),net

from environment_remaining import *
import ast,inspect,time,types,importlib
from methodes.fastica_method import run_fastica
from methodes.jade_method import run_jade


class Recorder:
    def __init__(self,method,transform,device,start,limit):
        self.method=method;self.transform=transform;self.device=device
        self.segment=start;self.elapsed=0.;self.limit=limit;self.rows=[];self.states=[]
        self.module_parameters={};self.critic_parameters=0

    def capture(self,step,scope):
        sync(self.device);self.elapsed+=time.perf_counter()-self.segment
        with torch.no_grad():
            if self.method=='DVICA':b=scope['B_mat'].detach()
            elif self.method=='ANICA':
                from methodes.anica_method import compute_global_z_stats
                model=scope['model'];x=scope['X_tensor']
                _,std=compute_global_z_stats(model,x,len(x))
                b=model.encoder.weight/std.T.clamp_min(1e-8)
            else:
                model=scope['model'] if self.method=='DDICA' else scope['encoder']
                x=scope['X_tensor'];z=model.linear(x);zc=z-z.mean(0)
                eps=1e-8 if self.method=='DDICA' else 1e-6
                reg=model.whiten_reg if self.method=='DDICA' else model.whitening.reg
                cov=zc.T@zc/(len(z)-1+(1e-8 if self.method=='DDICA' else 0))
                e,v=torch.linalg.eigh(cov+reg*torch.eye(z.shape[1],device=z.device))
                whitening=v@torch.diag(e.clamp_min(eps).rsqrt())@v.T
                b=whitening.T@model.linear.weight
            w=b.cpu().numpy().astype(np.float64)
        s=np.linalg.svd(w,compute_uv=False)
        self.rows.append({'iteration':step,'method_seconds':self.elapsed,
                          'sigma_min_B':float(s[-1]),'condition_B':float(s[0]/max(s[-1],1e-300))})
        self.states.append(w@self.transform)
        sync(self.device);self.segment=time.perf_counter()
        return self.elapsed>=self.limit

    def ready(self,scope):
        self.capture(0,scope)
        self.module_parameters={name:sum(p.numel() for p in value.parameters()) for name,value in scope.items() if isinstance(value,torch.nn.Module)}
        if 'disc' in scope:self.critic_parameters=sum(p.numel() for p in scope['disc'].parameters())
        sync(self.device);self.segment=time.perf_counter()
    def step(self,step,scope):return self.capture(step,scope)


def instrument(module,function,recorder,full_observations=True):
    src=inspect.getsource(module);tree=ast.parse(src)
    fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==function)
    loop=next(n for n in fun.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='step')
    index=fun.body.index(loop)
    fun.body.insert(index,ast.parse('_r1_observer.ready(locals())').body[0])
    loop.body.extend(ast.parse('if _r1_observer.step(step,locals()):\n    break').body)
    ast.fix_missing_locations(tree)
    namespace={'__name__':module.__name__+'_r1_instrumented','__package__':'methodes','_r1_observer':recorder}
    exec(compile(tree,inspect.getfile(module)+' [R1 clock hooks]','exec'),namespace)
    if full_observations and 'split_train_val_tensors' in namespace:
        original_split=namespace['split_train_val_tensors']
        def no_unused_validation(X_tensor,S_np,*args,**kwargs):
            if S_np is None:return X_tensor,X_tensor,None
            return original_split(X_tensor,S_np,*args,**kwargs)
        namespace['split_train_val_tensors']=no_unused_validation
    return namespace[function]


def neural(X,method,device='cuda',seconds=16.62156520132,num_epochs=None,full_observations=True):
    if method=='DVICA':
        from standard_training import train as standard_train
        return standard_train(X,0.,device=device,
            min_steps=num_epochs if np.isinf(seconds) and num_epochs is not None else 1,
            max_steps=8000 if num_epochs is None else num_epochs,
            target_seconds=0. if np.isinf(seconds) else seconds)
    if method=='GBICA' and X.shape[1]!=2:raise ValueError('Original local GB-ICA objective is bivariate')
    names={'DVICA':'dv_ica','ANICA':'anica','DDICA':'ddica','GBICA':'gb_ica'}
    key=names[method];mod=importlib.import_module('methodes.'+key+'_method')
    sync(device);start=time.perf_counter()
    x,_,transform,_=whiten_observations_np(X,np.eye(X.shape[1]))
    rec=Recorder(method,transform,device,start,seconds)
    func=instrument(mod,'run_'+key,rec,full_observations)
    kwargs={'device':device,'S_np':None,'verbose':False}
    if method!='DDICA':kwargs.update(return_best=False)
    if num_epochs is not None:kwargs['num_epochs']=num_epochs
    result=func(x,**kwargs)
    sync(device);post=time.perf_counter()-rec.segment
    return {'trace':pd.DataFrame(rec.rows),'W_history':np.stack(rec.states),
            'finite':bool(np.isfinite(rec.states[-1]).all()),'completed':True,
            'method_seconds':rec.elapsed,'wall_seconds':time.perf_counter()-start,
            'postprocessing_seconds':post,'critic_parameters':rec.critic_parameters,'module_parameter_counts':rec.module_parameters,'original_result':result,
            'transform':transform}


def classical(X,method,seed=0):
    start=time.perf_counter()
    if method=='FastICA':result=run_fastica(X,random_state=seed,max_iter=2000)
    elif method=='JADE':result=run_jade(X)
    elif method=='AMUSE':
        x,_,t,_=whiten_observations_np(X,np.eye(X.shape[1]))
        lag=x[1:].T@x[:-1]/(len(x)-1);_,v=np.linalg.eigh((lag+lag.T)/2)
        w=v[:,::-1].T@t;result={'W':w,'Y':(X-X.mean(0))@w.T}
    else:raise ValueError(method)
    return result,time.perf_counter()-start

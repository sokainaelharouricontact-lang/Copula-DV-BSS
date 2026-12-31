from r41_common import *
from scipy.special import roots_legendre,ndtr,ndtri
from scipy.stats import kendalltau
from beta_adapter import BetaDensity
SCORES=module_path('_r41_frozen_scores',BASE.parent/'equite_reference_selection/scores.py')
def nodes(order):
    x,w=roots_legendre(order);return (x+1)/2,w/2
def log_density(t,u):
    if t.family=='beta':
        with torch.no_grad():return BetaDensity(t.beta_ranks).evaluate(torch.as_tensor(u,dtype=torch.float64,device='cuda'),score=False)[0].cpu().numpy()
    return ref.logpdf(u,t.family,t.param)
def cdf(t,points,order=128):
    u,v=np.asarray(points).T;p=t.param
    if t.family=='fgm':return u*v*(1+p*(1-u)*(1-v))
    if t.family=='amh':return u*v/(1-p*(1-u)*(1-v))
    if t.family=='independence':return u*v
    assert t.family=='gaussian'
    n,w=nodes(order);values=[]
    for start in range(0,len(u),256):
        a=u[start:start+256];b=v[start:start+256]
        values.extend(a*(ndtr((ndtri(b)[:,None]-p*ndtri(a[:,None]*n))/np.sqrt(1-p*p))@w))
    return np.asarray(values)
def density_values(order):
    n,w=nodes(order);u,v=np.meshgrid(n,n,indexing='ij');points=np.column_stack((u.ravel(),v.ravel()))
    logs={k:log_density(target(CFG['a_seeds'][0],k)[0],points).reshape(order,order) for k in CFG['a_targets']}
    return n,w,points,logs
def population_mmd(order):
    n,w,points,logs=density_values(order);p=np.exp(logs['fgm_exact']);weights=np.outer(w,w);rows=[]
    for kind,lq in logs.items():
        delta=(p-np.exp(lq))*weights;total=0.
        for sigma in CFG['MMD_sigmas']:
            k=np.exp(-((n[:,None]-n[None,:])**2)/(2*sigma*sigma))
            total+=float(np.sum(delta*(k@delta@k.T)))/len(CFG['MMD_sigmas'])
        assert total>=-1e-12
        rows.append(dict(target=kind,order=order,MMD_squared=max(0.,total)))
    return rows
def numerical_smoke():
    x=rng(1899500000,980).uniform(.01,.99,(37,2));y=rng(1899500000,981).uniform(.01,.99,(43,2))
    gpu_cpu_error=abs(SCORES.mmd(x,y)-SCORES.cpu_mmd(x,y));assert gpu_cpu_error<1e-10
    assert np.allclose(hist(x,10),np.histogram2d(*x.T,bins=[np.linspace(0,1,11)]*2)[0]/len(x))
    for kind in CFG['a_targets']:
        t,_=target(CFG['a_seeds'][0],kind);q=OLD.grid(t,10);points=np.array([[.2,.4],[.7,.8]])
        exact=cdf(t,points,256);truth=np.array([q[:2,:4].sum(),q[:7,:8].sum()]);assert max(abs(exact-truth))<2e-6
    m32=population_mmd(32);m64=population_mmd(64)
    assert max(abs(a['MMD_squared']-b['MMD_squared']) for a,b in zip(m32,m64))<2e-5
    return dict(MMD_CPU_GPU_absolute_error=gpu_cpu_error,histogram_parity=True,CDF_analytic_grid_parity=True,MMD_quadrature_parity=True)
def density_report(folder):
    folder.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[];cdfrows=[];mmdrows=[]
    for order in (128,256):
        n,w,points,logs=density_values(order);weights=np.outer(w,w);lp=logs['fgm_exact'];p=np.exp(lp)
        for kind,lq in logs.items():
            q=np.exp(lq);mix=np.logaddexp(lp,lq)-np.log(2);t,_=target(CFG['a_seeds'][0],kind)
            row=dict(target=kind,order=order,parameter=t.param,Kendall=0. if kind=='independence' else .2,integral=float(np.sum(weights*q)),KL_true_to_reference=float(np.sum(weights*p*(lp-lq))),KL_reference_to_true=float(np.sum(weights*q*(lq-lp))),JS=float(.5*np.sum(weights*(p*(lp-mix)+q*(lq-mix)))),Hellinger_squared=float(.5*np.sum(weights*(np.sqrt(p)-np.sqrt(q))**2)),TV=float(.5*np.sum(weights*abs(p-q))),L2_squared=float(np.sum(weights*(p-q)**2)),marginal_error=float(max(abs(q@w-1).max(),abs(w@q-1).max())))
            assert abs(row['integral']-1)<.001 and row['marginal_error']<.01;rows.append(row)
    for order in (64,128):
        n,w=nodes(order);u,v=np.meshgrid(n,n,indexing='ij');points=np.column_stack((u.ravel(),v.ravel()));weight=np.outer(w,w).ravel();truth=cdf(target(CFG['a_seeds'][0],'fgm_exact')[0],points)
        for kind in CFG['a_targets']:
            delta=cdf(target(CFG['a_seeds'][0],kind)[0],points,order*2)-truth
            cdfrows.append(dict(target=kind,order=order,gaussian_inner_order=order*2,CDF_L2_RMSE=float(np.sqrt(weight@(delta*delta))),CDF_max_sampled=float(abs(delta).max())))
    for order in (32,64,128):mmdrows.extend(population_mmd(order))
    I.csv_new(folder/'density_quadrature.csv',rows);I.csv_new(folder/'cdf_quadrature.csv',cdfrows);I.csv_new(folder/'mmd_quadrature.csv',mmdrows)
    summary=[]
    for kind in CFG['a_targets']:
        lo=next(r for r in rows if r['target']==kind and r['order']==128);hi=next(r for r in rows if r['target']==kind and r['order']==256)
        c=[r for r in cdfrows if r['target']==kind];m=[r for r in mmdrows if r['target']==kind]
        summary.append(dict(**hi,CDF_RMSE=c[-1]['CDF_L2_RMSE'],CDF_max_sampled=c[-1]['CDF_max_sampled'],MMD_squared=m[-1]['MMD_squared'],KL_resolution_error=abs(hi['KL_true_to_reference']-lo['KL_true_to_reference']),CDF_resolution_error=abs(c[-1]['CDF_L2_RMSE']-c[-2]['CDF_L2_RMSE']),MMD_resolution_error=abs(m[-1]['MMD_squared']-m[-2]['MMD_squared'])))
    I.csv_new(folder/'density_summary.csv',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    v=np.linspace(.005,.995,151);u,z=np.meshgrid(v,v,indexing='ij');points=np.column_stack((u.ravel(),z.ravel()))
    arrays={k:np.exp(log_density(target(CFG['a_seeds'][0],k)[0],points)).reshape(151,151) for k in CFG['a_targets']}
    save_npz(folder/'density_grids.npz',coordinates=v,**arrays)
    titles=['FGM correcte','Gaussienne','AMH','Indépendance']
    fig,axes=plt.subplots(1,4,figsize=(14,3.7),constrained_layout=True)
    for ax,kind,title in zip(axes,CFG['a_targets'],titles):
        im=ax.pcolormesh(v,v,arrays[kind].T,norm=LogNorm(.05,10),cmap='viridis',shading='auto');ax.set(title=title,xlabel='u1',ylabel='u2',aspect='equal')
    fig.colorbar(im,ax=axes,label='Densité, échelle log commune');fig.savefig(folder/'densities.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True);lim=max(abs(arrays[k]-arrays['fgm_exact']).max() for k in CFG['a_targets'][1:])
    for ax,kind,title in zip(axes,CFG['a_targets'][1:],titles[1:]):
        im=ax.pcolormesh(v,v,(arrays[kind]-arrays['fgm_exact']).T,cmap='coolwarm',vmin=-lim,vmax=lim,shading='auto');ax.set(title=title,xlabel='u1',ylabel='u2',aspect='equal')
    fig.colorbar(im,ax=axes,label='Densité de référence moins FGM');fig.savefig(folder/'density_differences.png',dpi=170);plt.close(fig)
    write(folder/'audit.json',dict(ok=True,seconds=time.perf_counter()-start,clip=1e-8,quadrature_domain='full unit square',plot_domain=[.005,.995],MMD_sigmas=CFG['MMD_sigmas']))
    return summary
def quality_b(folder):
    rows=[];calrows=[];taus=[];start=time.perf_counter()
    for seed in CFG['b_seeds']:
        r,z=calibration(seed);assessment=sources(seed,205);u=ref.pseudo(assessment);uu=SCORES.kernel_mean(u,u)
        for c in r['candidates']:calrows.append(dict(seed=seed,selected=c['family']==r['selected']['family'],selected_AIC=c['family']==r['aic_selected']['family'],FGM_parameter_error=c['parameter']-.9 if c['family']=='fgm' else None,**c))
        for split,s in [('calibration_fit',z['fit']),('calibration_validation',z['validation']),('assessment',assessment),('test',test_sources(seed))]:
            taus.append(dict(seed=seed,split=split,Kendall=float(kendalltau(*s.T).statistic),absolute_Kendall=float(kendalltau(*abs(s).T).statistic)))
        for kind in CFG['b_targets']:
            t,_=target(seed,kind);v=t.sample(4000,rng(seed,831));row=dict(seed=seed,target=kind,family=t.family,parameter=t.param,mean_logpdf=float(log_density(t,u).mean()),MMD_squared=SCORES.mmd(u,v,uu=uu))
            for bins in (10,20,30):
                q=load_npz(selection_path(seed,kind).parent/f'grid{bins}.npz')['q'];p=hist(u,bins);row[f'KL{bins}']=kl(p,q)
                if bins==20:row['CDF_RMSE']=float(np.sqrt(np.mean((p.cumsum(0).cumsum(1)-q.cumsum(0).cumsum(1))[:-1,:-1]**2)))
            rows.append(row)
        print(utc(),'REFERENCE QUALITY',seed,flush=True)
    I.csv_new(folder/'reference_quality_individual.csv',rows);I.csv_new(folder/'calibration_candidates.csv',calrows);I.csv_new(folder/'b_source_Kendall.csv',taus)
    write(folder/'reference_quality_timing.json',dict(seconds=time.perf_counter()-start));return rows
def b_for_angles(base,angles1,angles2):
    angles=base+np.deg2rad([angles1,angles2]);return np.column_stack((np.cos(angles),np.sin(angles)))
def angle_surface(x,base,a1,a2,grids):
    projections=[]
    for row,angles in enumerate((a1,a2)):
        aa=base[row]+np.deg2rad(angles);y=x@np.row_stack((np.cos(aa),np.sin(aa)))
        projections.append(ref.pseudo(y))
    surfaces={f'{kind}_KL{bins}':np.full((len(a1),len(a2)),np.nan) for kind in CFG['a_targets'] for bins in (10,20,30)}
    indexes={(j,b):np.minimum((projections[j]*b).astype(int),b-1) for j in (0,1) for b in (10,20,30)}
    for i,aa in enumerate(a1):
        for j,bb in enumerate(a2):
            if abs(np.sin(base[1]-base[0]+np.deg2rad(bb-aa)))<1e-6:continue
            for bins in (10,20,30):
                p=np.bincount(indexes[0,bins][:,i]*bins+indexes[1,bins][:,j],minlength=bins*bins).reshape(bins,bins)/len(x)
                for kind in CFG['a_targets']:surfaces[f'{kind}_KL{bins}'][i,j]=kl(p,grids[kind,bins])
    return surfaces
def diagnostics_a(folder):
    start=time.perf_counter();folder.mkdir(parents=True,exist_ok=False);rows=[];land=[];taus=[];coarse=np.arange(-180.,180.,5.);local=np.arange(-5.,5.0001,.5)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for seed in CFG['a_seeds']:
        check();d,_=prepare(seed);s=sources(seed,206);x=(s@d['A'].T-d['center'])@d['P'].T;s2=sources(seed,207);x2=(s2@d['A'].T-d['center'])@d['P'].T
        true=np.linalg.inv(d['P']@d['A']);true/=np.linalg.norm(true,axis=1,keepdims=True);base=np.arctan2(true[:,1],true[:,0]);grids={}
        for split,ss in [('diagnostic',s),('diagnostic_check',s2),('test',test_sources(seed))]:taus.append(dict(seed=seed,split=split,Kendall=float(kendalltau(*ss.T).statistic)))
        matrices={'true_native':true,'initial_identity':np.eye(2),'initial_fastica':d['B0_fastica']};final_reference={}
        for name,perm,sign in specs():matrices['true_oracle_'+name]=true[perm]*np.asarray(sign)[:,None]
        for kind in CFG['a_targets']:
            for bins in (10,20,30):grids[kind,bins]=load_npz(OLD.OUT/'cases'/kind/str(seed)/f'grid{bins}.npz')['q']
            sel=read(OLD.OUT/'cases'/kind/str(seed)/'selection.json')['choices']['30']
            for strategy,name in [('identity','identity'),('signaware',sel)]:
                r,z=get_fit('a',seed,kind,name);label=f'final_{kind}_{strategy}';matrices[label]=z['B'];final_reference[label]=kind
        for kind in CFG['a_targets']:
            t,_=target(seed,kind);v=t.sample(4000,rng(seed,832));vv=SCORES.kernel_mean(v,v)
            for label,b in matrices.items():
                u=ref.pseudo(x@b.T);record=dict(seed=seed,reference=kind,separator=label,oracle_diagnostic_only=label.startswith('true'),MMD_squared=None)
                for bins in (10,20,30):
                    p=hist(u,bins);q=grids[kind,bins];record[f'KL{bins}']=kl(p,q)
                    if bins==20:record['CDF_RMSE']=float(np.sqrt(np.mean((p.cumsum(0).cumsum(1)-q.cumsum(0).cumsum(1))[:-1,:-1]**2)))
                if label in ('true_native','initial_identity','initial_fastica') or final_reference.get(label)==kind:record['MMD_squared']=SCORES.mmd(u,v,vv=vv)
                rows.append(record)
        surface=angle_surface(x,base,coarse,coarse,grids);truth_surface=angle_surface(x,base,local,local,grids)
        save_npz(folder/f'{seed}_global.npz',angles=coarse,base_angles_rad=base,**surface)
        save_npz(folder/f'{seed}_near_true.npz',angles=local,base_angles_rad=base,**truth_surface)
        for kind in CFG['a_targets']:
            index=np.unravel_index(np.nanargmin(surface[kind+'_KL30']),surface[kind+'_KL30'].shape);center=(coarse[index[0]],coarse[index[1]])
            a1=center[0]+local;a2=center[1]+local;fine=angle_surface(x,base,a1,a2,grids);key=kind+'_KL30';ii=np.unravel_index(np.nanargmin(fine[key]),fine[key].shape)
            offset=(a1[ii[0]],a2[ii[1]]);b=b_for_angles(base,*offset);m=metrics(s2,b,d)
            save_npz(folder/f'{seed}_{kind}_refined.npz',angles1=a1,angles2=a2,**fine)
            q=grids[kind,30];native_check=kl(hist(ref.pseudo(x2@true.T),30),q);minimum_check=kl(hist(ref.pseudo(x2@b.T),30),q)
            distance=min(float(np.sqrt(np.mean(np.rad2deg(np.arccos(np.clip(abs(np.sum(b*true[list(perm)],axis=1)),0,1)))**2))) for perm in ((0,1),(1,0)))
            land.append(dict(seed=seed,reference=kind,offset1_degrees=float(offset[0]),offset2_degrees=float(offset[1]),aligned_angular_RMS_degrees=distance,KL30_min_train_diagnostic=float(fine[key][ii]),KL30_true_train_diagnostic=kl(hist(ref.pseudo(x@true.T),30),q),KL30_min_check=minimum_check,KL30_true_check=native_check,check_difference_min_minus_true=minimum_check-native_check,SNR_diagnostic_min=m['SNR_dB'],Amari_diagnostic_min=m['Amari']))
        if seed in CFG['diagnostic_seeds_for_figures']:
            fig,axes=plt.subplots(1,4,figsize=(15,4),constrained_layout=True)
            for ax,kind in zip(axes,CFG['a_targets']):
                values=surface[kind+'_KL30'];im=ax.pcolormesh(coarse,coarse,values.T,cmap='viridis',shading='auto',vmin=np.nanmin(values),vmax=np.nanpercentile(values,95));ax.plot(0,0,'r+',markersize=10)
                rr=land[-4+CFG['a_targets'].index(kind)];ax.plot((rr['offset1_degrees']+180)%360-180,(rr['offset2_degrees']+180)%360-180,'wx',markersize=8)
                ax.set(title=kind,xlabel='Angle ligne 1 relatif au vrai (°)',ylabel='Angle ligne 2 relatif au vrai (°)',aspect='equal');fig.colorbar(im,ax=ax,label='KL30')
            fig.suptitle(f'Graine {seed} — diagnostic uniquement; + vrai, x minimum maillé');fig.savefig(folder/f'landscape_{seed}.png',dpi=150);plt.close(fig)
        print(utc(),'LANDSCAPE COMPLETE',seed,flush=True)
    I.csv_new(folder/'separator_divergences.csv',rows);I.csv_new(folder/'landscape_minima.csv',land);I.csv_new(folder/'source_Kendall.csv',taus)
    write(folder/'audit.json',dict(ok=True,seconds=time.perf_counter()-start,seeds=20,source_information_used_only_for_diagnostic=True,criterion='empirical binned copula KL; not a trained neural DV critic'))
    return rows,land

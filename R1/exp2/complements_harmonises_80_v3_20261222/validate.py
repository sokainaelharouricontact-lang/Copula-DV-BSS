from exp2_successor_support import *
import traceback

def validate_block(block):
    target=OUT/'validation'/f'{block}.json'
    if target.exists():raise FileExistsError(target)
    try:
        verify();checks=[]
        if block=='matched':
            prior=read(OLD/'outputs/validation/matched.json')
            assert prior['status']=='ok' and prior['manifest_sha256']==sha(original.MANIFEST)
            checks.append({'operation':'strict_reuse_of_successful_matched_gate','source':str((OLD/'outputs/validation/matched.json').relative_to(ROOT)),
                'source_sha256':sha(OLD/'outputs/validation/matched.json'),'original_scientific_manifest_verified':True,
                'numerical_runtime_fit_get_data_and_metric_functions':'unchanged imports; same fresh-process warmup and budgets'})
        else:
            import numerics as num
            np,torch,kz,old,extras=num.runtime(block);num.warmup(torch)
            x_np=np.random.default_rng(2261228).normal(size=(257,2))
            for dtype in ('float64','float32'):
                x=torch.as_tensor(x_np,dtype=getattr(torch,dtype),device='cuda')
                h=kz._bandwidth_marginal_t(x);u=kz._marginal_cdf_t(x,h);H=kz._bandwidth_copula_t(u)
                df=kz._dFhat_dB_t(x,x,h)
                native=[kz._copula_density_t(u,H),kz._grad_copula_t(u,H,df),kz._gradient_klm_t(x,x,h,H,theta_pair=.9)]
                with num.blocking(kz,torch):
                    blocked=[kz._copula_density_t(u,H),kz._grad_copula_t(u,H,df),kz._gradient_klm_t(x,x,h,H,theta_pair=.9)]
                tol=original.cfg()['validation']['primitive_tolerances']
                for name,a,b in zip(('density','density_gradient','FGM_gradient'),native,blocked):
                    torch.testing.assert_close(a,b,atol=tol[dtype+'_atol'],rtol=tol[dtype+'_rtol'])
                    checks.append({'dtype':dtype,'operation':name,'max_abs':float((a-b).abs().max().item())})
            if block=='quantile':
                for dtype in ('float64','float32'):
                    _,native_B,_=kz._run_keziou_ica_torch(x_np,.9,num_epochs=8,learning_rate=1.,schedule_power=.8,device='cuda',torch_dtype=dtype)
                    r=num.fit(x_np,np,torch,kz,dtype=dtype,min_updates=8,max_updates=8)
                    np.testing.assert_allclose(r['B'][-1],native_B,rtol=tol[dtype+'_rtol'],atol=tol[dtype+'_atol'])
                d=num.get_data(block,0,np,old,extras)
                r=num.fit(d['X'],np,torch,kz,dtype='float64',min_updates=30,max_updates=30)
                m=num.metric(np,block,extras,d['S'],d['X'],r['W'][-1],d['A'])
                err=abs(m['SNR_dB']-read(original.generation_result(0,'quantile','Keziou30'))['SNR_dB'])
                assert err<=original.cfg()['validation']['historical_SNR_gate_dB'],err
                checks.append({'operation':'historical_quantile30_seed0','SNR_abs_difference':err})
            else:
                from beta_adapter import fit as old_fit
                refs={}
                for seed in range(1830000000,1830000020):
                    rr,_=old.references(seed,extras[0]);refs.setdefault(rr['parametric'].family,rr['parametric'])
                for family,reference in refs.items():
                    native=old_fit(x_np,np.eye(2),reference,epochs=8,budget_seconds=None)
                    r64=num.fit(x_np,np,torch,kz,dtype='float64',reference=reference,extras=extras,min_updates=8,max_updates=8)
                    r32=num.fit(x_np,np,torch,kz,dtype='float32',reference=reference,extras=extras,min_updates=8,max_updates=8)
                    np.testing.assert_allclose(native['B_history'],r64['W'],atol=1e-9,rtol=1e-9)
                    np.testing.assert_allclose(r32['W'],r64['W'],atol=original.cfg()['validation']['latent_float32_state_atol'],rtol=original.cfg()['validation']['latent_float32_state_rtol'])
                    module,_=num.reference_module(reference,extras,torch)
                    for dtype in ('float32','float64'):
                        u=torch.tensor([[0.,1.],[1.,0.],[1e-8,1-1e-8],[.2,.7],[.5,.5]],device='cuda',dtype=getattr(torch,dtype))
                        score=module._reference_log_density_score_t(u,'gaussian',0.)
                        assert bool(torch.isfinite(score).all()),family
                    checks.append({'operation':family+'_parametric_parity_and_boundary_scores','max_abs32_64':float(np.max(np.abs(r32['W']-r64['W'])))})
                for seed in range(1830000000,1830000020):
                    d=num.get_data(block,seed,np,old,extras)
                    for label in ('DV_beta','DV_parametric','FastICA','Keziou_beta','Keziou_parametric'):
                        oldr=read(original.latent_result(seed,label))
                        m=num.metric(np,block,extras,d['S'],d['test_centered_raw'],np.asarray(oldr['B'])@d['P'],d['A'])
                        assert abs(m['SNR_dB']-oldr['SNR_dB'])<1e-9,(seed,label)
                checks.append({'operation':'100_historical_latent_scores_replayed','ok':True})
        verify()
        save(target,{'status':'ok','utc':utc(),'block':block,'manifest_sha256':sha(LOCK),'checks':checks,
            'scope':'Only the planned new-fit arm; no beta float32 equivalence claim or threshold change'})
    except Exception:
        if not target.exists():save(target,{'status':'error','utc':utc(),'block':block,'traceback':traceback.format_exc()})
        raise

import ctypes, os, time, traceback
import audit as a

def main():
    a.verify()
    if not (a.OUT/'development_completed.json').exists():
        raise RuntimeError('Wait for the primary development runner to finish')
    if (a.OUT/'selection_frozen.json').exists():raise RuntimeError('Selection already frozen')
    start=time.perf_counter();completed=[]
    existing={ (r['D'],r['family'],r['seed'],r['setting']['name']) for p in (a.OUT/'development').glob('*.json') for r in [a.read(p)] }
    for seed in a.PLAN['development_seeds']:
        for d in a.PLAN['dimensions']:
            for family in a.PLAN['families']:
                for cfg in a.SETTINGS:
                    key=(d,family,seed,cfg['name'])
                    if key in existing:continue
                    if (a.BASE/'STOP_AFTER_RUN').exists():print('Clean stop',flush=True);return
                    sc,param=a.study.make_case(family,a.PLAN['tau'],d,seed)
                    safe_name='copula_bandwidth_half' if cfg['name']=='forward_Hhalf' else cfg['name']
                    name=f'D{d}_{family}_seed{seed}_{safe_name}'
                    target=a.OUT/'development'/(name+'.json')
                    print(a.utc(),name,'START',flush=True)
                    a.torch.cuda.empty_cache()
                    states,trace,seconds=a.fit(sc['X_np'],family,param,cfg,a.PLAN['development_updates'])
                    diag_start=time.perf_counter()
                    scores,diagnostic=a.evaluate_diagnostic(sc,states,family,param,cfg)
                    diag_seconds=time.perf_counter()-diag_start
                    result=dict(utc=a.utc(),stage='development',D=d,family=family,tau=a.PLAN['tau'],seed=seed,param=param,
                        setting=cfg,updates=a.PLAN['development_updates'],fit_seconds=seconds,
                        postfit_diagnostic_seconds=diag_seconds,final=scores[-1],initial=scores[0],
                        scores_every_update=scores,trace=trace,oracle_objectives_diagnostic_only=diagnostic,
                        runner_note='Case-insensitive-safe filename; unchanged predeclared computation')
                    a.np.savez_compressed(target.with_suffix('.npz'),states=states)
                    a.write_new(target,result);completed.append(key)
                    print(a.utc(),name,'DONE',scores[-1],seconds,flush=True)
    rows=[a.read(p) for p in (a.OUT/'development').glob('*.json')]
    assert len(rows)==42,len(rows)
    a.write_new(a.OUT/'development_completion_supplement.json',dict(utc=a.utc(),wall_seconds=time.perf_counter()-start,
        reason='Windows case-insensitive filename collision hhalf/Hhalf in initial runner',
        method_or_setting_changed=False,existing_records_changed=False,completed=completed,
        protected_files_verified=a.verify(),helper_sha256=a.sha(__file__)))

if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:main()
    except Exception:
        (a.BASE/'STOP_AFTER_RUN').touch();raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

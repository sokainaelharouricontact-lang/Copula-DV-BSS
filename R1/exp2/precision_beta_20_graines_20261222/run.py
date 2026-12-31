from pathlib import Path
import sys,os,json,time,subprocess,traceback
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PILOT=HERE.parent/'diagnostic_precision_latente_20261222'
CAMPAIGN=HERE.parent/'complements_keziou_float32'
sys.path.insert(0,str(CAMPAIGN))
import support as sup
import numerics as num
OUT=HERE/'outputs'
LOCK=HERE/'inputs_manifest.json'
STOP=HERE/'STOP_AFTER_RUN'

def save(path,obj): sup.save(path,obj)
def read(path): return sup.read(path)
def conf(): return read(HERE/'protocol.json')
def rp(seed,dtype): return OUT/'results'/f'{seed}_{dtype}.json'

def guard():
    p=subprocess.run(['powershell.exe','-NoProfile','-Command',
        'Get-Process | Select-Object Id,ProcessName | ConvertTo-Json -Compress'],capture_output=True,text=True,check=True)
    items=json.loads(p.stdout)
    inv={int(r['Id']):r['ProcessName'].lower() for r in items}
    other=[pid for pid,name in inv.items() if name in ('python','pythonw') and pid!=os.getpid()]
    if other: raise RuntimeError(f'Concurrent Python processes: {other}')
    smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True,check=True)
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True,check=True)
    foreign=sup.unexpected_gpu_processes(query.stdout,inv,os.getpid())
    foreign=[r for r in foreign if r['process_name'] not in ('snippingtool',)]
    if foreign: raise RuntimeError(f'Other or unidentified GPU computation: {foreign}')
    return {'utc':sup.utc(),'nvidia_smi':smi.stdout,'inventory':items}

def verify():
    from integrity import verify as audit_verify
    return audit_verify()


def metrics(np,extras,d,w):
    return num.metric(np,'latent',extras,d['S'],d['test_centered_raw'],w@d['P'],d['A'])

def prepare(np,torch,old,extras):
    if LOCK.exists():
        verify()
        return
    OUT.mkdir(exist_ok=True)
    sup.verify()
    previous=read(PILOT/'outputs/protected_before.json')
    docs={f'R1/SOUMISSION_R1/{n}' for n in ('DV_ICA_clean.tex','DV_ICA_clean.pdf','Supplementary_material.tex','Supplementary_material.pdf')}
    changed=[n for n,h in previous.items() if sup.sha(ROOT/n)!=h]
    assert {Path(n).as_posix() for n in changed}<=docs,changed
    env=read(PILOT/'outputs/environment.json')
    assert env['python']==sys.version and env['torch']==torch.__version__
    assert env['device']==torch.cuda.get_device_name(0) and env['threads']==torch.get_num_threads()==1
    checks=[]
    pending=[]
    for seed in conf()['seeds'][:3]:
        d=num.get_data('latent',seed,np,old,extras)
        archived=read(PILOT/f'outputs/data_{seed}.json')
        assert d['data_sha256']==archived['data_sha256']
        assert d['budgets'][0]==archived['budget']
        assert d['references']['beta'].description()==archived['references']['beta']
        for dtype in conf()['precisions']:
            label=f'pilot_{seed}_beta_{dtype}'
            source=PILOT/'outputs'/(label+'.json')
            rows=read(source)
            trajectory=PILOT/'outputs'/(label+'.npz')
            with np.load(trajectory,allow_pickle=True) as z:
                w,times=z['W'],z['times']
                assert len(w)==len(times) and len(w)>30 and np.isfinite(w).all()
                expected={'fixed30':30,'historical_time_budget':max(i for i,t in enumerate(times) if t<=d['budgets'][0])}
                for row in rows:
                    assert row['seed']==seed and row['dtype']==dtype and row['reference']=='beta'
                    assert row['step']==expected[row['design']]
                    assert row['selected_seconds']==float(times[row['step']])
                    assert row['historical_cap']==d['budgets'][0]
                    m=metrics(np,extras,d,w[row['step']])
                    for key in ('SNR_dB','Amari','abs_correlation','cond_W','min_singular_W'):
                        assert abs(m[key]-row['metrics'][key])<1e-9,(seed,dtype,key)
            checks.append({'seed':seed,'dtype':dtype,'data_hash':d['data_sha256'],'metrics_replayed':True,'budget_and_steps_checked':True})
            pending.append((seed,dtype,{'status':'ok','origin':'reused_pilot','seed':seed,'dtype':dtype,
                'endpoints':rows,'data_sha256':d['data_sha256'],
                'source_result':str(source.relative_to(ROOT)),
                'trajectory':str(trajectory.relative_to(ROOT)),
                'diagnostic_cost':rows[0]['diagnostic_cost']}))
    paths={ROOT/n for n in sup.read(sup.MANIFEST)['files']}
    paths.update(ROOT/n for n in previous)
    paths.update(p for p in PILOT.rglob('*') if p.is_file())
    paths.update(HERE/n for n in ('protocol.json','run.py','analyze.py'))
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):sup.sha(p) for p in sorted(paths)}
    save(LOCK,{'utc':sup.utc(),'files':manifest,'scope':'New beta-only sensitivity extension; original campaign lock unchanged.'})
    save(OUT/'reuse_validation.json',{'checks':checks,'reused_trajectories':len(pending),
        'authorized_editorial_changes_since_pilot':changed,
        'same_precision_code':True,'same_data_and_calibration':True,'different_sessions_disclosed':True})
    for seed,dtype,result in pending:
        save(rp(seed,dtype),result)
    print('REUSE VALIDATED: 6 trajectories, 3 seeds; 34 new trajectories planned.',flush=True)

def run():
    start=time.perf_counter()
    env=guard()
    np,torch,kz,old,extras=num.runtime('latent')
    prepare(np,torch,old,extras)
    session=sup.stamp()
    save(OUT/'sessions'/f'{session}_start.json',{'environment':env,'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(0),'threads':torch.get_num_threads(),'tf32':False})
    num.warmup(torch)
    new_count=0
    with sup.Awake():
        for index,seed in enumerate(conf()['seeds']):
            order=('float64','float32') if index%2==0 else ('float32','float64')
            if all(rp(seed,dtype).exists() and read(rp(seed,dtype))['status']=='ok' for dtype in order):
                continue
            if STOP.exists(): break
            guard()
            verify()
            d=num.get_data('latent',seed,np,old,extras)
            metadata=OUT/'data'/f'{seed}.json'
            if not metadata.exists():
                save(metadata,{'seed':seed,'data_sha256':d['data_sha256'],'budget':d['budgets'][0],
                    'reference':d['references']['beta'].description(),
                    'calibration':d['calibration']})
            for dtype in order:
                path=rp(seed,dtype)
                if path.exists():
                    if read(path)['status']!='ok': raise RuntimeError(f'Existing error retained: {path}')
                    continue
                if STOP.exists(): break
                try:
                    r=num.fit(d['X'],np,torch,kz,dtype=dtype,reference=d['references']['beta'],extras=extras,
                        min_updates=30,max_updates=500,budgets=d['budgets'])
                    artifact=OUT/'trajectories'/f'{seed}_{dtype}.npz'
                    artifact.parent.mkdir(exist_ok=True)
                    with artifact.open('xb') as f:
                        np.savez_compressed(f,W=r['W'],B=r['B'],times=r['times'],gradient_norm=r['gradient_norm'])
                    cost={'method_seconds':r['method_seconds'],'wall_seconds':r['wall_seconds'],
                        'iterations':len(r['W'])-1,'max_gradient_norm':max(v for v in r['gradient_norm'] if v is not None),
                        'max_condition':float(max(np.linalg.cond(w) for w in r['W'])),
                        'min_singular':float(min(np.linalg.svd(w,compute_uv=False)[-1] for w in r['W'])),
                        'peak_allocated_bytes':r['peak_allocated_bytes'],'peak_reserved_bytes':r['peak_reserved_bytes'],
                        'all_states_finite':bool(np.isfinite(r['W']).all())}
                    endpoints=[]
                    for design,step in [('fixed30',30),('historical_time_budget',r['chosen'][0]['step'])]:
                        endpoints.append({'seed':seed,'reference':'beta','dtype':dtype,'design':design,'step':step,
                            'selected_seconds':float(r['times'][step]),'historical_cap':d['budgets'][0],
                            'metrics':metrics(np,extras,d,r['W'][step]),'diagnostic_cost':cost})
                    save(path,{'status':'ok','origin':'extension','seed':seed,'dtype':dtype,'utc':sup.utc(),
                        'session':session,'endpoints':endpoints,'data_sha256':d['data_sha256'],
                        'trajectory':str(artifact.relative_to(ROOT)),'diagnostic_cost':cost})
                    new_count+=1
                    ok=sum(read(p)['status']=='ok' for p in (OUT/'results').glob('*.json'))
                    print(f"{sup.utc()} {ok}/40 seed={seed} {dtype} SNR30={endpoints[0]['metrics']['SNR_dB']:.5f} SNRtime={endpoints[1]['metrics']['SNR_dB']:.5f} steps={endpoints[1]['step']}",flush=True)
                except Exception:
                    STOP.touch(exist_ok=True)
                    if not path.exists(): save(path,{'status':'error','seed':seed,'dtype':dtype,'utc':sup.utc(),'traceback':traceback.format_exc()})
                    raise
    n=verify()
    ok=sum(read(p)['status']=='ok' for p in (OUT/'results').glob('*.json'))
    save(OUT/'sessions'/f'{session}_end.json',{'utc':sup.utc(),'new_fits':new_count,'total_ok':ok,'wall_seconds':time.perf_counter()-start,
        'protected_files_checked':n,'protected_changes':[],'original_campaign_stopped':sup.STOP.exists(),
        'original_validation_retained':read(CAMPAIGN/'outputs/validation/latent.json')['status']})
    print(f'SESSION COMPLETE: {ok}/40, {new_count} new, {time.perf_counter()-start:.1f}s',flush=True)

if __name__=='__main__':
    run()

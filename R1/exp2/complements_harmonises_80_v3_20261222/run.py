from exp2_successor_support import *
import argparse,time

def status():
    for b in ('matched','latent','quantile'):
        counts={'ok':0,'error':0,'missing':0}
        for t in tasks(b):
            p=result_path(*t);counts['missing' if not p.exists() else read(p)['status']]+=1
        print(b,counts,flush=True)
    print('STOP_AFTER_RUN:',STOP.exists(),flush=True)

def child(command,block,seed=None,method=None):
    log=OUT/'logs'/f'{stamp()}_{command}_{block}_{seed}_{method}.log';log.parent.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,'-B',str(HERE/'run.py'),command,'--block',block]
    if seed is not None:args+=['--seed',str(seed),'--method',method]
    t=time.perf_counter()
    with log.open('x',encoding='utf-8') as f:
        p=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    seconds=time.perf_counter()-t
    if p.returncode:
        STOP.touch(exist_ok=True)
        raise RuntimeError(f'Child failed; outputs and STOP retained. Full log: {log}')
    return seconds

def validation(block):
    verify()
    if STOP.exists():raise RuntimeError('Successor STOP present')
    for b in ('matched','latent','quantile'):
        if block not in ('all',b):continue
        p=OUT/'validation'/f'{b}.json'
        if p.exists():
            if read(p)['status']!='ok':raise RuntimeError('Existing error retained; no retry')
            assert read(p)['manifest_sha256']==sha(LOCK)
            continue
        guard()
        with original.Awake():seconds=child('_validate',b)
        print(utc(),f'Validation {b}: OK, {seconds:.1f}s',flush=True)

def run(block):
    verify()
    if STOP.exists():raise RuntimeError('Successor STOP present')
    for b in set(t[0] for t in tasks(block)):
        p=OUT/'validation'/f'{b}.json'
        assert p.exists() and read(p)['status']=='ok' and read(p)['manifest_sha256']==sha(LOCK)
    start=time.perf_counter();session=stamp();count=0;outcome='interrupted'
    save(OUT/'sessions'/f'{session}_start.json',{'utc':utc(),'nvidia_smi':guard(),'scope':block})
    try:
        with original.Awake():
            for b,s,m in tasks(block):
                if STOP.exists():outcome='stopped_after_fit';break
                p=result_path(b,s,m)
                if p.exists():
                    if read(p)['status']!='ok':raise RuntimeError('Existing error retained: '+str(p))
                    continue
                verify();guard()
                print(utc(),f'START {b} {s} {m}',flush=True)
                wall=child('_worker',b,s,m);count+=1;r=read(p)
                save(OUT/'operational'/f'{b}_{s}_{m}.json',{'process_seconds':wall,'session':session})
                ok=sum(read(result_path(*t))['status']=='ok' for t in tasks() if result_path(*t).exists())
                scores=[round(e['metrics']['SNR_dB'],4) for e in r['endpoints']]
                print(utc(),f'DONE {ok}/80 {b} {s} {m}: {r["iterations"]} updates, {r["wall_seconds"]:.2f}s fit, {wall:.2f}s process, SNR={scores}',flush=True)
            else:outcome='complete'
    finally:
        save(OUT/'sessions'/f'{session}_end.json',{'utc':utc(),'new_fits':count,'elapsed_seconds':time.perf_counter()-start,'outcome':outcome})
        status()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['validate','run','status','_validate','_worker'])
    p.add_argument('--block',choices=['all','matched','latent','quantile'],default='all')
    p.add_argument('--seed',type=int);p.add_argument('--method')
    a=p.parse_args()
    if a.command=='status':status()
    elif a.command=='validate':validation(a.block)
    elif a.command=='run':run(a.block)
    elif a.command=='_validate':
        from validate import validate_block
        validate_block(a.block)
    else:
        assert (a.block,a.seed,a.method) in list(tasks())
        from worker import worker
        worker(a.block,a.seed,a.method)

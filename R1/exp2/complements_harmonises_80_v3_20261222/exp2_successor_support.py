from pathlib import Path
import sys,os,json,hashlib,subprocess,datetime
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=HERE.parent/'complements_keziou_float32'
sys.path.insert(0,str(OLD))
import support as original
OUT=HERE/'outputs'
STOP=HERE/'STOP_AFTER_RUN'
LOCK=HERE/'inputs_manifest.json'
read=original.read
save=original.save
sha=original.sha
stamp=original.stamp
utc=original.utc

def cfg():return read(HERE/'protocol.json')
def result_path(block,seed,method):return OUT/'results'/block/f'{seed}_{method}.json'
def tasks(block='all'):
    for b in ('matched','latent','quantile'):
        if block not in ('all',b):continue
        for seed in range(20):
            methods=['full','mini'] if b=='matched' else ['parametric'] if b=='latent' else ['full']
            if seed%2:methods=methods[::-1]
            for method in methods:yield b,seed+(1830000000 if b=='latent' else 0),method

def verify():
    manifest=read(LOCK)['files']
    changed=[n for n,h in manifest.items() if not (ROOT/n).is_file() or sha(ROOT/n)!=h]
    if changed:raise RuntimeError('Frozen successor scientific inputs changed: '+repr(changed))
    original.verify()
    return len(manifest)

def guard():
    r=subprocess.run(['powershell.exe','-NoProfile','-Command','Get-Process | Select-Object Id,ProcessName | ConvertTo-Json -Compress'],capture_output=True,text=True,check=True)
    items=json.loads(r.stdout)
    if isinstance(items,dict):items=[items]
    inv={int(x['Id']):x['ProcessName'].lower() for x in items}
    other=[pid for pid,name in inv.items() if name in ('python','pythonw') and pid!=os.getpid()]
    if other:raise RuntimeError('Another Python process is active: '+repr(other))
    q=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True,check=True)
    foreign=original.unexpected_gpu_processes(q.stdout,inv,os.getpid())
    foreign=[x for x in foreign if x['process_name'] not in ('snippingtool',)]
    if foreign:raise RuntimeError('Other or unknown GPU computation: '+repr(foreign))
    return subprocess.run(['nvidia-smi'],capture_output=True,text=True,check=True).stdout

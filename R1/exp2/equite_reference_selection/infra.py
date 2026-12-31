import sys,os,time,csv,json,ctypes,traceback
from pathlib import Path
BASE=Path(__file__).resolve().parent;OUT=BASE/'outputs'
sys.path.insert(0,str(BASE.parent/'signes_latent_familles'))
import shared as previous
from selection import target_grid,validation_score
np,torch=previous.np,previous.torch
ref,ld,lm,diag=previous.ref,previous.ld,previous.lm,previous.diag
ROOT=previous.ROOT
read,write,save_npz,load_npz,sha,utc,rng,stamp=previous.read,previous.write,previous.save_npz,previous.load_npz,previous.sha,previous.utc,previous.rng,previous.stamp
SEEDS=previous.CFG['latent_seeds']
CFG=read(BASE/'phase1_protocol.json')

def csv_new(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def obs(seed):return load_npz(previous.OUT/'data/latent'/str(seed)/'observations.npz')
def old_case(seed,kind):return previous.OUT/'cases/latent'/kind/str(seed)
def old_states(seed,kind):
    folder=old_case(seed,kind)
    return {p.stem:load_npz(p)['B'] for p in sorted((folder/'fits').glob('*.npz'))}
def target(seed,kind):return previous.target_for_latent(seed,kind)[0]
def hashes():
    paths=[BASE/'phase1_protocol.json',BASE/'infra.py',BASE/'scores.py',BASE/'phase1.py']
    return {previous.relative(p):sha(p) for p in paths}
def verify():
    previous.verify()
    if (OUT/'phase1_lock.json').exists():
        if read(OUT/'phase1_lock.json')['files']!=hashes():raise RuntimeError('Phase1 SHA mismatch; no relock')

class Awake:
    def __enter__(self):
        self.active=False
        if os.name=='nt':
            f=ctypes.windll.kernel32.SetThreadExecutionState;f.argtypes=[ctypes.c_uint32];f.restype=ctypes.c_uint32
            if not f(0x80000001):raise OSError('Temporary sleep inhibition failed')
            self.active=True
        return self
    def __exit__(self,*args):
        if self.active:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

def stop():
    if (BASE/'STOP_AFTER_RUN').exists():raise InterruptedError('STOP_AFTER_RUN present')
def failure(command):
    text=traceback.format_exc();write(OUT/'errors'/(stamp()+'.json'),dict(command=command,utc=utc(),traceback=text))
    (BASE/'STOP_AFTER_RUN').touch(exist_ok=True);print(text,flush=True)

import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
R1 = ROOT/'R1'
EXP2 = R1/'exp2'
OUT = BASE/'outputs'
STOP = BASE/'STOP_AFTER_RUN'
MANIFEST = BASE/'inputs_manifest_guard_fix_v2_20261222.json'
LATENT = EXP2/'latent_melange_historique'
GENERATION = EXP2/'controle_generation_historique'
PRECISION = EXP2/'keziou_blocs_precision'
CALIBRATION = EXP2/'equite_reference_selection/outputs/factorial/confirmation/data'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def cfg():
    return read(BASE/'protocol.json')


def utc():
    return datetime.now(timezone.utc).isoformat()


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    with tempfile.NamedTemporaryFile(dir=p.parent, prefix=p.name+'.', suffix='.partial', delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
        temporary = Path(f.name)
    os.link(temporary, p)
    temporary.unlink()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def old_run(seed, method):
    return R1/f'outputs/runs/D2_seed{seed}_{method}_b1024_h128_lr1.0_p0.8'


def latent_result(seed, label):
    return LATENT/'outputs/results'/label/f'{seed}.json'


def generation_result(seed, arm, method):
    return GENERATION/'outputs/results'/arm/method/f'seed{seed:02d}.json'


def tasks(block='all'):
    for b in ('matched','latent','quantile'):
        if block not in ('all', b):
            continue
        for seed in cfg()['seeds']:
            methods = ['full','mini'] if b=='matched' else ['parametric','beta'] if b=='latent' else ['full']
            if seed % 2:
                methods = methods[::-1]
            for method in methods:
                yield b, seed + (cfg()['latent_seed_offset'] if b=='latent' else 0), method


def result_path(block, seed, method):
    return OUT/'results'/block/f'{seed}_{method}.json'


def inputs():
    files = set()
    for root in (ROOT/'article5_2/article5_2', R1/'source_snapshot', EXP2/'complements_r4',
                 EXP2/'signes_latent_familles', EXP2/'diagnostic_rank_init', EXP2/'equite_reference_selection'):
        files.update(root.glob('*.py') if root.parent==EXP2 else root.rglob('*.py'))
    for folder in (LATENT, GENERATION):
        files.update((folder/'study.py', folder/'protocol.json'))
    files.update((PRECISION/'blocked.py', R1/'protocol/phase2.json', R1/'outputs/calibration.json',
                  R1/'outputs/environment.json', R1/'protocol/timing_audit.json'))
    files.update((R1/'src').glob('*.py'))
    for seed in cfg()['seeds']:
        files.add(R1/f'outputs/datasets/D2_seed{seed}.npz')
        for method in ('DV','Keziou_full','Keziou_mini'):
            files.update(old_run(seed, method)/name for name in
                ('result.json','matched_time.csv','states.npz','training_trace.csv','evaluation.csv'))
        files.add(PRECISION/f'outputs/results/seed{seed:02d}/float32/result.json')
        for arm in ('rank','quantile'):
            for method in ('CopulaDV','FastICA','Keziou30'):
                files.add(generation_result(seed, arm, method))
        latent_seed = seed + cfg()['latent_seed_offset']
        for label in ('DV_beta','DV_parametric','FastICA','Keziou_beta','Keziou_parametric'):
            files.add(latent_result(latent_seed, label))
        files.update(p for p in (CALIBRATION/str(latent_seed)).iterdir() if p.is_file())
    return sorted(files)


def verify():
    manifest = read(MANIFEST)
    changed = [name for name, digest in manifest['files'].items()
               if not (ROOT/name).is_file() or sha(ROOT/name)!=digest]
    if changed:
        raise RuntimeError('Frozen inputs/code changed; no relock: '+repr(changed))
    return len(manifest['files'])


def guard():
    result = subprocess.run(['powershell.exe','-NoProfile','-Command',
        "Get-Process | Select-Object Id,ProcessName | ConvertTo-Json -Compress"],
        capture_output=True, text=True, check=True)
    processes=json.loads(result.stdout)
    if isinstance(processes,dict):
        processes=[processes]
    inventory={int(p['Id']):str(p['ProcessName']).lower() for p in processes}
    other=[pid for pid,name in inventory.items() if name in ('python','pythonw') and pid!=os.getpid()]
    if other:
        raise RuntimeError(f'Other Python processes active; no concurrent campaign: {other}')
    smi = subprocess.run(['nvidia-smi'],capture_output=True,text=True,check=True)
    query = subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],
        capture_output=True,text=True,check=True)
    foreign=unexpected_gpu_processes(query.stdout,inventory,os.getpid())
    if foreign:
        raise RuntimeError('Other GPU computation: '+repr(foreign))
    return smi.stdout


def unexpected_gpu_processes(query_text,inventory,own_pid):
    desktop_names={
        'dwm','explorer','shellhost','shellexperiencehost','crossdeviceresume',
        'startmenuexperiencehost','searchhost','textinputhost','tabtip',
        'msedge','msedgewebview2','phoneexperiencehost','widgetboard','widgets',
        'whatsapp.root',
        'applicationframehost','systemsettings','lockapp'
    }
    foreign=[]
    for row in csv.reader(query_text.splitlines()):
        if not row or not row[0].strip().isdigit():
            continue
        pid=int(row[0].strip())
        if pid==own_pid:
            continue
        name=inventory.get(pid)
        if name not in desktop_names:
            foreign.append({'pid':pid,'process_name':name,'nvidia_record':row})
    return foreign


class Awake:
    def __enter__(self):
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.SetThreadExecutionState.argtypes=[ctypes.c_uint]
        self.kernel.SetThreadExecutionState.restype=ctypes.c_uint
        if not self.kernel.SetThreadExecutionState(0x80000001):
            raise ctypes.WinError(ctypes.get_last_error())
        return self
    def __exit__(self,*args):
        self.kernel.SetThreadExecutionState(0x80000000)


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def csv_save(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

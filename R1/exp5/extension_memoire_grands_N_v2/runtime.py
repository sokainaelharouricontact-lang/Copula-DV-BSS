from contextlib import nullcontext
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from campaign_support import IntegrityError, EnvironmentFailure
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
R1=ROOT/'R1'
OUT=BASE/'outputs'
STOP=BASE/'STOP_AFTER_RUN'
LOCK=OUT/'validation_lock.json'
sys.path.insert(0,str(R1/'source_snapshot'))


def utc():
    return datetime.now(timezone.utc).isoformat()


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cfg():
    return read(BASE / 'protocol.json')


def sizes(stage='all'):
    p = cfg()
    return p['sizes_control'] + p['sizes_new'] if stage == 'all' else p['sizes_' + stage]


def guard():
    command = "Get-Process | Where-Object { $_.ProcessName -in @('python','pythonw') } | Select-Object -ExpandProperty Id"
    res = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command],
                         capture_output=True, text=True, check=True)
    other = [int(v.strip()) for v in res.stdout.splitlines() if v.strip() and int(v.strip()) != os.getpid()]
    if other:
        raise EnvironmentFailure(f'Other Python process active; concurrent timing prohibited: {other}')
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
    query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'],
                           capture_output=True, text=True, check=True)
    foreign = [line for line in query.stdout.splitlines() if line.strip()
               and line.split(',')[0].strip().isdigit()
               and int(line.split(',')[0].strip()) != os.getpid()]
    if foreign:
        raise EnvironmentFailure('Other GPU compute processes: ' + repr(foreign))
    return smi.stdout


def modules():
    import numpy as np
    import torch
    from methodes import keziou_method as kz, copula_dv_method as dv
    from experience_2 import benchmark_utils as bu
    torch.set_num_threads(cfg()['cpu_threads'])
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or cfg()['required_gpu'] not in torch.cuda.get_device_name(0):
        raise EnvironmentFailure('Expected CUDA RTX 2060 unavailable')
    return np, torch, kz, dv, bu


def source_study():
    path = R1 / 'exp5/taille_echantillon_20graines/study.py'
    spec = importlib.util.spec_from_file_location('original_exp5_study', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def case_path(n, seed, method):
    return OUT / 'results' / f'N{n}_seed{seed:02d}_{method}.json'


def warmup(torch):
    a = torch.ones((32, 32), device='cuda')
    b = a @ a
    torch.cuda.synchronize()
    del a, b
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def gpu_memory(torch):
    return {'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())}


def peak_working_set():
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(c.PeakWorkingSetSize)


def keziou_loop(np, torch, kz, x, dtype, budget=0.0, block=True, emit=None):
    from blocked_full import fully_blocked
    p = cfg()
    context = fully_blocked(kz, torch, p['query_block_rows']) if block else nullcontext()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    with torch.no_grad(), context:
        X = torch.as_tensor(x, dtype=getattr(torch, dtype), device='cuda')
        xs = kz._centreduit_t(X)
        sig = X.std(dim=0, unbiased=False).clamp_min(1e-8)
        b = torch.eye(2, dtype=X.dtype, device=X.device)
        y = xs @ b.T
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        sig_cpu = sig.cpu().numpy().astype(np.float64)
        records = [{'step': 0, 'seconds': elapsed, 'W': (np.eye(2) / sig_cpu[None, :]).tolist(),
                    **gpu_memory(torch)}]
        if emit is not None:
            emit(records[0])
        for step in range(1, p['keziou']['max_updates_matched'] + 1):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            h = kz._bandwidth_marginal_t(y)
            u = kz._marginal_cdf_t(y, h)
            H = kz._bandwidth_copula_t(u)
            grad = kz._gradient_klm_t(y, xs, h, H, theta_pair=p['theta'], copula_family='fgm', copula_param=None)
            b = b - (1.0 / step ** 0.8) * grad
            y = xs @ b.T
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - begin
            bc = b.cpu().numpy().astype(np.float64)
            if not np.isfinite(bc).all():
                raise FloatingPointError(f'Non-finite Keziou state at step {step}')
            records.append({'step': step, 'seconds': elapsed, 'W': (bc / sig_cpu[None, :]).tolist(),
                            **gpu_memory(torch)})
            if emit is not None:
                emit(records[-1])
            if step >= p['keziou']['updates_fixed'] and elapsed > budget:
                break
        if elapsed <= budget:
            raise RuntimeError('Keziou iteration cap reached before requested time budget')
    return records


def dataset(n, seed):
    import numpy as np
    p = OUT / 'datasets' / f'N{n}_seed{seed:02d}.npz'
    if not p.exists():
        s, x, a, ae = source_study().make_case(seed, n)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f:
            np.savez_compressed(f, S=s, X=x, A=a, A_eff=ae)
    with np.load(p) as archive:
        assert archive['X'].shape == (n, 2)
    return p

def validate_keziou(np, torch, kz, dv, bu):
    from blocked_full import fully_blocked
    evidence = []
    study = source_study()
    for dtype in ('float32', 'float64'):
        _, x, _, _ = study.make_case(0, 257)
        xt = torch.as_tensor(x, dtype=getattr(torch, dtype), device='cuda')
        y = kz._centreduit_t(xt)
        h = kz._bandwidth_marginal_t(y)
        u = kz._marginal_cdf_t(y, h)
        H = kz._bandwidth_copula_t(u)
        df = kz._dFhat_dB_t(y, y, h)
        reference = [u, df, kz._copula_density_t(u, H), kz._grad_copula_t(u, H, df),
                     kz._gradient_klm_t(y, y, h, H, theta_pair=0.9)]
        with fully_blocked(kz, torch, cfg()['query_block_rows']):
            got = [kz._marginal_cdf_t(y, h), kz._dFhat_dB_t(y, y, h), kz._copula_density_t(u, H),
                   kz._grad_copula_t(u, H, df), kz._gradient_klm_t(y, y, h, H, theta_pair=0.9)]
        tol = (5e-5, 5e-6) if dtype == 'float32' else (1e-9, 1e-10)
        for name, a, b in zip(('CDF', 'dF', 'density', 'density_gradient', 'objective_gradient'), reference, got):
            torch.testing.assert_close(a, b, rtol=tol[0], atol=tol[1])
            evidence.append({'dtype': dtype, 'operation': name, 'max_abs': float((a-b).abs().max().item())})
    s, x, a, ae = study.make_case(0, 1000)
    precision_scores = {}
    for dtype in ('float64', 'float32'):
        yo, bo, _ = kz._run_keziou_ica_torch(x, 0.9, copula_family='fgm', num_epochs=30,
                   learning_rate=1.0, schedule_power=0.8, device='cuda', torch_dtype=dtype)
        records = keziou_loop(np, torch, kz, x, dtype)
        w = np.asarray(records[30]['W'])
        std = torch.as_tensor(x, dtype=getattr(torch, dtype), device='cuda').std(dim=0, unbiased=False).clamp_min(1e-8).cpu().numpy()
        error = float(np.max(np.abs(w * std[None, :] - bo)))
        if error > (5e-4 if dtype == 'float32' else 1e-7):
            raise AssertionError(f'Blocked/instrumented final state differs: {dtype} {error}')
        score = bu.evaluate_method('', (x-x.mean(0)) @ w.T, w, s, ae)['SNR(dB)']
        precision_scores[dtype] = float(score)
        evidence.append({'dtype': dtype, 'operation': '30 updates vs native dense', 'B_max_abs': error})
    if abs(precision_scores['float32'] - precision_scores['float64']) > 0.05:
        raise AssertionError('Precision control exceeds 0.05 dB; inspect without altering protocol')
    return {"evidence": evidence, "precision_SNR": precision_scores}

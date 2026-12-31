import ctypes
from datetime import datetime, timezone
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
from support import EnvironmentFailure
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
R1=ROOT/'R1'
OUT=BASE/'outputs'
STOP=BASE/'STOP_AFTER_RUN'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'


def utc():
    return datetime.now(timezone.utc).isoformat()

def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def cfg():
    return read(BASE / 'protocol.json')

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

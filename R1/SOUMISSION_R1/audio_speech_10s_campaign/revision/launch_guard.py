import csv,json,os,subprocess
class EnvironmentFailure(RuntimeError):
    pass

def guard(allowed_pids=()):
    result = subprocess.run(['powershell.exe','-NoProfile','-Command',
        "Get-Process | Select-Object Id,ProcessName | ConvertTo-Json -Compress"],
        capture_output=True, text=True, check=True)
    processes=json.loads(result.stdout)
    if isinstance(processes,dict):
        processes=[processes]
    inventory={int(p['Id']):str(p['ProcessName']).lower() for p in processes}
    allowed = {os.getpid(), *allowed_pids}
    other=[pid for pid,name in inventory.items()
           if name in ('python','pythonw','octave','octave-cli','matlab') and pid not in allowed]
    if other:
        raise EnvironmentFailure(f'Other computational processes active; no concurrent campaign: {other}')
    smi = subprocess.run(['nvidia-smi'],capture_output=True,text=True,check=True)
    query = subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],
        capture_output=True,text=True,check=True)
    foreign=unexpected_gpu_processes(query.stdout,inventory,allowed)
    if foreign:
        raise EnvironmentFailure('Other GPU computation: '+repr(foreign))
    return smi.stdout

def unexpected_gpu_processes(query_text,inventory,allowed_pids):
    desktop_names={
        'dwm','explorer','shellhost','shellexperiencehost','crossdeviceresume',
        'startmenuexperiencehost','searchhost','textinputhost','tabtip',
        'msedge','msedgewebview2','phoneexperiencehost','widgetboard','widgets',
        'whatsapp.root',
        'applicationframehost','systemsettings','lockapp',
        'snippingtool'
    }
    foreign=[]
    for row in csv.reader(query_text.splitlines()):
        if not row or not row[0].strip().isdigit():
            continue
        pid=int(row[0].strip())
        if pid in allowed_pids:
            continue
        name=inventory.get(pid)
        if name not in desktop_names:
            foreign.append({'pid':pid,'process_name':name,'nvidia_record':row})
    return foreign

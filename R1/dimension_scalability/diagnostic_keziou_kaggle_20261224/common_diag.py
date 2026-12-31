import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
OUT = BASE / 'outputs'
STOP = BASE / 'STOP_AFTER_RUN'
FAILED = BASE / 'VALIDATION_FAILED'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def config():
    return read(BASE / 'protocol.json')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)


def status_file(data):
    OUT.mkdir(parents=True, exist_ok=True)
    temp = OUT / ('status.' + str(os.getpid()) + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, OUT / 'status.json')


def verify_preparation():
    manifest = read(BASE / 'preparation_manifest.json')
    changed = [name for name, value in manifest['files'].items()
               if not (ROOT / name).is_file() or sha(ROOT / name) != value]
    if changed:
        raise RuntimeError('Protected/prepared files changed: ' + repr(changed))
    return len(manifest['files'])


def verify_lock():
    count = verify_preparation()
    lock = read(OUT / 'validation.lock.json')
    if not lock.get('passed') or lock['manifest_sha256'] != sha(BASE / 'preparation_manifest.json'):
        raise RuntimeError('Missing or invalid numerical validation lock')
    return count


def settings_map():
    return {setting['name']: setting for setting in config()['settings']}


def jobs(stage, selected=None):
    cfg = config()
    if stage == 'development':
        seeds, names, updates = cfg['development_seeds'], list(settings_map()), cfg['development_updates']
    elif stage == 'check':
        if selected not in settings_map():
            raise ValueError('A frozen selected setting is required')
        seeds = cfg['check_seeds']
        names = list(dict.fromkeys([cfg['selection']['reference_setting'], selected]))
        updates = cfg['check_updates']
    else:
        raise ValueError(stage)
    result = []
    cells = [(f, d) for f in cfg['families'] for d in cfg['dimensions']]
    for i, seed in enumerate(seeds):
        order = names[i % len(names):] + names[:i % len(names)]
        for setting in order:
            for family, d in cells[i % len(cells):] + cells[:i % len(cells)]:
                ident = f'{stage}_{family}_D{d}_seed{seed}_{setting}'
                result.append(dict(id=ident, stage=stage, family=family, D=d, seed=seed,
                                   setting=setting, updates=updates))
    return result


def result_path(job):
    return OUT / 'results' / (job['id'] + '.json')


def checked_result(job):
    path = result_path(job)
    if not path.exists():
        return None
    result = read(path)
    if result.get('status') != 'ok' or result.get('job') != job:
        raise RuntimeError('Existing result is failed or incompatible: ' + str(path))
    if result['manifest_sha256'] != sha(BASE / 'preparation_manifest.json'):
        raise RuntimeError('Result fingerprint differs: ' + str(path))
    for name, value in result['artifacts'].items():
        p = (ROOT / name).resolve()
        if BASE.resolve() not in p.parents or sha(p) != value:
            raise RuntimeError('Changed result artifact: ' + name)
    return result


def at_time(rows, budget):
    if not rows or rows[-1]['seconds'] < budget:
        return None
    eligible = [row for row in rows if row['seconds'] <= budget]
    return eligible[-1] if eligible else None


def choose_setting(records):
    cfg = config()
    required = len(cfg['families']) * len(cfg['dimensions']) * len(cfg['development_seeds'])
    expected_ids = {job['id'] for job in jobs('development')}
    if len(records) != len(expected_ids) or {r['job']['id'] for r in records} != expected_ids:
        raise RuntimeError('Selection requires exactly the complete development cohort')
    summaries = []
    for name in settings_map():
        selected = [r for r in records if r['job']['setting'] == name]
        if len(selected) != required or any(r['status'] != 'ok' for r in selected):
            raise RuntimeError('Incomplete/failed development setting: ' + name)
        summaries.append(dict(setting=name, n=required,
            mean_Amari=sum(r['final']['Amari'] for r in selected) / required,
            mean_SNR_dB=sum(r['final']['SNR_dB'] for r in selected) / required))
    winner = min(summaries, key=lambda r: (r['mean_Amari'], -r['mean_SNR_dB'], r['setting']))
    return winner, summaries

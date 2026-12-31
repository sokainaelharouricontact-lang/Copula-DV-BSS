from pathlib import Path
import hashlib,json,sys,datetime

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DOCS={f'R1/SOUMISSION_R1/{n}' for n in (
    'DV_ICA_clean.tex','DV_ICA_clean.pdf','Supplementary_material.tex','Supplementary_material.pdf')}

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    original=read(HERE/'inputs_manifest.json')['files']
    amendment=read(HERE/'operational_amendment.json')
    allowed={str((HERE/n).relative_to(ROOT)).replace('\\','/') for n in ('run.py','analyze.py')}
    assert set(amendment['operational_files'])==allowed
    assert sha(HERE/'integrity.py')==amendment['integrity_sha256']
    failures=[];observed=[]
    for n,h in original.items():
        p=ROOT/n
        current=sha(p) if p.is_file() else None
        if n in DOCS:
            if current!=h:
                observed.append({'path':n,'at_launch':h,'observed':current})
                if current is not None:
                    dest=HERE/'editorial_change_audit'/'observed_versions'/f'{p.stem}_{current}{p.suffix}'
                    if not dest.exists():
                        dest.parent.mkdir(exist_ok=True,parents=True)
                        dest.write_bytes(p.read_bytes())
            continue
        expected=h
        if n in allowed:
            change=amendment['operational_files'][n]
            assert change['before']==h
            expected=change['after']
        if current!=expected: failures.append(n)
    if failures: raise RuntimeError(f'Scientific or operational protected files changed: {failures}')
    sys.path.insert(0,str(HERE.parent/'complements_keziou_float32'))
    import support
    support.verify()
    record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scientific_and_operational_checked':len(original)-len(DOCS),
        'scientific_changes':[], 'external_editorial_changes':observed,
        'operational_amendment':'operational_amendment.json'}
    with (HERE/'editorial_change_audit'/'integrity_checks.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(record)+'\n')
    return record

def verify(): return audit()['scientific_and_operational_checked']

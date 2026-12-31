from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,argparse
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['before','after']);a=p.parse_args()
    if a.mode=='before':
        paths=[]
        for sub in ['article5_2/article5_2','R1/exp1','R1/exp2']:
            for path in (ROOT/sub).rglob('*'):
                if path.is_file() and path.suffix.lower() in ['.py','.tex','.bib','.ipynb','.json','.txt','.md'] and 'outputs' not in path.parts and '__pycache__' not in path.parts:
                    paths.append(path)
        files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))}
        checks=[]
        for lock in ['R1/exp1/outputs/protocol_lock.json','R1/exp2/complements_r4/outputs/implementation_lock.json','R1/exp2/r41_finalisation_v2/outputs/lock.json']:
            record=read(ROOT/lock)
            fields=('code_sha256','files')
            for field in fields:
                for rel,digest in record.get(field,{}).items():
                    if isinstance(digest,str) and len(digest)==64:
                        path=ROOT/rel
                        ok=path.is_file() and sha(path)==digest
                        checks.append(dict(lock=lock,path=rel,ok=ok))
        assert all(c['ok'] for c in checks),[c for c in checks if not c['ok']]
        result=dict(utc=datetime.now(timezone.utc).isoformat(),files=files,prior_lock_checks=checks,ok=True)
        dump(BASE/'protected_before.json',result)
        print(json.dumps(dict(files=len(files),prior_lock_checks=len(checks),ok=True)))
    else:
        before=read(BASE/'protected_before.json')
        changed=[p for p,d in before['files'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=d]
        result=dict(utc=datetime.now(timezone.utc).isoformat(),ok=not changed,tracked_files=len(before['files']),changed=changed,
          training_launched=0,notes='Compared protected source/protocol/manuscript files and prior code locks. Reused-result manifests are recorded by each analysis.')
        dump(BASE/'protected_after.json',result);print(json.dumps(result))
if __name__=='__main__':main()

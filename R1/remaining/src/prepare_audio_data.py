from pathlib import Path
import hashlib,json,tarfile
root=Path(__file__).resolve().parents[1];data=root/'data'
archive=data/'dev-clean.tar.gz'
expected=next(x.split()[0] for x in (data/'md5sum.txt').read_text().splitlines() if x.split()[-1]=='dev-clean.tar.gz')
digest=hashlib.md5(archive.read_bytes()).hexdigest();assert digest==expected,(digest,expected)
destination=data/'librispeech';destination.mkdir(exist_ok=True)
with tarfile.open(archive) as tar:
    members=tar.getmembers()
    for m in members:
        path=(destination/m.name).resolve()
        assert path.is_relative_to(destination.resolve()) and not m.issym() and not m.islnk()
    speakers=sorted({int(m.name.split('/')[2]) for m in members if m.name.endswith('.flac')})
    selected=speakers[:24]
    chosen=[m for m in members if not m.name.endswith('.flac') or int(m.name.split('/')[2]) in selected]
    tar.extractall(destination,members=chosen)
record={'url':'https://www.openslr.org/resources/12/dev-clean.tar.gz','license':'CC BY 4.0',
        'md5':digest,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'calibration_speakers':selected[:4],'test_speakers':selected[4:],
        'selection':'numeric speaker IDs, consecutive disjoint pairs; utterances sorted by relative filename; first 10 seconds after concatenation',
        'sample_rate_original':16000,'sample_rate_experiment':8000,'duration_seconds':10}
(data/'audio_selection.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record))

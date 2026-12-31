import audit as a
DOCUMENTS={f'R1/SOUMISSION_R1/{name}' for name in
           ['DV_ICA_clean.tex','DV_ICA_clean.pdf','Supplementary_material.tex','Supplementary_material.pdf']}

def verify_computation():
    a.study.check_lock()
    old=a.read(a.OUT/'protected_before.json')['files'];now=a.protected()
    changed=[dict(path=p,before=h,now=now.get(p)) for p,h in old.items() if now.get(p)!=h]
    computation_changes=[r for r in changed if r['path'] not in DOCUMENTS]
    if computation_changes:raise RuntimeError('Computational files changed: '+str(computation_changes))
    if a.sha(a.BASE/'audit.py')!=a.read(a.OUT/'code_lock.json')['audit.py']:raise RuntimeError('Audit training source changed')
    if a.read(a.BASE/'protocol.json')!=a.PLAN:raise RuntimeError('Protocol changed')
    return dict(utc=a.utc(),protected_files_total=len(old),protected_files_verified=len(old)-len(changed),
        noncomputation_changes=changed,computational_files_changed=[],
        existing_campaign_results_replaced=False,original_methods_modified=False,
        manuscript_integrity_certified=not changed,
        scope='Read-only analysis after all 78 fits finished. No training resumed, no snapshot replaced, no relock. Manuscript changes are reported and preserved, not attributed to a known author.',
        source_sha256=a.sha(__file__))

def main():
    state=verify_computation()
    a.write_new(a.OUT/'integrity_final.json',state)
    print(state)

if __name__=='__main__':main()

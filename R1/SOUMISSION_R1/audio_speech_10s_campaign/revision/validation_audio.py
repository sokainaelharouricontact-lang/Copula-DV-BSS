import ast
import inspect
import unittest
from pathlib import Path
import numpy as np
from common_audio import *

def validate_original_checks(folder):
    from campaign import guard
    guard(); count=verify_inputs(); env=environment()
    from data_audio import load_sources,fit_gaussian,make_scenario
    from training_audio import fit_iterative,fit_classical,last_before
    from scoring_audio import score
    checks=[]
    def check(name,condition,detail=None):
        checks.append({'name':name,'passed':bool(condition),'detail':detail})
        if not condition:
            save(folder/'checks.json',{'passed':False,'environment':env,'checks':checks})
            raise AssertionError(name+': '+str(detail))
    for path in BASE.glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
    check('python_syntax',True)
    import test_plan
    with (folder/'plan_tests.log').open('x',encoding='utf-8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_plan))
    check('plan_unit_tests',result.wasSuccessful(),{'count':result.testsRun})
    plan=list(tasks()); check('1500_unique_fits',len(plan)==1500 and len({job_id(j) for j in plan})==1500)
    check('no_source_or_A_fit_argument',not {'S','S_np','sources','A','A_true_np'}.intersection(inspect.signature(fit_iterative).parameters))
    check('deadline_does_not_take_future_state',last_before([.1,2.,4.],1.)==0 and last_before([.1,2.],.05) is None)
    selection=read(REMAIN/'data/audio_selection.json')
    check('disjoint_speakers',not set(selection['calibration_speakers']).intersection(selection['test_speakers']))
    records=read(REMAIN/'data/music_pairs/provenance.json')['records']
    ca={r['artist'] for r in records if r['group']=='calibration'}; te={r['artist'] for r in records if r['group']=='test'}
    check('disjoint_artists',len(ca)==2 and len(te)==10 and not ca.intersection(te))
    for condition in cfg()['conditions']:
        for group,n in [('calibration',2),('test',10)]:
            for pair in range(n):
                s,_=load_sources(condition,pair,group)
                expected=54428 if condition=='natural_music' else 80000
                check(f'data_{condition}_{group}_{pair}',s.shape==(expected,2))
    base={'condition':'speech_shared_gain','pair':0,'seed':0,'group':'calibration','method':'DV_calibration'}
    sc=make_scenario(base); other=make_scenario({**base,'condition':'speech_unmodulated'})
    check('paired_conditions_same_mixing',np.array_equal(sc['A_true_np'],other['A_true_np']))
    s,_=load_sources('speech_shared_gain',0,'calibration'); rho=fit_gaussian([s])
    check('calibration_finite',np.isfinite(rho) and abs(rho)<1)
    rng=np.random.default_rng(2412247777)
    for n in (128,513):
        x=rng.normal(size=(n,2)); x[:,1]+=.2*x[:,0]
        for r in (-.14,0.,.15):
            dense=fit_iterative(x,r,'Keziou_full',42,0.,min_updates=3,dtype='float64',blocks=False)
            blocked=fit_iterative(x,r,'Keziou_full',42,0.,min_updates=3,dtype='float64',blocks=True)
            mixed=fit_iterative(x,r,'Keziou_full',42,0.,min_updates=3,dtype='float32',blocks=True)
            err=float(np.max(np.abs(dense['W']-blocked['W'])))
            check(f'blocked64_dense64_n{n}_rho{r}',err<1e-10,err)
            err=float(np.max(np.abs(mixed['W']-blocked['W'])))
            check(f'mixed32_block64_n{n}_rho{r}',err<2e-4,err)
    for condition in ('speech_shared_gain','natural_music'):
        ss,_=load_sources(condition,1,'calibration'); x=ss@np.array([[1.,.2],[-.1,1.]])
        r=fit_gaussian([ss])
        a=fit_iterative(x,r,'Keziou_full',33,0.,min_updates=3,dtype='float64')
        b=fit_iterative(x,r,'Keziou_full',33,0.,min_updates=3,dtype='float32')
        err=float(np.max(np.abs(a['W']-b['W'])))
        check('full_audio_precision_'+condition,err<2e-3,err)
    import importlib.util
    parent=ROOT/'R1/exp8/keziou_blocs_actualisation_20261223'
    spec=importlib.util.spec_from_file_location('exp8_dv_reference_training',parent/'training.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    old=read(parent/'protocol.json'); old['methods_detail']['CopulaDV']['torch_seed']=42
    old['methods_detail']['CopulaDV']['copula_seed']=1276
    x=rng.normal(size=(256,2)); helpers,_,_=originals()
    a=mod.train(x,'gaussian',.1,'CopulaDV',old,helpers,min_updates=3,target_seconds=0.)
    b=fit_iterative(x,.1,'DV_calibration',42,0.,min_updates=3)
    err=float(np.max(np.abs(a['B']@a['transform']-b['W'])))
    check('DV_updates_match_existing_loop',err<1e-7,err)
    for method in ('DV_joint','DV_independence'):
        o=fit_iterative(x,0.,method,42,0.,min_updates=3)
        check('finite_'+method,np.isfinite(o['W']).all() and np.isfinite(o['rho']).all())
    for method in ('FastICA','JADE','SOBI','AMUSE'):
        o=fit_classical(x,method,42,folder/method)
        check('classical_'+method,o['W'].shape==(2,2) and np.isfinite(o['W']).all())
    toy=rng.normal(size=(2048,2)); scene={'S_np':toy,'X_np':toy,'A_eff_np':np.eye(2)}
    m=score(np.eye(2),scene,bss=True)
    check('identity_metric_check',m['Amari']<1e-12 and m['SI_SDR_dB']>100 and m['BSS_SDR_dB']>100,
          {k:m[k] for k in ('Amari','SI_SDR_dB','BSS_SDR_dB')})
    verify_inputs()
    save(folder/'checks.json',{'passed':True,'environment':env,'protected_files':count,'checks':checks,
                              'note':'No precision tolerance may be relaxed automatically after a failure.'})


def validate(folder):
    from campaign import guard
    guard(); count=verify_inputs(); env=environment()
    parent=ROOT/'R1/exp9/audio_validation_20261224'
    old_lock=read(parent/'outputs/validation.lock.json')
    if not old_lock['passed'] or old_lock['manifest_sha256']!=sha(parent/'inputs_manifest.json'):
        raise RuntimeError('Original validation is not compatible')
    old_report=read(Path(old_lock['validation_folder'])/'checks.json')
    if not old_report['passed'] or not all(x['passed'] for x in old_report['checks']):
        raise RuntimeError('Original numerical tests did not pass')
    for name in ('training_audio.py','scoring_audio.py','blocked_full.py','blocked_partial.py','numerics.py'):
        if sha(BASE/name)!=sha(parent/name): raise RuntimeError('Numerical module changed: '+name)
    import runpy
    import subprocess, sys
    subprocess.run([sys.executable,'-B',str(ROOT/'R1/SOUMISSION_R1/audio_experience_7/check_preparation.py')],check=True,cwd=ROOT)
    from data_audio import load_sources
    for condition in cfg()['conditions']:
        for group,n in [('calibration',2),('test',10)]:
            for pair in range(n):
                data,_=load_sources(condition,pair,group)
                if data.shape!=(80000,2): raise RuntimeError('Expected 10-second speech')
    for path in BASE.glob('*.py'): ast.parse(path.read_text(encoding='utf-8-sig'))
    import test_plan
    with (folder/'plan_tests.log').open('x',encoding='utf-8') as log:
        tests=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_plan))
    if not tests.wasSuccessful(): raise RuntimeError('Amended plan tests failed')
    from training_audio import fit_iterative
    x=np.random.default_rng(25122577).normal(size=(128,2))
    short=fit_iterative(x,.006,'Keziou_full',33,0.,min_updates=1)
    long=fit_iterative(x,.006,'Keziou_full',33,0.,min_updates=30)
    double=fit_iterative(x,.006,'Keziou_full',33,0.,min_updates=30,dtype='float64')
    if not np.array_equal(short['W'],long['W'][:2]): raise RuntimeError('Continuation changed its prefix')
    if len(long['times'])!=31: raise RuntimeError('Required 30-step endpoint missing')
    error=float(np.max(np.abs(long['W']-double['W'])))
    if error>=2e-4: raise RuntimeError('30-step precision check failed: '+str(error))
    verify_inputs()
    save(folder/'checks.json',{'passed':True,'environment':env,'protected_files':count,
        'reused_validation':str(old_lock['validation_folder']),
        'unchanged_training_and_kernel_modules':True,'original_audio_mixing_restored':True,'plan_tests':tests.testsRun,
        'continuation_prefix_exact':True,'completed_updates':30,
        'float32_float64_W_max_abs':error,
        'scope':'Synthetic 128-sample arithmetic check only. No new audio training. Full-size numerical checks reused with immutable code/data. Calibration 30-update pilot still required.'})

import itertools
import numpy as np
from scipy.stats import t as student_t, ttest_1samp

def holm(p):
    p=np.asarray(p,dtype=float);assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    order=np.argsort(p,kind='stable');out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def signflip_p(d):
    d=np.asarray(d,dtype=float);n=len(d);assert 1<=n<=20
    threshold=abs(d.sum());tol=1e-12*max(1.,np.abs(d).sum());count=0
    for start in range(0,2**n,8192):
        indices=np.arange(start,min(start+8192,2**n),dtype=np.uint32)
        signs=1.-2.*((indices[:,None]>>np.arange(n,dtype=np.uint32))&1)
        count+=int(np.count_nonzero(np.abs(signs@d)>=threshold-tol))
    return count/(2**n)

def paired(d,metric,m=1,exact=True):
    d=np.asarray(d,dtype=float);assert len(d)>1 and np.isfinite(d).all()
    n=len(d);mean=float(d.mean());sd=float(d.std(ddof=1));se=sd/np.sqrt(n)
    p=float(ttest_1samp(d,0.).pvalue) if sd else (1. if mean==0 else 0.)
    half=float(student_t.ppf(.975,n-1)*se);wide=float(student_t.ppf(1-.05/(2*m),n-1)*se)
    tol=1e-8 if metric=='SNR_dB' else 1e-12;direction=1 if metric=='SNR_dB' else -1
    return dict(n=n,mean_difference=mean,sd_difference=sd,CI95_low=mean-half,CI95_high=mean+half,
        simultaneous_Bonferroni_low=mean-wide,simultaneous_Bonferroni_high=mean+wide,
        p_t=p,p_signflip=signflip_p(d) if exact else None,
        wins_first=int(np.sum(direction*d>tol)),ties=int(np.sum(abs(d)<=tol)),losses_first=int(np.sum(direction*d<-tol)))

def comparisons(frame,group_columns,labels,interaction=None):
    tests=[];individual=[];metrics=('SNR_dB','Amari')
    terms=[(a+'_minus_'+b,[(1,a),(-1,b)]) for a,b in itertools.combinations(labels,2)]
    if interaction:terms.append(('reference_algorithm_interaction',interaction))
    for group,sub in frame.groupby(group_columns,sort=True):
        if not isinstance(group,tuple):group=(group,)
        context=dict(zip(group_columns,group));family_size=len(terms)*len(metrics)
        tables={label:sub[sub.label==label].set_index('seed') for label in labels}
        seeds=sorted(tables[labels[0]].index)
        assert len(seeds)==20 and all(sorted(v.index)==seeds and v.index.is_unique for v in tables.values())
        start=len(tests)
        for name,term in terms:
            for metric in metrics:
                values=[sum(sign*float(tables[label].loc[seed,metric]) for sign,label in term) for seed in seeds]
                row=dict(**context,contrast=name,metric=metric,Holm_family_size=family_size,**paired(values,metric,family_size))
                if name=='reference_algorithm_interaction':row.update(wins_first=None,ties=None,losses_first=None)
                tests.append(row)
                individual.extend(dict(**context,contrast=name,metric=metric,seed=seed,difference=float(value)) for seed,value in zip(seeds,values))
        for key in ('p_t','p_signflip'):
            for row,value in zip(tests[start:],holm([r[key] for r in tests[start:]])):
                row[key+'_Holm']=float(value);row[key+'_Holm_reject_05']=bool(value<.05)
    for key in ('p_t','p_signflip'):
        for row,value in zip(tests,holm([r[key] for r in tests])):row[key+'_Holm_all_groups']=float(value)
    return tests,individual

def preflight():
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])
    assert signflip_p([1.,2.])==.5 and signflip_p([0.,0.])==1.
    r=paired([1.,2.,3.],'SNR_dB',3)
    assert r['mean_difference']==2 and r['wins_first']==3 and r['simultaneous_Bonferroni_low']<r['CI95_low']
    return dict(Holm_fixture=True,exact_signflip_fixture=True,paired_CI_fixture=True)

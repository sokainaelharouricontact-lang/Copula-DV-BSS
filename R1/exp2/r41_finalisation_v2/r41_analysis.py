from r41_common import *
import itertools,html,zipfile
import pandas as pd
from scipy.stats import t as student_t
from r41_stats import paired,holm,signflip_p,preflight as stats_preflight
from r41_diagnostics import density_report,diagnostics_a,quality_b
def terms(panel):
    if panel=='b':return [(a+'_minus_'+b,[(1,a),(-1,b)],'reference') for a,b in itertools.combinations(CFG['b_targets'],2)]
    out=[];refs=CFG['a_targets'];label=lambda k,s:k+'__'+s
    for s in ('identity','signaware'):
        for a,b in itertools.combinations(refs,2):out.append((s+'_'+a+'_minus_'+b,[(1,label(a,s)),(-1,label(b,s))],'reference_within_initialization'))
    for k in refs:out.append((k+'_signaware_minus_identity',[(1,label(k,'signaware')),(-1,label(k,'identity'))],'initialization_within_reference'))
    for k in refs[1:]:
        out.append((k+'_interaction_vs_fgm',[(1,label(k,'signaware')),(-1,label(k,'identity')),(-1,label('fgm_exact','signaware')),(1,label('fgm_exact','identity'))],'interaction'))
        out.append((k+'_reference_marginal_minus_fgm',[(.5,label(k,s)) for s in ('identity','signaware')]+[(-.5,label('fgm_exact',s)) for s in ('identity','signaware')],'reference_marginal'))
    out.append(('initialization_marginal',[(.25,label(k,'signaware')) for k in refs]+[(-.25,label(k,'identity')) for k in refs],'initialization_marginal'))
    return out
def statistical_smoke():
    checks=stats_preflight();assert len(terms('a'))==23 and len(terms('b'))==6
    for panel in ('a','b'):
        for name,term,role in terms(panel):assert abs(sum(c for c,_ in term))<1e-12
    checks['factorial_contrasts']=23;checks['confirmation_contrasts']=6;return checks
def inference(frame,folder):
    rows=[];diffs=[];definitions=[]
    for panel in ('a','b'):
        sub=frame[(frame.panel==panel)&(frame.criterion=='KL30')];tables={k:v.set_index('seed') for k,v in sub.groupby('label')};seeds=CFG[panel+'_seeds'];start=len(rows)
        for table in tables.values():assert sorted(table.index)==seeds and table.index.is_unique
        for name,term,role in terms(panel):
            definitions.append(dict(panel=panel,contrast=name,role=role,coefficients=I.json.dumps(term)))
            for metric in ('SNR_dB','Amari','SIR_dB','success'):
                values=np.asarray([sum(c*float(tables[label].loc[s,metric]) for c,label in term) for s in seeds])
                m=len(terms(panel))*(1 if metric=='success' else 3);r=paired(values,'Amari' if metric=='Amari' else 'SNR_dB',m)
                if metric=='success':
                    sample=rng(1899500000,900+len(rows)).choice(values,size=(20000,20),replace=True).mean(1)
                    r['CI95_low'],r['CI95_high']=map(float,np.quantile(sample,[.025,.975]));r['simultaneous_Bonferroni_low']=None;r['simultaneous_Bonferroni_high']=None
                if len(term)!=2 or any(abs(c)!=1 for c,_ in term):r.update(wins_first=None,ties=None,losses_first=None)
                row=dict(panel=panel,contrast=name,role=role,metric=metric,Holm_family=panel+('_success' if metric=='success' else '_continuous'),family_size=m,CI_method='paired percentile bootstrap20000' if metric=='success' else 'paired t',**r)
                row['p_primary']=r['p_signflip'] if metric=='success' else r['p_t'];rows.append(row)
                diffs.extend(dict(panel=panel,contrast=name,metric=metric,seed=s,difference=float(d)) for s,d in zip(seeds,values))
        for family in ('continuous','success'):
            items=[r for r in rows[start:] if r['Holm_family']==panel+'_'+family]
            for key in ('p_primary','p_signflip'):
                for r,value in zip(items,holm([r[key] for r in items])):r[key+'_Holm']=float(value)
        for r,value in zip(rows[start:],holm([r['p_primary'] for r in rows[start:]])):r['p_Holm_all_outcomes_panel']=float(value)
    I.csv_new(folder/'paired_tests_Holm.csv',rows);I.csv_new(folder/'paired_differences.csv',diffs);I.csv_new(folder/'contrast_definitions.csv',definitions)
    return pd.DataFrame(rows)
def collect():
    rows=[];candidates=[];costs=[];reuse=[];training=[]
    for panel in ('a','b'):
        for seed in CFG[panel+'_seeds']:
            d,meta=prepare(seed);s=test_sources(seed)
            if panel=='b':
                saved=read(OUT/'b/results'/f'{seed}.json')
                for k in CFG['b_targets']:assert saved['selection_sha256'][k]==sha(selection_path(seed,k))
            for kind in CFG[panel+'_targets']:
                t,_=target(seed,kind)
                names=['identity']+[name for name,_,_ in specs()] if panel=='a' else [name for name,_,_ in specs()]
                measured={}
                for name in names:
                    r,z=get_fit(panel,seed,kind,name);m=metrics(s,z['B'],d);measured[name]=m
                    if panel=='b':assert abs(saved['metrics'][kind][name]['SNR_dB']-m['SNR_dB'])<1e-8
                    elif name!='identity':assert abs(read(OLD.OUT/'cases'/kind/str(seed)/'result.json')['metrics'][name]['SNR_dB']-m['SNR_dB'])<1e-8
                    candidates.append(dict(panel=panel,seed=seed,target=kind,candidate=name,**{k:m[k] for k in ('SNR_dB','Amari','SIR_dB','SIR_gain_dB','success','cond_W')},fit_seconds=r['seconds'],origin=r['origin']))
                    reuse.append(dict(panel=panel,seed=seed,target=kind,candidate=name,origin=r['origin'],state_path=r['state_path'],state_sha256=r['state_sha256']))
                    training.append(dict(panel=panel,seed=seed,target=kind,candidate=name,final_DV_loss=float(z['loss'][-1]),loss_min=float(z['loss'].min()),updates=len(z['loss'])))
                sel=read(OLD.OUT/'cases'/kind/str(seed)/'selection.json') if panel=='a' else read(selection_path(seed,kind))
                c=sel['costs'];best=max(measured[name]['SNR_dB'] for name,_,_ in specs())
                for bins,name in sel['choices'].items():
                    total=sum(c[k] for k in ('fits_seconds','preprocessing_seconds','initializer_seconds','calibration_seconds'))+c['grid_seconds'][bins]+c['selection_seconds'][bins]
                    label=kind+'__signaware' if panel=='a' else kind;m=measured[name]
                    rows.append(dict(panel=panel,seed=seed,target=kind,strategy='signaware',label=label,criterion='KL'+bins,selected=name,family=t.family,parameter=t.param,**{k:m[k] for k in ('SNR_dB','Amari','SIR_dB','SIR_gain_dB','success','cond_W')},regret=best-m['SNR_dB'],best_available_SNR=best,operational_seconds=total))
                    costs.append(dict(panel=panel,seed=seed,target=kind,strategy='signaware',criterion='KL'+bins,**{k:c[k] for k in ('fits_seconds','preprocessing_seconds','initializer_seconds','calibration_seconds')},grid_seconds=c['grid_seconds'][bins],selection_seconds=c['selection_seconds'][bins],operational_seconds=total))
                if panel=='a':
                    m=measured['identity'];fit=get_fit(panel,seed,kind,'identity')[0]['seconds'];total=meta['pre_seconds']+fit
                    rows.append(dict(panel=panel,seed=seed,target=kind,strategy='identity',label=kind+'__identity',criterion='KL30',selected='identity',family=t.family,parameter=t.param,**{k:m[k] for k in ('SNR_dB','Amari','SIR_dB','SIR_gain_dB','success','cond_W')},regret=0.,best_available_SNR=m['SNR_dB'],operational_seconds=total))
                    costs.append(dict(panel=panel,seed=seed,target=kind,strategy='identity',criterion='KL30',fits_seconds=fit,preprocessing_seconds=meta['pre_seconds'],initializer_seconds=0.,calibration_seconds=0.,grid_seconds=0.,selection_seconds=0.,operational_seconds=total))
            print(utc(),'COLLECTED',panel,seed,flush=True)
    return pd.DataFrame(rows),candidates,costs,reuse,training
def summarize(frame):
    rows=[]
    for group,sub in frame.groupby(['panel','criterion','label']):
        r=dict(zip(['panel','criterion','label'],group));r['n']=len(sub)
        for metric in ('SNR_dB','Amari','SIR_dB','SIR_gain_dB','operational_seconds','regret'):
            x=sub[metric].to_numpy();mean=float(x.mean());sd=float(x.std(ddof=1));half=float(student_t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x)))
            r.update({metric+'_mean':mean,metric+'_std':sd,metric+'_median':float(np.median(x)),metric+'_min':float(x.min()),metric+'_max':float(x.max()),metric+'_mean_CI95_low':mean-half,metric+'_mean_CI95_high':mean+half})
        n=len(sub);count=int(sub.success.sum());p=count/n;z=1.959963984540054;center=(p+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        r.update(successes=count,failures=n-count,success_rate=p,success_Wilson95_low=center-half,success_Wilson95_high=center+half,best_SNR_selected=int((sub.regret<1e-8).sum()),regret_le1=int((sub.regret<=1).sum()))
        rows.append(r)
    return pd.DataFrame(rows)
def make_plots(frame,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for panel in ('a','b'):
        sub=frame[(frame.panel==panel)&(frame.criterion=='KL30')];labels=list(sub.label.unique());fig,axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
        for ax,metric in zip(axes,('SNR_dB','Amari')):
            for seed,g in sub.groupby('seed'):
                vals=g.set_index('label').loc[labels,metric];ax.plot(range(len(labels)),vals,alpha=.2,color='gray',linewidth=.7)
            means=sub.groupby('label')[metric].mean().reindex(labels);ax.plot(range(len(labels)),means,'o-',color='tab:blue',linewidth=2,label='Moyenne20 graines')
            ax.set_xticks(range(len(labels)),[v.replace('__','\n') for v in labels],rotation=40,ha='right');ax.set_ylabel(metric);ax.grid(axis='y',alpha=.2);ax.legend()
        fig.suptitle('R4.1.'+panel+' — toutes les graines appariées');fig.savefig(folder/f'paired_{panel}.png',dpi=160);plt.close(fig)
def report_html(dest,summary,tests,density,frame):
    table=lambda f:f.to_html(index=False,float_format=lambda v:f'{v:.6g}',border=0)
    main=summary[summary.criterion=='KL30'];columns=['label','n','SNR_dB_mean','SNR_dB_std','SNR_dB_median','SNR_dB_min','Amari_mean','SIR_dB_mean','successes','success_rate','operational_seconds_median','regret_mean','best_SNR_selected']
    dt=pd.read_csv(DOUT/'paired_tests_Holm.csv');dp=dt[(dt.cohort=='confirmation')&(dt.strategy=='fastica')&(dt.metric=='SNR_dB')]
    ds=pd.read_csv(DOUT/'summary.csv');ds=ds[(ds.cohort=='confirmation')&(ds.strategy=='fastica')]
    dq=pd.read_csv(DOUT/'source_Kendall_summary.csv');dc=pd.read_csv(DOUT/'operational_cost_summary.csv')
    cal=pd.read_csv(dest/'calibration_candidates.csv');family=cal[cal.selected].groupby('family').size().reset_index(name='graines');family.to_csv(dest/'selected_families.csv',index=False)
    fgm=cal[cal.family=='fgm'];err=fgm.FGM_parameter_error;param=pd.DataFrame([dict(n=len(err),mean_estimate=fgm.parameter.mean(),bias=err.mean(),SD=err.std(ddof=1),MAE=abs(err).mean(),RMSE=np.sqrt((err**2).mean()),min=fgm.parameter.min(),max=fgm.parameter.max())]);param.to_csv(dest/'parameter_estimation_summary.csv',index=False)
    quality=pd.read_csv(dest/'reference_quality_individual.csv');qs=quality.groupby('target')[['mean_logpdf','MMD_squared','KL10','KL20','KL30','CDF_RMSE']].agg(['mean','std']);qs.to_csv(dest/'reference_quality_summary.csv')
    land=pd.read_csv(dest/'diagnostics_a/landscape_minima.csv');ls=land.groupby('reference')[['aligned_angular_RMS_degrees','check_difference_min_minus_true','SNR_diagnostic_min']].agg(['mean','std','median','min','max']);ls.to_csv(dest/'landscape_summary.csv')
    sep=pd.read_csv(dest/'diagnostics_a/separator_divergences.csv');sp=sep.groupby(['reference','separator'])[['KL10','KL20','KL30','CDF_RMSE','MMD_squared']].mean().reset_index();sp.to_csv(dest/'separator_divergence_summary.csv',index=False)
    sessions=[dict(file=relative(p),**read(p)) for p in sorted((OUT/'sessions').glob('*_end.json'))];I.csv_new(dest/'execution_sessions.csv',sessions)
    cost=pd.read_csv(dest/'operational_costs.csv');csummary=cost[cost.criterion=='KL30'].groupby(['panel','strategy','target']).agg({k:['mean','median','min','max'] for k in cost.columns if k.endswith('_seconds')});csummary.to_csv(dest/'operational_cost_summary.csv')
    links=''.join(f'<li><a href="{html.escape(p.name)}">{html.escape(p.name)}</a></li>' for p in sorted(dest.glob('*.csv')))
    at=tests[(tests.panel=='a')&(tests.metric=='SNR_dB')];bt=tests[(tests.panel=='b')&(tests.metric=='SNR_dB')]
    show=['contrast','mean_difference','CI95_low','CI95_high','wins_first','ties','losses_first','p_primary_Holm','p_signflip_Holm','p_Holm_all_outcomes_panel']
    text=f'''<!doctype html><html lang="fr"><meta charset="utf-8"><title>R4.1 — finalisation expérimentale</title><style>body{{font:16px/1.5 system-ui;max-width:1400px;margin:30px auto;padding:20px;color:#182536}}h1,h2{{color:#103b65}}table{{display:block;overflow:auto;border-collapse:collapse;font-size:12px;margin:15px 0}}td,th{{border:1px solid #cad4df;padding:7px;text-align:right}}th{{background:#edf3f8}}img{{max-width:100%}}.note{{padding:15px;background:#fff5db;border-left:4px solid #bd8b22}}pre{{white-space:pre-wrap;font-size:12px}}</style>
<h1>R4.1 : références, initialisation et connaissance oracle</h1><p>Rapport scientifique séparé. Aucun manuscrit, réponse aux reviewers ni méthode originale modifié. Les résultats défavorables et toutes les graines sont conservés. Aucune expérience dimensionnelle, audio ou de dépendance forte.</p>
<h2>R4.1.d — facteur latent, résultats existants uniquement</h2><p>Aucun nouvel entraînement. Analyse appariée rétrospective :22 hypothèses SNR/Amari par cohorte et initialisation (10 paires de5 méthodes + interaction algorithme/référence), Holm conjoint. Correction globale66 fournie en sensibilité. IC ponctuels et simultanés Bonferroni distincts ; inversion exacte des signes en sensibilité. Le rapport détaillé est reproduit sans modification dans <a href="r41d/rapport_R41d.html">R41d</a>.</p>{table(ds)}{table(dp[['contrast','mean_difference','CI95_low','CI95_high','wins_first','ties','losses_first','p_t_Holm','p_t_Holm_all_groups']])}
<p class="note">La comparaison DV-bêta contre Keziou-bêta donne +5,28dB et16 victoires/20, mais p Holm=.438 : elle ne justifie pas une supériorité statistique après correction. DV-bêta contre DV-paramétrique reste significatif ; le résultat contre FastICA dépend de la famille de multiplicité (p=.024 pour22, p=.0575 pour66). Le meilleur candidat SNR n'est choisi que4fois/20 ; le regret et les cas défavorables sont conservés. La référence bêta n'améliore pas toutes les mesures de qualité : le KL20 indépendant reste défavorable dans l'étude factorielle.</p>
<h3>Kendall réel et coûts complets du facteur latent</h3>{table(dq)}{table(dc)}
<h2>R4.1.a — plan4 références ×2 initialisations</h2><p>Vingt graines appariées du benchmark FGM(.9), tau=.2, mêmes observations et prétraitements.640 candidats sign-aware et20 identités FGM existants réutilisés,60 nouvelles identités. La sélection sign-aware KL30 est fixée et non oracle. Les résultats de ce benchmark existaient partiellement : ceci est une extension contrôlée, pas une confirmation entièrement nouvelle.</p>{table(main[main.panel=='a'][columns])}<img src="paired_a.png" alt="Toutes les performances appariées A">
<h3>Effets de référence, d'initialisation et interaction</h3><p>23 contrastes définis dans contrast_definitions.csv. Famille primaire de69 tests continus (SNR,Amari,SIR) avec Holm ;23 tests de réussite corrigés séparément ; correction combinée92 en sensibilité. Comparaisons bilatérales, unité statistique=la graine. Les tests de réussite utilisent l'inversion exacte des différences, les IC une bootstrap appariée. Les IC t ponctuels ne remplacent pas les p corrigées.</p>{table(at[show])}
<p class="note">L'interaction mesure si le bénéfice de l'initialisation change avec la référence. La baisse historique de13,40dB ne peut pas être décomposée numériquement à partir d'un autre générateur, d'autres graines ou prétraitements. Ces contrôles testent les mécanismes dans le protocole présent ; ils ne constituent pas une reproduction exacte de l'ancienne Exp.4.</p>
<h3>Densités, KL, CDF et MMD à Kendall identique</h3><p>FGM,gaussienne,AMH ont tau=.2 ; indépendance tau=0. KL dans les deux sens, JS,Hellinger,TV,L2. CDF intégrée et MMD population au mélange de noyaux gaussiens sigma .05,.1,.2,.4. Résolutions128/256 pour densités,64/128 pour CDF,32/64/128 pour MMD. Les erreurs de résolution sont fournies, et ne sont pas des IC statistiques. Les images évitent seulement les bords ; les intégrales couvrent le carré unité.</p>{table(pd.DataFrame(density))}<img src="densities/densities.png" alt="Densités communes"><img src="densities/density_differences.png" alt="Différences de densités">
<h3>Vrai séparateur, initialisations et séparateurs finaux</h3><p>Évaluation indépendante sur le flux206, jamais utilisé pour sélectionner. Les8 orientations du vrai séparateur sont des diagnostics oracle explicites. Les loss DV finales sont conservées séparément ; des critiques neuronaux différents rendent ces loss impropres à une comparaison directe de divergences.</p>{table(sp[~sp.separator.str.startswith('true_oracle')])}
<h3>Paysage en dimension2</h3><p>Pour chacune des20 graines : grille des deux angles de lignes normalisées sur[-180,180), pas5°, puis raffinement.5° dans±5° autour du minimum maillé et du vrai séparateur. Exclusion uniquement des matrices numériquement singulières. Les minima diagnostiques sont réévalués sur un second flux indépendant207. Toutes les surfaces et orientations sont enregistrées. Il s'agit du KL empirique discrétisé, pas d'une preuve sur le minimum global de l'objectif neuronal DV. La distance angulaire alignée retire les ambiguïtés pour mesurer la récupération, sans modifier les scores des copules.</p>{ls.to_html(float_format=lambda v:f'{v:.6g}')}
{''.join(f'<img src="diagnostics_a/landscape_{s}.png" alt="Paysage graine {s}">' for s in CFG['diagnostic_seeds_for_figures'])}
<h2>R4.1.b — confirmation sur20 nouvelles graines</h2><p>Graines1840000000–1840000019, génération directe par quantiles inverses sans rank matching des sources. V1FGM exacte,V2FGM calibrée,V3famille/paramètre calibrés,V4bêta empirique. Huit signes/ordres pour chaque référence, y compris les configurations non symétriques. Toutes les sélections sont enregistrées avant la génération du test de la graine. Aucune adaptation par SNR.</p>{table(main[main.panel=='b'][columns])}<img src="paired_b.png" alt="Toutes les performances appariées B">
<p>Six paires,18 tests continus corrigés ensemble par Holm ;6 tests de réussite séparés, correction globale24 en sensibilité. Tous les écarts individuels, IC et résultats candidats sont exportés.</p>{table(bt[show])}
<h3>Estimation du paramètre et de la famille</h3>{table(param)}{table(family)}<p>L'erreur theta−.9 n'a de sens que dans la famille FGM ; les paramètres des autres familles ne sont pas soustraits à thetaFGM. Les fréquences AIC sont fournies en diagnostic, sans sélectionner une nouvelle variante sur les résultats.</p>
<h3>Qualité indépendante des références</h3>{qs.to_html(float_format=lambda v:f'{v:.6g}')}
<h3>Coûts et réutilisation</h3><p>Chaque coût opérationnel facture tous les candidats de la méthode, même réutilisés, ainsi que préparation,FastICA,calibration,construction de grille et sélection. Identité : un ajustement et préparation, aucune sélection. Les sensibilités et diagnostics sont séparés de l'exploitation principale. Les temps physiques des sessions ne sont pas assimilés aux coûts logiques de réexécution.</p>{table(pd.DataFrame(sessions))}{csummary.to_html(float_format=lambda v:f'{v:.6g}')}
<h2>Métriques et limitations</h2><ul><li>SNR et Amari originaux inchangés. SIR projectif instantané : projection sur l'espace de toutes les sources moins projection sur la source cible. Dans ce modèle sans bruit, il coïncide avec le SNR ; il n'apporte donc pas une preuve indépendante. SIR_gain_dB fournit séparément le rapport des contributions algébriques W*A, calculé sur les signaux réels sans hypothèse d'indépendance.</li><li>Réussite : SNR≥30dB, seuil préexistant. Moyennes,écarts-types, médianes,minima,IC de moyenne et Wilson de réussite figurent dans summary.csv. Les huit candidats sont corrélés : ils ne sont jamais traités comme huit répétitions indépendantes.</li><li>Calibration externe :4000 réalisations conjointes,2000 autres pour choisir la famille ; évaluation4000 autres. Cela nécessite des sources de calibration accessibles et représentatives. Ce n'est pas une estimation entièrement aveugle depuis les seuls mélanges. Aucune estimation conjointe copule/séparateur n'a été ajoutée.</li><li>La famille inconnue reste choisie parmi sept familles préspécifiées. Un bon score de copule ne garantit ni identifiabilité ni bon SNR. Le regret SNR est calculé seulement après sélection et n'est pas un critère pratique.</li><li>Les références paramétriques, la sélection automatique et la grille KL peuvent échouer. Toutes les sensibilités KL10/20 sont conservées ; elles ne remplacent pas KL30. La copule bêta finie n'a pas nécessairement les symétries de population.</li><li>Vingt graines, dimension2 et vrai processus FGM pour A/B : aucune généralisation automatique aux dépendances physiques,aux grandes dimensions ou à l'audio. R4.1.d traite séparément le facteur latent et ses limites.</li></ul>
<h2>Fichiers complets</h2><p><a href="protocol.json">Protocole figé</a> · <a href="audit.json">Audit final</a> · <a href="resultats_R41_finalisation.zip">Archive</a></p><ul>{links}</ul>
<p>Références : <a href="https://www.jmlr.org/papers/v13/gretton12a.html">MMD</a> ; <a href="https://arxiv.org/abs/1607.04430">copule bêta empirique</a> ; <a href="https://search.r-project.org/CRAN/refmans/copBasic/html/AMHcop.html">AMH et Kendall</a> ; <a href="https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html">Holm</a>. Formules exactes de métriques et diagnostics disponibles dans les scripts archivés.</p></html>'''
    (dest/'rapport_complet_R41.html').write_text(text,encoding='utf-8')
def main():
    check(full=True);start=time.perf_counter();dest=OUT/'delivery'/stamp();dest.mkdir(parents=True)
    frame,candidates,costs,reuse,training=collect();frame.to_csv(dest/'individual_metrics.csv',index=False)
    I.csv_new(dest/'all_candidates.csv',candidates);I.csv_new(dest/'operational_costs.csv',costs);I.csv_new(dest/'reuse_manifest.csv',reuse);I.csv_new(dest/'training_loss_diagnostic_only.csv',training)
    summary=summarize(frame);summary.to_csv(dest/'summary.csv',index=False);tests=inference(frame,dest)
    make_plots(frame,dest);density=density_report(dest/'densities');quality_b(dest);diagnostics_a(dest/'diagnostics_a')
    (dest/'r41d').mkdir()
    for p in DOUT.iterdir():
        if p.is_file():(dest/'r41d'/p.name).write_bytes(p.read_bytes())
    (dest/'protocol.json').write_bytes((BASE/'protocol.json').read_bytes());report_html(dest,summary,tests,density,frame)
    check(full=True);assert len(candidates)==1360 and len(frame[(frame.criterion=='KL30')])==240
    audit=dict(ok=True,utc=utc(),protected_unchanged=True,logical_candidates=len(candidates),new_fits=sum(r['origin']=='new' for r in reuse if not(r['panel']=='a' and r['candidate']!='identity')),new_in_this_extension=sum(r['origin']=='new' for r in reuse if r['panel']=='b' or r['candidate']=='identity'),prior_signaware_candidates=640,prior_identity_candidates=20,exact_aliases=sum(r['origin']=='identical_target_alias' for r in reuse if r['panel']=='b'),analysis_seconds=time.perf_counter()-start,all20_seeds_retained=True,files={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()})
    write(dest/'audit.json',audit)
    archive=dest/'resultats_R41_finalisation.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(BASE.rglob('*')):
            if p.is_file() and p!=archive and p.suffix!='.pyc':z.write(p,str(p.relative_to(BASE)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None;entries=len(z.infolist())
    write(dest/'archive_verification.json',dict(CRC_ok=True,entries=entries,sha256=sha(archive),bytes=archive.stat().st_size))
    print('REPORT COMPLETE',dest,flush=True);print(summary[summary.criterion=='KL30'][['panel','label','SNR_dB_mean','SNR_dB_std','Amari_mean','successes','operational_seconds_median']].to_string(index=False),flush=True)
if __name__=='__main__':guarded('analysis',main)

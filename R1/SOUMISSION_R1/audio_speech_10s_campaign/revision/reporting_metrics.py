from scoring_audio import score as original_score

def add_worst_source(row):
    result=dict(row)
    for name in ('SI_SDR','SIR_linear','BSS_SDR','BSS_SIR','BSS_SAR'):
        values=row.get(name+'_per_source')
        result[name+'_worst_dB']=min(values) if values is not None and len(values) else None
    return result

def score(w,scenario,bss=False):
    return add_worst_source(original_score(w,scenario,bss=bss))

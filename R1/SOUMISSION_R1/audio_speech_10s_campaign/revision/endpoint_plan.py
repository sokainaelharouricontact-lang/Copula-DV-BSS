from common_audio import cfg

def fixed_case(job):
    return job['seed'] == cfg()['fixed_update_comparison']['mix_seed']

def minimum_updates(job):
    if job['method'].startswith('DV_'):
        return cfg()['fixed_update_comparison']['dv_updates']
    return cfg()['fixed_update_comparison']['keziou_updates'] if fixed_case(job) else 1

def endpoint_plan(job, times, budgets, iterative=True, classical_seconds=None):
    from training_audio import last_before
    decisions=[]
    for name,budget in zip(('half','primary','double'),budgets):
        index=last_before(times,budget) if iterative else (0 if classical_seconds<=budget else None)
        decisions.append({'endpoint':name,'index':index,'budget_seconds':budget})
    if iterative:
        steps=([cfg()['fixed_update_comparison']['dv_updates']] if job['method'].startswith('DV_')
               else cfg()['fixed_update_comparison']['keziou_checkpoints'])
        for step in steps:
            if step<len(times):
                decisions.append({'endpoint':f'update_{step}','index':step,'budget_seconds':None})
    else:
        decisions.append({'endpoint':'final','index':0,'budget_seconds':None})
    if fixed_case(job):
        index=minimum_updates(job) if iterative else 0
        if iterative and index>=len(times):
            raise RuntimeError('Required fixed-update endpoint was not reached; no replacement by initialization')
        decisions.append({'endpoint':'fixed','index':index,'budget_seconds':None})
    return decisions

def required_mix_count(endpoint,method=''):
    return 1 if endpoint=='fixed' or (method.startswith('Keziou') and endpoint.startswith('update_')) else len(cfg()['mix_seeds'])

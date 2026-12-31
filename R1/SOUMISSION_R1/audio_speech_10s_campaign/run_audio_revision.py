import argparse,json,sys,runpy
from pathlib import Path
BASE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',nargs='?',default='plan',choices=['plan','check','validate','pilot','run','status','analyze'])
    parser.add_argument('--max-fits',type=int,default=100)
    args=parser.parse_args()
    if not 1<=args.max_fits<=1500:parser.error('--max-fits must be between 1 and 1500')
    if args.command=='plan':
        p=json.loads((BASE/'revision/protocol.json').read_text(encoding='utf-8'))
        print(json.dumps({'state':'prepared_not_executed','conditions':p['conditions'],
            'pairs_per_condition':len(p['pairs']),'mixes_per_pair':len(p['mix_seeds']),
            'methods':p['methods'],'expected_fits':p['expected_fits'],
            'fixed_endpoints':p['fixed_update_comparison'],'limitations':p['scope_limits']},indent=2))
        return
    if args.command=='check':
        runpy.run_path(str(BASE/'check_preparation.py'),run_name='__main__');return
    sys.path.insert(0,str(BASE/'revision'))
    sys.argv=[str(BASE/'revision/campaign.py'),args.command,'--max-fits',str(args.max_fits)]
    runpy.run_path(str(BASE/'revision/campaign.py'),run_name='__main__')
if __name__=='__main__':main()

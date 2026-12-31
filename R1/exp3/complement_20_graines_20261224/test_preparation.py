import ast, json, unittest
from pathlib import Path
import campaign as c

class PreparationTests(unittest.TestCase):
    def test_task_count_and_unique(self):
        tasks=list(c.tasks());self.assertEqual(len(tasks),120)
        self.assertEqual(len({c.case_key(t['D'],t['seed'],t['config']) for t in tasks}),120)
    def test_only_missing_seeds(self):
        for task in c.tasks():self.assertIn(task['seed'],range(5,20))
    def test_baselines_never_trained(self):
        for task in c.tasks():self.assertNotIn(task['config'],['h128_b1024','h256_b1024'])
    def test_each_extended_cell_has_fifteen(self):
        tasks=list(c.tasks())
        for d in (2,5):
            for config in c.cfg()['configurations']:
                if config['extend']:self.assertEqual(sum(t['D']==d and t['config']==config['name'] for t in tasks),15)
    def test_reuse_covers_remaining_120(self):
        reused=c.read(c.BASE/'reuse_index.json');self.assertEqual(len(reused),120)
        keys={(x['D'],x['seed'],x['config']) for x in reused}
        new={(x['D'],x['seed'],x['config']) for x in c.tasks()}
        self.assertFalse(keys&new);self.assertEqual(len(keys|new),240)
        for d in (2,5):
            for v in c.cfg()['configurations']:
                self.assertEqual({seed for dim,seed,name in keys|new if dim==d and name==v['name']},set(range(20)))
    def test_configuration_unchanged(self):
        p=c.cfg();self.assertEqual(p['training']['updates'],800)
        self.assertEqual(p['training']['milestones'],[300]);self.assertEqual(p['training']['torch_seed'],42)
        self.assertEqual(p['training']['copula_seed'],1234);self.assertEqual(p['training']['learning_rate'],.001)
    def test_no_source_argument_to_train(self):
        tree=ast.parse((c.BASE/'campaign.py').read_text(encoding='utf-8'))
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='train']
        self.assertEqual(len(calls),2)
        for call in calls:
            self.assertEqual(ast.unparse(call.args[0]),"data['X_np']")
            self.assertTrue(all('snr' not in kw.arg.lower() for kw in call.keywords))
    def test_desktop_apps_allowed(self):
        self.assertEqual(c.conflicting_processes({1:'python',2:'chrome',3:'snippingtool',4:'calculatorapp'},[1,2,3,4],1),[])
    def test_other_campaign_blocks(self):
        self.assertEqual(len(c.conflicting_processes({1:'python',2:'python',3:'octave-cli'},[1,2],1)),2)
    def test_unknown_gpu_client_blocks(self):
        self.assertEqual(len(c.conflicting_processes({1:'python'},[1,9],1)),1)
    def test_all_python_files_parse(self):
        for p in c.BASE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'),filename=str(p))

if __name__=='__main__':unittest.main(verbosity=2)

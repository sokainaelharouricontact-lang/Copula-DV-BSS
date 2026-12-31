import unittest
from common_audio import cfg,tasks,job_id

class PlanTests(unittest.TestCase):
    def test_count(self):
        jobs=list(tasks()); self.assertEqual(len(jobs),1000)
        self.assertEqual(len(set(map(job_id,jobs))),1000)
    def test_conditions(self):
        self.assertEqual(len(cfg()['conditions']),2)
        self.assertEqual(len(cfg()['pairs']),10)
        self.assertEqual(len(cfg()['mix_seeds']),5)
    def test_no_fastica_start(self):
        self.assertIn('One identity start',cfg()['reference']['symmetry'])
    def test_original_audio_keziou_budget(self):
        self.assertEqual(cfg()['keziou']['lr'],.08)
        self.assertEqual(cfg()['keziou']['schedule_power'],0.)
    def test_multiplicity_counts(self):
        self.assertEqual(len(cfg()['conditions'])*(len(cfg()['methods'])-1)*2,36)



class FixedEndpointTests(unittest.TestCase):
    def test_predefined_subset(self):
        from endpoint_plan import fixed_case,minimum_updates
        jobs=[j for j in tasks() if j['method']=='Keziou_full']
        selected=[j for j in jobs if fixed_case(j)]
        self.assertEqual(len(selected),20)
        self.assertEqual({j['seed'] for j in selected},{0})
        self.assertEqual(sum(minimum_updates(j)==30 for j in jobs),20)
        self.assertEqual(sum(minimum_updates(j)==1 for j in jobs),80)
    def test_no_retroactive_deadline(self):
        from endpoint_plan import endpoint_plan
        j={'method':'Keziou_full','seed':0}
        times=[.01]+[27.*i for i in range(1,31)]
        out=endpoint_plan(j,times,[4.62,9.24,18.47])
        self.assertEqual([r['index'] for r in out[:3]],[0,0,0])
        self.assertEqual(next(r['index'] for r in out if r['endpoint']=='fixed'),30)
        self.assertTrue({'update_1','update_5','update_10','update_30'}.issubset({r['endpoint'] for r in out}))
    def test_missing_fixed_is_error(self):
        from endpoint_plan import endpoint_plan
        with self.assertRaises(RuntimeError): endpoint_plan({'method':'Keziou_full','seed':0},[0.,27.],[4.,9.,18.])
    def test_no_fixed_for_other_mixes(self):
        from endpoint_plan import endpoint_plan
        out=endpoint_plan({'method':'Keziou_full','seed':1},[0.,27.],[4.,9.,18.])
        self.assertNotIn('fixed',[r['endpoint'] for r in out])
    def test_dv800_and_final_classical(self):
        from endpoint_plan import endpoint_plan
        out=endpoint_plan({'method':'DV_calibration','seed':0},list(range(801)),[4.,9.,18.])
        self.assertEqual(next(r['index'] for r in out if r['endpoint']=='fixed'),800)
        out=endpoint_plan({'method':'SOBI','seed':0},[],[4.,9.,18.],False,25.)
        self.assertIsNone(out[2]['index'])
        self.assertEqual(out[-1]['index'],0)
    def test_distinct_sampling_units(self):
        from endpoint_plan import required_mix_count
        self.assertEqual(required_mix_count('fixed'),1)
        self.assertEqual(required_mix_count('primary'),5)
        self.assertEqual(required_mix_count('update_5','Keziou_full'),1)
        self.assertEqual(required_mix_count('update_800','DV_calibration'),5)
        self.assertEqual(2*9*2,36)

if __name__=='__main__': unittest.main()

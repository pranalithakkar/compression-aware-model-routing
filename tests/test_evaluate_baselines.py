import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.evaluate_baselines import outcomes, summarize, select_ids, paired_ci, pareto, VARIANTS, METRICS

class TestBaselines(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({'dataset':['gsm8k','mmlu','nq'], 'subject':[None,'math',None]}, index=['a','b','c'])
        for v, correct, energy in zip(VARIANTS, [[True,False,False],[True,True,False],[False,True,False]], [[8,9,10],[3,5,4],[1,2,1]]):
            self.data['correct_'+v] = correct
            for m in METRICS:
                self.data[m+'_'+v] = energy
    def test_policies(self):
        p = outcomes(self.data)
        np.testing.assert_allclose(p['oracle_min_prompt_energy'].energy_est_j,[3,2,1])
        np.testing.assert_allclose(p['oracle_min_prompt_energy'].accuracy,[1,1,0])
        np.testing.assert_allclose(p['uniform_random_expected'].accuracy,[2/3,2/3,0])
        np.testing.assert_allclose(p['always_fp16'].accuracy,[1,0,0])
    def test_groups(self):
        t = summarize(self.data,outcomes(self.data))
        self.assertEqual(len(t),25)
        self.assertTrue((t.loc[t.group=='mmlu/math','n']==1).all())
    def test_ids(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pred.csv'
            pd.DataFrame({'id':['c','a']}).to_csv(p,index=False)
            self.assertEqual(list(select_ids(self.data,p).index),['c','a'])
            pd.DataFrame({'id':['a','a']}).to_csv(p,index=False)
            with self.assertRaises(ValueError): select_ids(self.data,p)
    def test_ci(self):
        a=pd.Series([2.,3.,4.]); b=a-1
        self.assertEqual(paired_ci(a,b,n_boot=30),(1.,1.,1.))
    def test_pareto(self):
        p=pd.DataFrame({'energy_est_j':[1,2,2,3,4],'accuracy':[.5,.7,.6,.7,.8]})
        self.assertEqual(list(pareto(p).index),[0,1,4])

if __name__=='__main__': unittest.main()

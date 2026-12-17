import unittest
import numpy as np
from sklearn.metrics import roc_auc_score

class MetricInvariantTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import sys
        root=Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(root))
        from analysis.metrics.cluster import cluster
        self.cluster=cluster
    def calc(self,y,s,tasks):
        _,pid=np.unique(np.asarray(tasks),return_inverse=True)
        return self.cluster(np.asarray(y,float),np.asarray(s,float),pid.astype(np.int32),np.ones((1,len(np.unique(pid))),np.int32))[0][0]
    def test_expected_generator_ranking(self):
        self.assertTrue(np.allclose(self.calc([1,0,0],[.75,.60,.40],['t']*3),[1,1,1]))
    def test_reversed_ranking(self):
        self.assertTrue(np.allclose(self.calc([1,0,0],[.4,.6,.75],['t']*3),[0,0,0]))
    def test_ties(self):
        self.assertTrue(np.allclose(self.calc([1,0,0],[.5,.5,.5],['t']*3),[.5,.5,1/3]))
    def test_homogeneous_tasks_and_singletons(self):
        z=self.calc([1,1,0,0],[.2,.8,.2,.8],['a','a','b','b'])
        self.assertTrue(np.isnan(z[1]));self.assertAlmostEqual(z[2],.5)
        one=self.calc([1],[.2],['single']);self.assertTrue(np.isnan(one[1]));self.assertEqual(one[2],1)
    def test_constant_auc(self):
        self.assertEqual(roc_auc_score([1,0,1,0],[.4]*4),.5)
    def test_missing_candidate_is_not_imputed(self):
        self.assertTrue(np.allclose(self.calc([1,0],[.8,.2],['t','t']),[1,1,1]))

if __name__=='__main__':unittest.main()

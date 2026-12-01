import unittest

import numpy as np

from uplift import COST, FRACTION, TEST, TRAIN, VALIDATION, aipw_prevented, experiment, select, simulate

class UpliftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = experiment()

    def test_temporal_gap_and_arm_overlap(self):
        self.assertLess(max(TRAIN)+1, min(VALIDATION))
        self.assertLess(max(VALIDATION)+1, min(TEST))
        x,t,y,p0,p1 = simulate(TEST,42)
        self.assertEqual(x.shape,(24000,5))
        self.assertTrue(.47 < t.mean() < .53)
        self.assertTrue(np.isin(y,[0,1]).all())
        self.assertTrue(((p0>=0)&(p0<=1)&(p1>=0)&(p1<=1)).all())
        self.assertTrue((p1>p0).any())
        self.assertTrue((p0>p1).any())

    def test_quota_and_tie_break(self):
        np.testing.assert_array_equal(select(np.array([.7,.9,.7,.6]),2),[True,True,False,False])
        with self.assertRaises(ValueError):
            select(np.ones(4),5)

    def test_aipw_sign_hand_example(self):
        y = np.array([1,0])
        t = np.array([0,1])
        mu0 = np.array([.4,.4])
        mu1 = np.array([.2,.2])
        np.testing.assert_allclose(aipw_prevented(y,t,mu0,mu1),[1.4,.6])

    def test_known_propensity_unbiased_even_with_bad_nuisances(self):
        p0,p1,mu0,mu1,e = .35,.22,.8,.1,.4
        phi = lambda y,t: float(aipw_prevented(y,t,mu0,mu1,e))
        avg = (1-e)*(p0*phi(1,0)+(1-p0)*phi(0,0))+e*(p1*phi(1,1)+(1-p1)*phi(0,1))
        self.assertAlmostEqual(avg,p0-p1)
        with self.assertRaises(ValueError):
            aipw_prevented(0,1,mu0,mu1,1.)

    def test_same_budget_and_zero_baseline(self):
        p = self.result["policies"]
        k = round(self.result["cohort_sizes"]["test"]*FRACTION)
        self.assertEqual(p["none"]["net_value_aipw"],0)
        for strategy in ("risk","uplift"):
            self.assertEqual(p[strategy]["n_offers"],k)
            self.assertEqual(p[strategy]["cost_total"],k*COST)
            self.assertTrue(0 < p[strategy]["n_in_trial_treatment"] < k)
            self.assertAlmostEqual(p[strategy]["net_value_aipw"],
                p[strategy]["estimated_saved_aipw"]*180-k*COST)

    def test_paired_contrast_and_overlap(self):
        p = self.result["policies"]
        v = self.result["uplift_minus_risk"]
        self.assertAlmostEqual(v["net_value_aipw"],p["uplift"]["net_value_aipw"]-p["risk"]["net_value_aipw"])
        self.assertLess(v["ci95"][0],v["net_value_aipw"])
        self.assertLess(v["net_value_aipw"],v["ci95"][1])
        o = self.result["selection_overlap"]
        self.assertEqual(o["both"]+o["union"],2*p["risk"]["n_offers"])
        self.assertAlmostEqual(o["both"]/o["union"],o["jaccard"])

if __name__=="__main__":
    unittest.main()

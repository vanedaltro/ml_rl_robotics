import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn import (COST, FEATURES, TEST, TRAIN, VALIDATION, assemble, cohort,
                   expected_value, experiment, randomized_net, sigmoid)

class RetentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = experiment()
        cls.policy = cls.results["politicas_teste"]

    def test_temporal_split_has_label_maturation_gaps(self):
        self.assertLess(max(TRAIN)+1, min(VALIDATION))
        self.assertLess(max(VALIDATION)+1, min(TEST))

    def test_data_and_random_assignment(self):
        x, y, treatment, p0, p1 = cohort(10)
        self.assertEqual(x.shape, (6000, len(FEATURES)))
        self.assertTrue(0.47 < treatment.mean() < 0.53)
        self.assertTrue(((p1 >= 0) & (p0 >= p1) & (p0 <= 1)).all())
        self.assertTrue(np.isin(y,[0,1]).all())
        self.assertFalse(cohort(1)[2].any())

    def test_itt_sign_and_cost(self):
        mask = np.array([True, True, False])
        # For two targeted people, one treated stays and one control cancels.
        self.assertEqual(randomized_net(np.array([0,1,1]), np.array([1,0,0]), mask), 360-2*COST)

    def test_equal_budget_and_net_accounting(self):
        a, b = self.policy["segmentada"], self.policy["aleatoria_mesma_verba"]
        self.assertEqual(a["ofertas"], b["ofertas"])
        self.assertEqual(a["custo_total"], b["custo_total"])
        self.assertAlmostEqual(a["economia_liquida"], a["margem_preservada"]-a["custo_total"])
        self.assertEqual(self.policy["nenhuma"]["economia_liquida"],0)
        self.assertGreater(a["economia_liquida"], b["economia_liquida"])

    def test_break_even_and_zero_effect(self):
        d, mask = np.array([.1,.3]), np.array([True, True])
        break_even = expected_value(d,mask,margin=100)["custo_equilibrio_por_oferta"]
        self.assertAlmostEqual(expected_value(d,mask,margin=100,cost=break_even)["economia_liquida"],0)
        self.assertEqual(self.results["sensibilidade_segmentada"][-1]["economia_liquida"],
                         -self.policy["segmentada"]["custo_total"])

    def test_threshold_chosen_on_validated_policies_only(self):
        best = max(self.results["validacao_aleatorizada"], key=lambda p:p["economia_itt_estimada"])
        self.assertEqual(self.results["escolha"],best)
        self.assertEqual(self.results["artefato_logistico"]["campaign_threshold"],best["limiar"])

    def test_portable_logistic_artifact_matches_sklearn(self):
        x,y,*_ = assemble(TRAIN,42)
        probe = cohort(12)[0][:25]
        model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(x,y)
        a = self.results["artefato_logistico"]
        direct = sigmoid(((probe-a["mean"])/a["scale"]) @ a["weights"] + a["intercept"])
        np.testing.assert_allclose(direct, model.predict_proba(probe)[:,1], rtol=0,atol=1e-12)

if __name__ == "__main__":
    unittest.main()

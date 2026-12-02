import unittest
from unittest.mock import patch
import numpy as np

import laboratorio as l


class LabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.days, cls.load = l.read_snapshot(l.HERE / "dados")
        cls.d, cls.x, cls.y, cls.base = l.dataset(cls.days, cls.load)

    def test_referencia(self):
        self.assertEqual(len(self.days), 1065)
        self.assertEqual(len(l.POOL), 144)
        self.assertEqual(len(set(map(str,l.POOL))), 144)
        self.assertTrue(np.all((l.COORD>=0) & (l.COORD<=1)))

    def test_defasagens(self):
        idx = 66
        j = idx + 29
        np.testing.assert_array_equal(self.x[idx,:28], self.load[j-28:j])
        self.assertEqual(self.base[idx], self.load[j-7])
        self.assertEqual(self.y[idx], self.load[j])

    def test_perturbar_futuro(self):
        j = 77
        changed = self.load.copy()
        changed[j:] += 200_000
        _, x2, y2, base2 = l.dataset(self.days, changed)
        np.testing.assert_array_equal(x2[:j-28], self.x[:j-28])
        self.assertEqual(base2[j-29], self.base[j-29])
        self.assertNotEqual(y2[j-29], self.y[j-29])

    def test_cortes(self):
        d = self.d[self.d < l.DATES[3]]
        for t,v in l.folds(d):
            self.assertLess(d[t].max(),d[v].min())
            self.assertLess(d[v].max(),l.DATES[3])
        self.assertEqual(int((self.d>=l.DATES[3]).sum()),304)

    def test_ei(self):
        np.testing.assert_allclose(l.ei([1,2,3],[0,0,0],2), [1,0,0])
        self.assertAlmostEqual(l.ei([3],[1],3)[0], 1/np.sqrt(2*np.pi))
        self.assertGreater(l.ei([2],[2],1)[0],l.ei([2],[1],1)[0])

    def test_comparacao_com_mesmo_orcamento(self):
        order=np.random.default_rng(42).permutation(len(l.POOL))
        f=lambda i: float(np.sum((l.COORD[i]-.25)**2))
        _, a = l.select("aleatoria",order,f)
        _, b = l.select("bayesiana",order,f)
        self.assertEqual(a[:l.WARM],b[:l.WARM])
        for trace in (a,b):
            self.assertEqual(len({r["candidato"] for r in trace}),l.BUDGET)
            np.testing.assert_array_equal(np.minimum.accumulate([r["mae_validacao"] for r in trace]),
                                          [r["melhor_ate_agora"] for r in trace])
        self.assertTrue(all(r["ei"] is not None for r in b[l.WARM:]))

    def test_busca_nao_recebe_teste_e_refits_vem_depois(self):
        original_objective = l.objective
        observed = []
        n_pre = int((self.d<l.DATES[3]).sum())
        def guarded_objective(i,x,r,cv):
            self.assertEqual(len(r),n_pre)
            self.assertFalse("refit" in observed)
            observed.append("busca")
            return original_objective(i,x,r,cv)
        def stub_predict(i,x,r,z):
            if len(z)==304:
                self.assertEqual(len(x),n_pre)
                observed.append("refit")
            return np.zeros(len(z))
        with patch.object(l,"fit_predict",stub_predict), patch.object(l,"objective",guarded_objective):
            report,_,_ = l.run(l.HERE/"dados")
        self.assertEqual(observed,["busca"]*(2*len(l.SEEDS)*l.BUDGET)+["refit"]*(2*len(l.SEEDS)))
        self.assertAlmostEqual(report["mae_semanal_teste"],2228.4766924342216,places=5)


if __name__=="__main__":
    unittest.main()

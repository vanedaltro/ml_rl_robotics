import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from laboratorio import (
    COLUNAS, escolher_limiar, gerar_dados, metricas, particoes,
)


class LaboratorioTests(unittest.TestCase):
    def test_sintese_reproduzivel(self):
        x, y = gerar_dados(2500, 81)
        x2, y2 = gerar_dados(2500, 81)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2)
        self.assertEqual(x.shape, (2500, len(COLUNAS)))
        self.assertGreater(y.sum(), 0)
        self.assertLess(y.mean(), .1)

    def test_particoes_disjuntas_estratificadas(self):
        _, y = gerar_dados(4000, 22)
        a, b, c = particoes(y, 22)
        self.assertEqual([len(a), len(b), len(c)], [2400, 800, 800])
        np.testing.assert_array_equal(np.sort(np.r_[a, b, c]), np.arange(y.size))
        for p in (a, b, c):
            self.assertLess(abs(y[p].mean() - y.mean()), .002)

    def test_limiar_minimo_verificado_por_busca_bruta(self):
        rng = np.random.default_rng(8)
        y = rng.binomial(1, .12, 90)
        scores = rng.integers(1, 10, 90) * .1
        for fp, fn in [(15., 250.), (70., 80.), (10., 1.)]:
            limiar = escolher_limiar(y, scores, fp, fn)
            m = metricas(y, scores, limiar, fp, fn)
            outros = [metricas(y, scores, l, fp, fn) for l in [2., *np.unique(scores)]]
            melhor = min((z["custo_total"], z["alertas"]) for z in outros)
            self.assertEqual((m["custo_total"], m["alertas"]), melhor)

    def test_empate_inclui_grupo_completo(self):
        y = np.array([1, 0, 0, 1])
        scores = np.array([.5, .5, .1, .4])
        limiar = escolher_limiar(y, scores, 10., 100.)
        self.assertEqual(limiar, .4)
        self.assertEqual(metricas(y, scores, limiar, 10., 100.)["fp"], 1)

    def test_nenhum_alerta_mesmo_com_score_igual_a_um(self):
        y = np.array([0, 1])
        scores = np.array([1., .9], dtype=np.float32)
        limiar = escolher_limiar(y, scores, 100., 1.)
        m = metricas(y, scores, limiar, 100., 1.)
        self.assertEqual(m["alertas"], 0)
        self.assertIsNone(m["precisao"])
        self.assertEqual(m["recall"], 0.)
        self.assertEqual(m["custo_total"], 1.)

    def test_metricas_de_confusao_e_custo(self):
        y = np.array([1, 1, 0, 0])
        scores = np.array([.9, .1, .8, .2])
        m = metricas(y, scores, .5, 15., 250.)
        self.assertEqual([m["vp"], m["fp"], m["fn"], m["vn"]], [1, 1, 1, 1])
        self.assertEqual([m["precisao"], m["recall"], m["acuracia"]], [.5, .5, .5])
        self.assertEqual([m["custo_fp"], m["custo_fn"], m["custo_total"]], [15., 250., 265.])

    def test_cli_produz_relatorio_completo(self):
        script = Path(__file__).with_name("laboratorio.py")
        with tempfile.TemporaryDirectory() as pasta:
            saida = Path(pasta) / "dados.json"
            subprocess.run(
                [sys.executable, str(script), "--n", "2500", "--semente", "13",
                 "--custo-fp", "12", "--custo-fn", "240", "--saida", str(saida)],
                check=True, timeout=45, env={**os.environ, "LOKY_MAX_CPU_COUNT": "1"},
            )
            r = json.loads(saida.read_text(encoding="utf-8"))
        self.assertEqual(r["semente"], 13)
        self.assertEqual(r["pesos_exemplo"]["fp"], 12)
        self.assertEqual(len(r["modelos"]), 3)
        for item in r["modelos"].values():
            self.assertEqual(item["teste_limiar_05"]["limiar"], .5)
            m = item["teste_escolhido"]
            self.assertEqual(m["limiar"], item["validacao_escolhido"]["limiar"])
            self.assertEqual(sum(m[k] for k in ("vp", "fp", "fn", "vn")), 500)
            self.assertEqual(m["fp"] * 12 + m["fn"] * 240, m["custo_total"])


if __name__ == "__main__":
    unittest.main()

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from laboratorio import Evento, erro_contrato, experimento, histograma, distancia_tv


def coortes(dia):
    return {c["cenario"]: c for c in experimento(dia)["coortes"]}


class MonitoramentoTests(unittest.TestCase):
    def test_contrato(self):
        self.assertEqual(erro_contrato(Evento(0, 30., None, False, 3, "v1")), "risco_ausente")
        self.assertEqual(erro_contrato(Evento(0, 30., 1.1, False, 3, "v1")), "risco_invalido")
        self.assertEqual(erro_contrato(Evento(0, float("nan"), .4, False, 3, "v1")), "valor_invalido")
        self.assertEqual(erro_contrato(Evento(0, 30., .4, False, 3, "falso")), "release_desconhecido")
        self.assertIsNone(erro_contrato(Evento(0, 30., 1., True, 14, "v1")))

    def test_bins_fixos_e_variacao_total(self):
        self.assertEqual(histograma([49., 50., 100., 200.]), [.25] * 4)
        self.assertEqual(distancia_tv(histograma([30.]), histograma([300.])), 1.)
        self.assertIsNone(distancia_tv(None, [0., 1.]))

    def test_as_of_sem_eventos_futuros_ou_rotulos_imaturos(self):
        c = coortes(24)
        self.assertNotIn("mudanca_1", c)
        r = c["regressao_release"]
        self.assertGreater(r["rotulos_cobertura"], .9)
        self.assertLess(r["rotulos_cobertura"], 1.)
        self.assertEqual(r["estado_rotulos"], "pendente")
        self.assertIsNone(r["desempenho"])
        self.assertIsNone(r["fallback_v1_mesmas_linhas"])
        self.assertEqual(r["taxa_alerta"], 0.)
        self.assertGreater(r["taxa_alerta_sombra_v1"], .3)

    def test_deriva_nao_implica_piora(self):
        c = coortes(49)
        self.assertGreater(c["deriva_sem_regressao"]["tv_valor"], .5)
        self.assertEqual(c["referencia"]["desempenho"], c["deriva_sem_regressao"]["desempenho"])
        self.assertEqual(c["deriva_sem_regressao"]["acao_sugerida"],
                         "investigar_deriva_sem_evidencia_de_piora")

    def test_invalidos_nao_entram_nas_metricas(self):
        r = coortes(49)["quebra_contrato"]
        self.assertEqual(r["eventos"], 1500)
        self.assertEqual(r["roteadas_revisao"], 30)
        self.assertEqual(sum(r["falhas_contrato"].values()), 30)
        self.assertEqual(sum(r["desempenho"][k] for k in ("vp", "fp", "fn", "vn")), 1470)
        self.assertEqual(r["acao_sugerida"], "corrigir_pipeline_e_revisar_linhas_rejeitadas")

    def test_rollback_com_para_par_e_mudanca_persistente(self):
        c = coortes(49)
        r = c["regressao_release"]
        self.assertEqual(r["desempenho"]["vp"], 0)
        self.assertEqual(r["fallback_v1_mesmas_linhas"], c["referencia"]["desempenho"])
        self.assertEqual(r["acao_sugerida"], "candidato_a_rollback_validar_fallback")
        self.assertEqual(c["mudanca_1"]["taxa_alerta"], c["referencia"]["taxa_alerta"])
        self.assertLess(c["mudanca_1"]["desempenho"]["recall"], .1)
        self.assertEqual(c["mudanca_1"]["acao_sugerida"], "investigar_queda")
        self.assertEqual(coortes(48)["mudanca_2"]["acao_sugerida"], "aguardar_rotulos")
        self.assertEqual(c["mudanca_2"]["acao_sugerida"], "candidato_a_retreino_com_validacao_temporal")

    def test_cli_reproduz_as_of(self):
        script = Path(__file__).with_name("laboratorio.py")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "dados.json"
            subprocess.run([sys.executable, str(script), "--as-of", "24", "--saida", str(out)],
                           check=True, timeout=10)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), experimento(24))


if __name__ == "__main__":
    unittest.main()

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import os

from ablar import ATIVIDADE_MIN, FATOR, JANELA, PISO, TAU_IN, TAU_OUT, Limiar, MODOS


class TestLimiar(unittest.TestCase):
    def test_baixa_so_na_fronteira_e_proxima_janela(self):
        x=Limiar("adaptativo")
        for i in range(1,JANELA):
            x.observar(i,0.)
            self.assertEqual(x.atual(),(TAU_IN,TAU_OUT))
        x.observar(JANELA,0.)
        self.assertEqual(x.atual(),(TAU_IN*FATOR,TAU_OUT*FATOR))
        self.assertEqual(x.log[-1]["escala_na_janela"],1.)
        self.assertEqual(x.log[-1]["escala_proximo_passo"],FATOR)

    def test_nao_baixa_quando_atividade_e_suficiente(self):
        x=Limiar("adaptativo")
        for i in range(1,3*JANELA+1):
            x.observar(i,ATIVIDADE_MIN)
        self.assertEqual(x.atual(),(TAU_IN,TAU_OUT))

    def test_piso_limita_ambos_limiares(self):
        x=Limiar("adaptativo")
        for i in range(1,10*JANELA+1):
            x.observar(i,0.)
        self.assertEqual(x.atual(),(PISO*TAU_IN,PISO*TAU_OUT))

    def test_fixo_e_fixo_baixo_nao_mudam(self):
        for modo,m in [("fixo",1.),("fixo_baixo",PISO)]:
            x=Limiar(modo)
            for i in range(1,5*JANELA+1):
                x.observar(i,0.)
            self.assertEqual(x.atual(),(m*TAU_IN,m*TAU_OUT))

    def test_nao_conta_mudanca_que_nunca_sera_aplicada(self):
        x=Limiar("adaptativo")
        for i in range(1,JANELA+1):
            x.observar(i,0.,pode_mudar=(i<JANELA))
        self.assertEqual(x.atual(),(TAU_IN,TAU_OUT))

    def test_cli_em_tres_braços_pareados(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"texto.txt"
            p.write_text("o limiar controla quando muda um trit. "*60,encoding="utf-8")
            saida=Path(tmp)/"saida.json"
            cli=[sys.executable,str(Path(__file__).with_name("ablar.py")),
                 "--dados",str(p),"--saida",str(saida),"--seeds","11","23",
                 "--passos","26","--batch","2","--contexto","8","--largura","8",
                 "--blocos","1","--janelas-eval","4","--threads","1"]
            if os.environ.get("BASE_CAP32"):
                cli.extend(["--base",os.environ["BASE_CAP32"]])
            subprocess.run(cli,check=True,capture_output=True)
            r=json.loads(saida.read_text())
            self.assertEqual(set(r["resumo"]),set(MODOS))
            self.assertEqual({x["tokens_treino"] for x in r["execucoes"]},{26*2*8})
            self.assertEqual({x["teste"]["caracteres_alvo"] for x in r["execucoes"]},{32})
            self.assertTrue(all(len(x["janelas"])==1 for x in r["execucoes"]))
            self.assertEqual({(x["seed"],x["modo"]) for x in r["execucoes"]},
                             {(seed,modo) for seed in (11,23) for modo in MODOS})


if __name__=="__main__":
    unittest.main()

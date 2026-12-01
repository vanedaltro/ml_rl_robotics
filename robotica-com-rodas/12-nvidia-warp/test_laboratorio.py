import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import warp as wp

from laboratorio import analitica, erro, inicializar, numpy_discreto, parametros, simular, vetores


class TestWarp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inicializar()

    def test_exemplo_vetorial(self):
        np.testing.assert_array_equal(vetores("cpu"), [12,24,36,48])

    def test_um_passo_atualiza_velocidade_antes_da_posicao(self):
        estado=tuple(np.array([a],dtype=np.float32) for a in (1,0,2,4,.2))
        x,v,_=simular(estado,1,.1)
        np.testing.assert_allclose(x,[.98],atol=1e-7)
        np.testing.assert_allclose(v,[-.2],atol=1e-7)

    def test_mundos_independentes(self):
        e=parametros(12)
        d=tuple(arr.copy() for arr in e)
        d[0][0]+=.37
        x,v,_=simular(e,60,.005)
        x2,v2,_=simular(d,60,.005)
        self.assertNotEqual(x[0],x2[0])
        np.testing.assert_array_equal(x[1:],x2[1:])
        np.testing.assert_array_equal(v[1:],v2[1:])

    def test_numpy_discreto_e_analitico(self):
        e=parametros(128)
        x,v,_=simular(e,400,.005)
        d=numpy_discreto(e,400,.005)
        a=analitica(e,2)
        xf,vf,_=simular(e,800,.0025)
        self.assertLess(erro((x,v),d)["posicao_max_m"],2e-6)
        self.assertLess(erro((x,v),d)["velocidade_max_m_s"],3e-6)
        for k,coarse in erro((x,v),a).items():
            fine=erro((xf,vf),a)[k]
            self.assertLess(fine,.6*coarse)
            self.assertGreater(fine,.4*coarse)

    def test_cli_saida_json_e_benchmark(self):
        p=Path(__file__).with_name("laboratorio.py")
        exe=[sys.executable,str(p),"--mundos","16","--passos","17","--benchmark","2"]
        proc=subprocess.run(exe,check=True,text=True,capture_output=True)
        r=json.loads(proc.stdout)
        self.assertEqual(r["axpy"],[12,24,36,48])
        self.assertEqual(r["trajetoria_mundo_0"][-1]["passo"],17)
        self.assertGreater(r["benchmark"]["passos_de_mundo_por_segundo"],0)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/"r.json"
            subprocess.run(exe+["--saida",str(out)],check=True,text=True,capture_output=True)
            self.assertEqual(json.loads(out.read_text())["mundos"],16)

    def test_opcional_cuda(self):
        if not wp.is_cuda_available():
            self.skipTest("CUDA indisponível: rode com driver NVIDIA e dispositivo compatível.")
        p=Path(__file__).with_name("laboratorio.py")
        exe=[sys.executable,str(p),"--mundos","128","--passos","100",
             "--device","cuda:0","--verificar-cuda"]
        proc=subprocess.run(exe,check=True,text=True,capture_output=True)
        r=json.loads(proc.stdout)
        self.assertLess(r["paridade_cuda"]["posicao_max_m"],4e-5)


if __name__=="__main__":
    unittest.main()

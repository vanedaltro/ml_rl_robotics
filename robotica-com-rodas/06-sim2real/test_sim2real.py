import unittest
from robustez import Mundo, amostrar, avaliar, rodar

class Transferencia(unittest.TestCase):
    def test_mesma_semente_e_faixa(self):
        w=amostrar(20,42,1)
        self.assertEqual(w,amostrar(20,42,1))
        self.assertTrue(all(.8<=m.massa<=1.2 and .5<=m.tracao<=1 for m in w))
    def test_estavel_sem_disturbio(self):
        falha,rms,_=rodar((16,4),Mundo(1,1,0,0,0,0,0.05),1)
        self.assertFalse(falha)
        self.assertLess(rms,.05)
    def test_sem_controlador_cai(self):
        caiu,*_=rodar((0,0),Mundo(1,1,0,0,0,0,.1),1)
        self.assertTrue(caiu)
    def test_comparacao_reprodutivel(self):
        w=amostrar(8,42,1)
        self.assertEqual(avaliar((16,4),w,9),avaliar((16,4),w,9))

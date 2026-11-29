import unittest
from replay import Supervisor, observacao, ator_de_teste, replay, NEUTRO

def horizontal():
    return observacao((0,0,-1),(0,0,0),(0,)*4,(0,)*6,(0,0),NEUTRO)

class Contrato(unittest.TestCase):
    def test_estrutura_e_escala(self):
        obs=observacao((0,0,-1),(1,2,3),(4,)*4,(10,)*6,(7,8),(9,)*6)
        self.assertEqual(obs[10:16],(1,)*6)
        self.assertEqual(obs[16:],(7,8)+(9,)*6)
    def test_rampa_pernas_e_limite_incremental(self):
        s=Supervisor()
        a=s.passo(horizontal(),lambda _: (5,)*6,0)
        self.assertEqual(a,(0,0,0,0,.5,.5))
        a=s.passo(horizontal(),lambda _: (5,)*6,0)
        self.assertEqual(a,(.01,)*4+(1,1))
    def test_latencia_tres_consecutivas(self):
        s=Supervisor()
        for t in (.03,.03,.01,.03,.03):
            s.passo(horizontal(),ator_de_teste,t)
            self.assertIsNone(s.falha)
        s.passo(horizontal(),ator_de_teste,.03)
        self.assertIn("atrasos",s.falha)
    def test_nao_finito(self):
        s=Supervisor()
        obs=list(horizontal());obs[9]=float("nan")
        self.assertEqual(s.passo(obs,ator_de_teste,0),NEUTRO)
        self.assertIn("observação",s.falha)
    def test_ator_invalido(self):
        s=Supervisor()
        self.assertEqual(s.passo(horizontal(),lambda _: (1,),0),NEUTRO)
        self.assertIn("ator",s.falha)
    def test_replay_trava(self):
        log=replay()
        self.assertEqual(log[11]["falha"],None)
        self.assertEqual(log[12]["falha"],"inclinação excessiva")
        self.assertTrue(all(row["acao"]==NEUTRO for row in log[12:]))

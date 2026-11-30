import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
import json

import torch

from laboratorio import (Decoder, Projecao, ativacao8, batch, dados,
                         desempacotar, empacotar, ste)


class LaboratorioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_storage_packed_com_padding(self):
        q=torch.tensor([-1,0,1,0,-1,1,1])
        p=empacotar(q)
        self.assertEqual(p.numel(),2)
        self.assertEqual(p.dtype,torch.uint8)
        torch.testing.assert_close(desempacotar(p,q.shape),q.to(torch.int8))

    def test_ste_forward_discreto_e_backward_identidade(self):
        x=torch.tensor([.643,-.288],requires_grad=True)
        exato=torch.tensor([.5,0.])
        y=ste(x,exato)
        self.assertTrue(torch.equal(y,exato))
        y.sum().backward()
        torch.testing.assert_close(x.grad,torch.ones_like(x))
        z=ativacao8(x)
        self.assertLessEqual(float((z-x).detach().abs().max()),.643/127/2 + 1e-6)

    def test_inicializacao_ternaria_equivalente(self):
        x=torch.tensor([[1,2,3,4]])
        torch.manual_seed(19)
        a=Decoder(12,8,16,2,2,"ste")
        torch.manual_seed(19)
        b=Decoder(12,8,16,2,2,"direto")
        with torch.no_grad():
            torch.testing.assert_close(a(x),b(x),atol=1e-5,rtol=1e-5)
        for p,q in zip(a.projecoes,b.projecoes):
            torch.testing.assert_close(p.trits().to(torch.int8),q.trits())
            self.assertFalse(any(w.ndim==2 for w in q.parameters()))

    def test_flip_discreto_real_e_sem_copia_float_persistente(self):
        p=Projecao(16,1,"direto")
        p.packed.copy_(empacotar(torch.zeros(1,16)))
        x=torch.zeros(1,16)
        x[0,3]=100
        p(x).sum().backward()
        self.assertEqual(p.trocar(.9,2,2.75),1)
        self.assertEqual(int(p.trits()[0,3]),-1)
        self.assertEqual(float(p.momento_bf16[0,3]),0)
        self.assertIsNone(p.trit_temporario)
        self.assertEqual(set(p.state_dict()),{"packed","log_escala"})

    def test_mascara_nao_vaza_sufixo_e_posicao_variavel(self):
        x=torch.tensor([[1,2,3,4,5,6]])
        y=torch.tensor([[1,2,3,10,9,8]])
        for variante in ("float","ste","direto"):
            m=Decoder(12,8,16,2,1,variante)
            with torch.no_grad():
                torch.testing.assert_close(m(x)[:,:3],m(y)[:,:3])
            self.assertFalse(torch.equal(m.pos.weight[0],m.pos.weight[1]))

    def test_particoes_e_alvo_deslocado(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"texto.txt"
            p.write_text("ab"*40+"Cde"*6+"fg","utf-8")
            partes,n,_=dados(p)
            self.assertEqual(n,3)
            self.assertTrue(torch.equal(partes[1],torch.full((10,),2)))
            X,Y=batch(partes[0],torch.tensor([0,2]),4)
            torch.testing.assert_close(X[:,1:],Y[:,:-1])

    def test_cli_tres_variantes_e_mesmo_orcamento(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"texto.txt"
            p.write_text("a memoria muda sua observacao. "*30,"utf-8")
            s=Path(tmp)/"saida.json"
            subprocess.run([sys.executable,str(Path(__file__).with_name("laboratorio.py")),
                            "--dados",str(p),"--saida",str(s),"--passos","2",
                            "--batch","2","--contexto","8","--largura","8",
                            "--blocos","1","--seeds","11","--janelas-eval","4",
                            "--threads","1"],check=True,capture_output=True)
            r=json.loads(s.read_text())
            self.assertEqual(set(r["resumo"]),{"float","ste","direto"})
            self.assertEqual({v["tokens_treino"] for v in r["execucoes"]},{32})
            self.assertEqual({v["teste"]["caracteres_alvo"] for v in r["execucoes"]},{32})


if __name__ == "__main__":
    unittest.main()

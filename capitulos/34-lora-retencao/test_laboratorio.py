import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from laboratorio import Decoder, LoRA, adaptar, divisao, exemplo, hash_base, iguais


class LaboratorioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_split_disjunto_e_vocabulario_compartilhado(self):
        a,b,c=divisao()
        self.assertEqual((len(a),len(b),len(c)),(8000,1000,1000))
        self.assertEqual(len(set(map(tuple,torch.cat((a,b,c)).tolist()))),10000)
        xa,ya=exemplo(a,0)
        xb,yb=exemplo(b,1)
        self.assertEqual(set(xa.flatten().tolist()),set(xb.flatten().tolist()))
        self.assertTrue(torch.equal(ya,a[:,0]))
        self.assertTrue(torch.equal(yb,b[:,3]))

    def test_zero_e_switch_off(self):
        d=Decoder()
        a=adaptar(d,4,8)
        x,_=exemplo(divisao()[-1][:8],1)
        with torch.no_grad():
            self.assertTrue(torch.equal(d(x),a(x)))
            a.adaptadores()[0].B.normal_()
            self.assertFalse(torch.equal(d(x),a(x)))
            a.ativar(False)
            self.assertTrue(torch.equal(d(x),a(x)))
        self.assertTrue(iguais(d,a))
        self.assertEqual(hash_base(d),hash_base(a))

    def test_so_fatores_treinaveis(self):
        m=adaptar(Decoder(),4,8)
        nomes={n for n,p in m.named_parameters() if p.requires_grad}
        self.assertEqual(len(nomes),8)
        self.assertTrue(all(x.endswith((".A",".B")) for x in nomes))
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),1024)

    def test_formula_e_formas(self):
        torch.manual_seed(8)
        l=LoRA(torch.nn.Linear(5,3,bias=False),2,6)
        x=torch.randn(4,5)
        with torch.no_grad():
            l.B.normal_()
            combinado=l.base.weight+l.escala*(l.B @ l.A)
            torch.testing.assert_close(l(x),x@combinado.T)
        self.assertEqual(tuple(l.A.shape),(2,5))
        self.assertEqual(tuple(l.B.shape),(3,2))

    def test_causalidade(self):
        m=Decoder()
        a=torch.tensor([[0,5,2,1,7,10]])
        b=torch.tensor([[0,5,2,8,3,10]])
        with torch.no_grad():
            torch.testing.assert_close(m(a)[:,:3],m(b)[:,:3])

    def test_cli_contagem_e_auditoria(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"r.json"
            subprocess.run([sys.executable,str(Path(__file__).with_name("laboratorio.py")),
                            "--saida",str(dest),"--seeds","11","--base-passos","2",
                            "--ft-passos","2","--batch","4","--replay-batch","1",
                            "--threads","1","--smoke"],check=True,capture_output=True)
            r=json.loads(dest.read_text())
            self.assertEqual(len(r["execucoes"]),6)
            x={z["modo"]:z for z in r["execucoes"]}
            self.assertEqual({x[m]["exemplos_novos"] for m in ("full","lora","lora_replay")},{8})
            self.assertEqual(x["lora_replay"]["exemplos_antigos"],2)
            self.assertTrue(x["lora_off"]["logits_off_iguais_bit_a_bit"])
            self.assertTrue(x["lora_replay_off"]["logits_off_iguais_bit_a_bit"])
            self.assertFalse(x["full"]["pesos_base_iguais"])


if __name__ == "__main__":
    unittest.main()

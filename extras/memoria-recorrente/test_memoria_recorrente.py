import unittest

import torch
from memoria_recorrente import Model, MODES, Rotary, batch, controlled, delta_step, parity, train

torch.set_num_threads(1)


class LabTest(unittest.TestCase):
    def step(self, s, key, value, decay=1., write=1.):
        k = torch.tensor(key, dtype=torch.float64).view(1, 1, 2)
        v = torch.tensor(value, dtype=torch.float64).view(1, 1, 2)
        return delta_step(s, k, k, v, torch.full((1,1,1),decay),
                          torch.full((1,1,1),write))

    def test_orthogonal_and_rewrite(self):
        s = torch.zeros(1, 1, 2, 2, dtype=torch.float64)
        s, _ = self.step(s, [1,0], [1,0])
        s, _ = self.step(s, [0,1], [0,1])
        torch.testing.assert_close(s.squeeze(), torch.eye(2, dtype=s.dtype))
        s, _ = self.step(s, [1,0], [0,1])
        torch.testing.assert_close(s.squeeze(), torch.tensor([[0.,0.],[1.,1.]],dtype=s.dtype))

    def test_interference(self):
        s = torch.zeros(1, 1, 2, 2, dtype=torch.float64)
        s, _ = self.step(s, [1,0], [1,0])
        s, b = self.step(s, [.8,.6], [0,1])
        torch.testing.assert_close(s[0,0,:,0], torch.tensor([.36,.8],dtype=s.dtype))
        torch.testing.assert_close(b.flatten(), torch.tensor([0.,1.],dtype=s.dtype))

    def test_decay_and_protected_write(self):
        s = torch.ones(1,1,2,2,dtype=torch.float64)
        out, _ = self.step(s, [1,0], [9,9], decay=.5, write=0.)
        torch.testing.assert_close(out, .5*s)

    def test_controlled_target_and_diversity(self):
        for d in (2,8,24):
            x,v,y = controlled(torch.Generator().manual_seed(10),12,128,96,d)
            for k,val,label in zip(x,v,y):
                self.assertEqual(int(k[31]), int(k[-1]))
                self.assertEqual(int((k==k[-1]).sum()), 2)
                self.assertEqual(len(set(k.tolist()))-1,d)
                self.assertEqual(int(val[31]), int(label))
            if d==2:
                reference = v.clone(), y.clone()
            else:
                self.assertTrue(torch.equal(v,reference[0]) and torch.equal(y,reference[1]))

    @torch.inference_mode()
    def test_cache_payload(self):
        for n in (4,32,128):
            x,v,_ = batch(torch.Generator().manual_seed(7),1,n)
            for mode, expected in {"mha":4*256*n,"delta":4*1024,"hybrid":3*1024+256*n}.items():
                _, s = Model(mode).eval()(x,v,return_memory=True)
                self.assertEqual(s.payload_bytes,expected)

    def test_prefix_vs_stream(self):
        for mode in MODES:
            self.assertLess(parity(Model(mode).eval()), 3e-5)

    @torch.inference_mode()
    def test_causal_prefix(self):
        x,v,_ = batch(torch.Generator().manual_seed(7),2,16)
        for mode in MODES:
            model = Model(mode).eval()
            z = model(x,v)
            x[:,10:] = (x[:,10:]+1) % 32
            torch.testing.assert_close(z[:,:10],model(x,v)[:,:10],atol=3e-6,rtol=1e-5)

    def test_config_mismatch(self):
        x,v,_=batch(torch.Generator().manual_seed(9),1,5)
        model=Model("hybrid").eval()
        with torch.inference_mode():
            _, mem=model(x,v,return_memory=True)
            with self.assertRaisesRegex(ValueError,"posicional"):
                model(x,v,Rotary("yarn",8),memory=mem)

    def test_gradients_and_train_smoke(self):
        for mode in MODES:
            model=Model(mode)
            end=train(model,2,7,4)
            self.assertTrue(torch.isfinite(torch.tensor(end[-1][-1])))
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_requires_inference_mode(self):
        x,v,_=batch(torch.Generator().manual_seed(4),1,5)
        with self.assertRaisesRegex(ValueError,"inferência|inference"):
            Model("mha")(x,v,return_memory=True)


if __name__ == "__main__":
    unittest.main()

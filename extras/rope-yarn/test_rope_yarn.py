import math
import unittest

import torch

from rope_yarn import MiniTransformer, N_VALUES, Rotary, batch, parity, rotate


class RotaryTests(unittest.TestCase):
    def test_simultaneous_position_shift_preserves_dot(self):
        rng = torch.Generator().manual_seed(52)
        q, k = torch.randn(2,1,1,8,generator=rng,dtype=torch.float64)
        q, k = q.unsqueeze(0), k.unsqueeze(0)
        def score(a,b):
            return (rotate(q,torch.tensor([a]),Rotary()) *
                    rotate(k,torch.tensor([b]),Rotary())).sum()
        torch.testing.assert_close(score(5,2),score(15,12),atol=1e-12,rtol=0)
        self.assertGreater(abs(float(score(5,2)-score(6,2))),1e-3)

    def test_rotation_preserves_norm(self):
        x = torch.randn(2,3,10,8,dtype=torch.float64)
        y = rotate(x,torch.arange(10),Rotary("yarn",4))
        torch.testing.assert_close(x.norm(dim=-1),y.norm(dim=-1))

    def test_factor_one_is_identity_of_config(self):
        x = torch.randn(1,4,5,8)
        positions = torch.arange(5)
        for mode in ("pi","yarn"):
            torch.testing.assert_close(rotate(x,positions,Rotary(mode)),
                                       rotate(x,positions,Rotary()))
            self.assertEqual(Rotary(mode).score_scale,1)

    def test_yarn_frequencies_and_softmax_scale(self):
        device = torch.device("cpu")
        plain = Rotary().frequencies(8,device,torch.float64)
        pi = Rotary("pi",4).frequencies(8,device,torch.float64)
        yarn = Rotary("yarn",4)
        adapted = yarn.frequencies(8,device,torch.float64)
        torch.testing.assert_close(pi,plain/4)
        torch.testing.assert_close(adapted[:1],plain[:1])
        torch.testing.assert_close(adapted[1:],pi[1:])
        self.assertAlmostEqual(yarn.score_scale,(1+0.1*math.log(4))**2)
        mix = Rotary("yarn",4,train_length=128).frequencies(8,device,torch.float64)
        self.assertTrue(pi[1] < mix[1] < plain[1])

    def test_odd_rotary_dimension_rejected(self):
        with self.assertRaises(ValueError):
            rotate(torch.zeros(1,1,2,3),torch.arange(2),Rotary())

    def test_dataset_has_one_matching_record_and_no_answer_in_query(self):
        n,length,d = 40,128,92
        x,v,y = batch(torch.Generator().manual_seed(7), n,length,d)
        self.assertTrue(torch.equal((x[:, :-1]==x[:, -1:]).sum(-1),torch.ones(n,dtype=torch.long)))
        self.assertTrue(torch.equal(v[:, length-1-d],y))
        self.assertTrue(torch.all(v[:, -1]==N_VALUES))
        self.assertTrue(torch.all(y<N_VALUES))

    def test_prefill_decode_chunk_parity(self):
        torch.manual_seed(45)
        m = MiniTransformer().eval()
        for c in (Rotary(),Rotary("pi",4),Rotary("yarn",4)):
            self.assertLess(parity(m,c),2e-5)

    @torch.inference_mode()
    def test_reject_mixed_rope_configuration_without_mutating_cache(self):
        m = MiniTransformer().eval()
        rng = torch.Generator().manual_seed(22)
        x,v,_ = batch(rng,2,8)
        c = m.make_cache(2,8,Rotary())
        m(x[:,:4],v[:,:4],Rotary(),c)
        with self.assertRaisesRegex(ValueError,"recrie o cache"):
            m(x[:,4:],v[:,4:],Rotary("yarn",4),c)
        self.assertEqual(c.used,4)

    @torch.inference_mode()
    def test_future_suffix_does_not_leak(self):
        m = MiniTransformer().eval()
        x,v,_ = batch(torch.Generator().manual_seed(4),2,11)
        cfg=Rotary("yarn",4)
        torch.testing.assert_close(m(x,v,cfg)[:,:5],m(x[:,:5],v[:,:5],cfg),atol=1e-6,rtol=1e-5)

    def test_forward_backward_has_finite_gradients(self):
        m = MiniTransformer()
        x,v,y = batch(torch.Generator().manual_seed(1),3,16)
        torch.nn.functional.cross_entropy(m(x,v)[:,-1],y).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

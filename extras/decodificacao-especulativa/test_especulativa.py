import unittest
from unittest.mock import patch

import torch

from especulativa import PromptLookup, TinyCausalLM, decode, residual_example


class FixedRollout:
    def __init__(self, candidate):
        self.candidate = candidate

    def __call__(self, tokens, limit):
        return self.candidate[:limit]


class TestDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        cls.model = TinyCausalLM("mha", max_length=128).eval()
        cls.prompt = [1, 2, 3, 4, 1, 2, 3, 4]
        cls.ref = decode(cls.model, cls.prompt, 16)[0]

    def fixed(self, candidate, n=16):
        with patch("especulativa.PromptLookup", return_value=FixedRollout(candidate)):
            ids, c, _ = decode(self.model, self.prompt, n, 4)
        self.assertEqual(ids, self.ref[:n])
        return c

    def test_zero_tokens(self):
        self.assertEqual(decode(self.model, self.prompt, 0, 4)[0], [])

    def test_bad_args(self):
        for prompt,n,w in (([],1,1),([1],-1,1),([1],1,-1)):
            with self.assertRaises(ValueError):
                decode(self.model,prompt,n,w)

    def test_one_token_needs_only_prefill(self):
        ids,c,_ = decode(self.model,self.prompt,1,8)
        self.assertEqual(ids,self.ref[:1])
        self.assertEqual(c.target_calls,0)

    def test_exact_parity_width_sweep(self):
        for w in (1,2,4,8):
            self.assertEqual(decode(self.model,self.prompt,16,w)[0], self.ref)

    def test_full_accept_plus_bonus(self):
        c = self.fixed(self.ref[:4],n=5)
        self.assertEqual((c.accepted,c.drafted,c.bonus,c.target_calls), (4,4,1,1))

    def test_wrong_first_rolls_back_all(self):
        c = self.fixed([(self.ref[0]+1)%32, 4, 5, 6])
        self.assertGreater(c.rejects,0)

    def test_wrong_third_preserves_only_prefix(self):
        c = self.fixed(self.ref[:2]+[(self.ref[2]+1)%32, 6])
        self.assertGreaterEqual(c.accepted,2)
        self.assertGreater(c.rejects,0)

    def test_empty_index_reverts_to_baseline(self):
        p=[2]
        x,b,_=decode(self.model,p,12)
        y,s,_=decode(self.model,p,12,8,order=2)
        self.assertEqual(x,y)
        self.assertEqual((s.drafted,s.no_match,s.target_calls), (0,11,b.target_calls))

    def test_index_only_proposes_prompt_continuations(self):
        pl=PromptLookup([1,2,3,4,1,2,3,4],width=4,order=2)
        self.assertEqual(pl([1,2],4),[3,4,1,2])
        self.assertEqual(pl([8,9],4),[])

    def test_causal_block_logits_match_solo_without_rollback(self):
        m=self.model
        with torch.inference_mode():
            p=torch.tensor([self.prompt])
            t=torch.tensor([self.ref[:4]])
            c1=m.attn.make_cache(1,20); c2=m.attn.make_cache(1,20)
            m(p,c1);m(p,c2)
            block=m(t,c1)
            step=torch.cat([m(k,c2) for k in t.split(1,dim=1)],dim=1)
        torch.testing.assert_close(block,step,rtol=1e-5,atol=1e-6)

    def test_residual_distribution_and_biased_alternative(self):
        z=residual_example(1500)
        for x,y in zip(z["exact"],z["target"]):
            self.assertAlmostEqual(x,y)
        for x,y in zip(z["naive"],(.44,.42,.14)):
            self.assertAlmostEqual(x,y)


if __name__=="__main__":
    unittest.main()

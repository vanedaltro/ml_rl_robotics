import unittest
import torch

from sparse_attention import (
    Rotary, TinyIndexer, batch, benchmark, core, finish, fit_indexer, gather,
    masked_core, prepare, quality, sparse_core, topk_indices,
)
from rope_yarn import MiniTransformer


class SparseAttentionTests(unittest.TestCase):
    def setUp(self):
        self.rng=torch.Generator().manual_seed(921)
        self.q=torch.randn(2,4,1,8,generator=self.rng,dtype=torch.float64)
        self.k=torch.randn(2,4,19,8,generator=self.rng,dtype=torch.float64)
        self.v=torch.randn(2,4,19,8,generator=self.rng,dtype=torch.float64)
        self.scale=8 ** -.5

    def test_indexer_prefers_best_scores_without_using_values(self):
        qi=torch.tensor([[1.,0.]])
        ki=torch.tensor([[[1.,99.],[8.,0.],[3.,-10.],[6.,20.]]])
        self.assertEqual(set(topk_indices(qi,ki,2)[0].tolist()),{1,3})

    def test_gather_keeps_positions_and_shared_heads(self):
        idx=torch.tensor([[6,0],[5,11]])
        got=gather(self.k,idx)
        self.assertEqual(got.shape,(2,4,2,8))
        torch.testing.assert_close(got[0,:,0],self.k[0,:,6])
        torch.testing.assert_close(got[1,:,1],self.k[1,:,11])

    def test_k_zero_and_oversize_rejected(self):
        qi,ki=torch.randn(1,4),torch.randn(1,8,4)
        for n in (0,9):
            with self.assertRaises(ValueError): topk_indices(qi,ki,n)

    def test_dense_mask_and_gather_are_same_given_identical_shortlist(self):
        idx=torch.tensor([[10,3,15],[6,18,0]])
        want=masked_core(self.q,self.k,self.v,self.scale,idx)
        got=sparse_core(self.q,self.k,self.v,self.scale,idx)
        torch.testing.assert_close(got,want,atol=1e-12,rtol=1e-12)

    def test_full_k_equals_dense_even_if_reordered(self):
        idx=torch.arange(18,-1,-1).repeat(2,1)
        torch.testing.assert_close(sparse_core(self.q,self.k,self.v,self.scale,idx),
                                  core(self.q,self.k,self.v,self.scale),atol=1e-12,rtol=1e-12)

    def test_local_excludes_old_record(self):
        q=torch.zeros(1,1,1,2)
        k=torch.zeros(1,1,6,2)
        v=torch.zeros_like(k)
        v[:,:,0]=12
        self.assertEqual(core(q,k,v,1).flatten().tolist(),[2.,2.])
        self.assertEqual(core(q,k[:,:,-2:],v[:,:,-2:],1).flatten().tolist(),[0.,0.])

    @torch.inference_mode()
    def test_full_path_matches_prior_mini_transformer(self):
        m=MiniTransformer().eval()
        for length in (32,128):
            i,v,_=batch(self.rng,4,length)
            c=Rotary("yarn",4)
            d=prepare(m,i,v,c)
            a=finish(m,d,core(d.q,d.k,d.v,d.scale))
            torch.testing.assert_close(a,m(i,v,c)[:,-1],atol=2e-6,rtol=2e-6)

    def test_selector_train_does_not_mutate_backbone(self):
        m=MiniTransformer().eval()
        frozen={k:v.clone() for k,v in m.state_dict().items()}
        index=fit_indexer(m,19,3)
        self.assertTrue(all(torch.equal(v,frozen[k]) for k,v in m.state_dict().items()))
        self.assertTrue(all(torch.isfinite(p).all() for p in index.parameters()))

    @torch.inference_mode()
    def test_quality_reports_coverage_and_dense_work_separately(self):
        x,v,y=batch(self.rng,7,32,24)
        rows,_,_=quality(MiniTransformer().eval(), TinyIndexer().eval(),{(32,24):(x,v,y)})
        by={z["method"]:z for z in rows}
        self.assertEqual(by["local"]["visible"],0)
        self.assertEqual(by["full"]["visible"],7)
        self.assertEqual(by["topk_masked"]["keys_kept"],by["topk_gather"]["keys_kept"])
        self.assertEqual(by["topk_masked"]["score_width"],32)
        self.assertEqual(by["topk_gather"]["score_width"],16)
        self.assertEqual(by["topk_masked"]["hits"],by["topk_gather"]["hits"])

    def test_benchmark_records_selector_and_attention_costs(self):
        row=benchmark(lengths=(64,),samples=3,repeats=1)["by_length"][64]
        for key in ("selector_inclusive","main_k_only","masked_total","gather_total","dense"):
            self.assertGreater(row[key]["p50_us"],0)
            self.assertGreaterEqual(row[key]["p95_us"],row[key]["p50_us"])


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()

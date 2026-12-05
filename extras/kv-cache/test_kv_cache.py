import unittest

import torch
from torch.nn import functional as F

from kv_cache import TinyCausalLM, causal_mask, chunk_logits, greedy, rope, run

MODES = ("mha", "gqa", "mqa", "mla")


class KVCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def setUp(self):
        self.ids = torch.tensor([[2, 12, 1, 6, 3, 17, 8, 9],
                                 [6, 2, 3, 15, 2, 1, 22, 7]])

    @torch.inference_mode()
    def test_token_logits(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                model = TinyCausalLM(mode).eval()
                got, _ = chunk_logits(model, self.ids, [1] * 8)
                torch.testing.assert_close(got, model(self.ids), atol=2e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_appended_chunks_include_correct_past(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                model = TinyCausalLM(mode).eval()
                got, _ = chunk_logits(model, self.ids, [3, 2, 3])
                torch.testing.assert_close(got, model(self.ids), atol=2e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_future_does_not_change_prefix_logits(self):
        future = self.ids.clone()
        future[:, 4:] = 0
        for mode in MODES:
            with self.subTest(mode=mode):
                model = TinyCausalLM(mode).eval()
                torch.testing.assert_close(model(self.ids)[:, :4], model(future)[:, :4])

    def test_rectangular_upper_left_trap(self):
        # Um Q representa a posição 2: deve enxergar V = [1, 3, 8].
        q, k = torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 3, 1)
        v = torch.tensor([1.0, 3.0, 8.0]).reshape(1, 1, 3, 1)
        wrong = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        mask = causal_mask(1, 2, 3, q.device)
        right = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        self.assertEqual(wrong.item(), 1.0)
        self.assertEqual(right.item(), 4.0)
        self.assertTrue(torch.equal(causal_mask(2, 3, 5, q.device),
                                    torch.tensor([[1, 1, 1, 1, 0],
                                                  [1, 1, 1, 1, 1]], dtype=torch.bool)))

    @torch.inference_mode()
    def test_identical_greedy_ids(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                model = TinyCausalLM(mode).eval()
                left, right = (greedy(model, self.ids, 10, flag) for flag in (False, True))
                self.assertTrue(torch.equal(left, right))
                self.assertEqual(left.shape, (2, 18))

    @torch.inference_mode()
    def test_storage_dtype_shapes_and_capacity(self):
        for mode, size in zip(MODES, (256, 128, 64, 48)):
            with self.subTest(mode=mode):
                model = TinyCausalLM(mode).eval()
                cache = model.attn.make_cache(2, 11)
                ptr = cache.first.data_ptr()
                self.assertEqual(cache.bytes_per_token, size)
                self.assertEqual(cache.allocated_bytes, 2 * 11 * size)
                self.assertEqual(cache.used_bytes, 0)
                model(self.ids[:, :3], cache)
                model(self.ids[:, 3:], cache)
                self.assertEqual(cache.used, 8)
                self.assertEqual(cache.used_bytes, 2 * 8 * size)
                self.assertEqual(cache.first.data_ptr(), ptr)
                if mode == "mla":
                    self.assertEqual(cache.first.shape[2:], (1, 8))
                    self.assertEqual(cache.second.shape[2:], (1, 4))

    @torch.inference_mode()
    def test_overflow_keeps_cache_unchanged(self):
        model = TinyCausalLM("mha", max_length=8).eval()
        cache = model.attn.make_cache(2, 3)
        model(self.ids[:, :2], cache)
        with self.assertRaisesRegex(ValueError, "capacidade"):
            model(self.ids[:, 2:4], cache)
        self.assertEqual(cache.used, 2)
        with self.assertRaisesRegex(ValueError, "tabela"):
            model(self.ids[:, :7], cache)

    def test_mla_rope_preserves_norm(self):
        x = torch.randn(2, 5, 1, 4)
        y = rope(x, torch.arange(5) + 13)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))

    def test_mutable_cache_is_inference_only(self):
        model = TinyCausalLM("mha").eval()
        with self.assertRaisesRegex(ValueError, "inference_mode"):
            model(self.ids, model.attn.make_cache(2, 8))

    def test_cli_logic_smoke(self):
        r = run(8, 3, 1)
        self.assertEqual(set(r["runs"]), set(MODES))
        self.assertTrue(all(v["greedy_equal"] for v in r["runs"].values()))
        for v in r["runs"].values():
            self.assertGreater(v["timing"]["com_cache"]["p50_ms"], 0)


if __name__ == "__main__":
    unittest.main()

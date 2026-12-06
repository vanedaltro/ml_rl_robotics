import unittest

import torch

from flash_lab import attention, base, logits, online, run


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def check_online(self, t, tile):
        args = [torch.randn(2, 4, t, 8, dtype=torch.float64) * 5 for _ in range(3)]
        torch.testing.assert_close(online(*args, tile), attention(*args, "math"),
                                   rtol=1e-11, atol=1e-11)

    def test_single_token(self):
        self.check_online(1, 4)

    def test_partial_block(self):
        self.check_online(37, 8)

    def test_exact_blocks(self):
        self.check_online(32, 8)

    def test_tile_one(self):
        self.check_online(7, 1)

    def test_future_independence(self):
        q, k, v = [torch.randn(1, 4, 65, 8) for _ in range(3)]
        original = online(q, k, v, 16)
        v[..., 32:, :] += 100
        torch.testing.assert_close(online(q, k, v, 16)[..., :32, :], original[..., :32, :])

    def test_same_original_model(self):
        model = base.TinyCausalLM("mha").eval()
        x = torch.randint(32, (2, 79))
        with torch.inference_mode():
            for mode in ("dense", "math", "online"):
                with self.subTest(mode=mode):
                    torch.testing.assert_close(logits(model, x, mode), model(x),
                                               rtol=1e-4, atol=3e-6)

    def test_cpu_schema(self):
        r = run("cpu", [17], 2, 1)
        self.assertFalse(r["flash_executed"])
        self.assertEqual({x["mode"] for x in r["rows"]}, {"dense", "math", "online"})
        self.assertTrue(all(x["prefill"]["peak_extra_allocated_bytes"] is None for x in r["rows"]))

    @unittest.skipUnless(torch.cuda.is_available(), "requer CUDA")
    def test_flash_real_cuda(self):
        r = run("cuda", [127, 256], 3, 1)
        self.assertTrue(r["flash_executed"])
        self.assertEqual(sum(x["mode"] == "flash" for x in r["rows"]), 2)
        self.assertTrue(all(x["attention"]["peak_extra_allocated_bytes"] > 0 for x in r["rows"]))


if __name__ == "__main__":
    unittest.main()

import unittest
import torch
from quant_lab import PackedCache, base, batch_data, encode, pack, predict, unpack


class QuantLabTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        torch.set_num_threads(1)

    def test_real_bit_packing(self):
        for bits in (2, 4, 8):
            q = torch.randint(2**bits, (3, 16), dtype=torch.uint8)
            p = pack(q, bits)
            self.assertEqual(p.numel(), q.numel() * bits // 8)
            torch.testing.assert_close(unpack(p, bits), q.to(torch.int64))

    def test_constant_round_trip(self):
        for bits in (2, 4, 8):
            x = torch.full((3, 8), -2.3)
            torch.testing.assert_close(encode(x, bits).decode(), x)

    def test_error_bound(self):
        x = torch.randn(9, 8)
        for bits in (2, 4, 8):
            q = encode(x, bits)
            self.assertTrue(((q.decode() - x).abs() <= q.step / 2 + 1e-6).all())

    def test_group_axes_and_tail(self):
        x = torch.randn(2, 24, 4, 8)
        c = PackedCache(32, 2)
        k, v = c.append(x, x)
        torch.testing.assert_close(k[:, :8], encode(x[:, :8].movedim(1, -1), 2).decode().movedim(-1, 1))
        torch.testing.assert_close(v[:, :8], encode(x[:, :8], 2).decode())
        torch.testing.assert_close(k[:, -8:], x[:, -8:])
        torch.testing.assert_close(v[:, -8:], x[:, -8:])
        self.assertEqual(c.used_bytes, 2 * (16 * 80 + 8 * 256))

    def test_chunks_agree_and_prefix_immutable(self):
        x, y = torch.randn(1, 31, 4, 8), torch.randn(1, 31, 4, 8)
        one, chunks = PackedCache(31, 4), PackedCache(31, 4)
        ref = one.append(x, y)
        chunks.append(x[:, :17], y[:, :17])
        orig = chunks.blocks[0][0].packed
        tree = chunks.append(x[:, 17:], y[:, 17:])
        self.assertIs(orig, chunks.blocks[0][0].packed)
        for a, b in zip(ref, tree):
            torch.testing.assert_close(a, b)

    def test_capacity_and_validation(self):
        x = torch.randn(1, 17, 4, 8)
        with self.assertRaises(ValueError):
            PackedCache(16, 2).append(x, x)
        for args in ((16, 3), (16, 2, 3), (16, 4, 8, -1)):
            with self.assertRaises(ValueError):
                PackedCache(*args)

    def test_fp32_logits(self):
        model = base.TinyCausalLM("mha", max_length=128, vocab_size=144).eval()
        x = torch.randint(144, (4, 56))
        with torch.inference_mode():
            torch.testing.assert_close(model(x)[:, -1], predict(model, x)[0], atol=1e-6, rtol=1e-5)

    def test_weights_and_retrieval_fixture(self):
        model = base.TinyCausalLM("mha", vocab_size=144).eval()
        x, y = batch_data(32, 128, torch.Generator().manual_seed(2), 124)
        keys = x[:, :-1] // 8 == x[:, -1:] - 128
        self.assertTrue((keys.sum(1) == 1).all())
        torch.testing.assert_close(x[:, 3] % 8, y)
        before = {n: t.clone() for n, t in model.state_dict().items()}
        predict(model, x, 2)
        for name, t in model.state_dict().items():
            self.assertTrue(torch.equal(t, before[name]))

    def test_resident_bytes_shrink_but_not_16x(self):
        model = base.TinyCausalLM("mha", vocab_size=144).eval()
        x = torch.randint(144, (2, 128))
        counts = [predict(model, x, bits)[1] for bits in (None, 8, 4, 2)]
        self.assertEqual(counts, [32768, 17408, 13568, 11648])


if __name__ == "__main__":
    unittest.main()

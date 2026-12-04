import unittest

import torch

from looped_transformer import Model
from quantizacao import Int8Linear, payload, quantize


class QuantizacaoTests(unittest.TestCase):
    def test_zero_rows_and_finite_output(self):
        layer = torch.nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            layer.weight.zero_()
        quant = Int8Linear(layer)
        self.assertEqual(quant.qweight.dtype, torch.int8)
        torch.testing.assert_close(quant(torch.ones(3, 4)), torch.zeros(3, 2))

    def test_per_row_error_bound_and_bias(self):
        torch.manual_seed(17)
        layer = torch.nn.Linear(32, 16)
        quant = Int8Linear(layer)
        error = (layer.weight.detach() - quant.qweight * quant.scale).abs()
        self.assertTrue(torch.all(error <= quant.scale / 2 + 1e-7))
        torch.testing.assert_close(quant.bias, layer.bias.detach())

    def test_scope_payload_and_original_unchanged(self):
        for shared in (True, False):
            model = Model(shared=shared).eval()
            quant = quantize(model)
            self.assertEqual(len(quant.blocks), 1 if shared else 3)
            self.assertTrue(all(isinstance(b.mlp[0], Int8Linear) for b in quant.blocks))
            self.assertTrue(all(b.attn.in_proj_weight.dtype == torch.float32 for b in quant.blocks))
            self.assertIsInstance(model.blocks[0].mlp[0], torch.nn.Linear)
            self.assertLess(payload(quant), payload(model))
            with torch.inference_mode():
                self.assertEqual(quant(torch.zeros(2, 11, dtype=torch.long)).shape, (2, 10))


if __name__ == "__main__":
    unittest.main()

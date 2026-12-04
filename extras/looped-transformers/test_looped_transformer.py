import unittest

import torch
from torch import nn

from looped_transformer import Model, batch, n_params


class AddConstant(nn.Module):
    def forward(self, x):
        return x + 2


class LoopedTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_targets_match_python_pointer_chase(self):
        x, y = batch(128, 10, 3, torch.Generator().manual_seed(42))
        expected = []
        for row in x.tolist():
            node = row[-1]
            for _ in range(3):
                node = row[node]
            expected.append(node)
        self.assertEqual(y.tolist(), expected)

    def test_train_stream_is_reproducible(self):
        def sample(seed):
            return batch(16, 10, 3, torch.Generator().manual_seed(seed))
        x, y = sample(1)
        x1, y1 = sample(1)
        self.assertTrue(torch.equal(x, x1) and torch.equal(y, y1))
        self.assertFalse(torch.equal(x, sample(2)[0]))

    def test_published_test_set_has_no_exact_training_rows(self):
        held, _ = batch(2048, 10, 3, torch.Generator().manual_seed(900_001))
        held_rows = set(map(tuple, held.tolist()))
        for seed in (17, 29, 43):
            rng = torch.Generator().manual_seed(seed + 100_000)
            for _ in range(650):
                x, _ = batch(64, 10, 3, rng)
                self.assertTrue(held_rows.isdisjoint(map(tuple, x.tolist())))

    def test_sharing_preserves_parameter_count_but_changes_number_of_calls(self):
        m = Model(depth=3)
        self.assertEqual(n_params(m), n_params(Model(depth=1)))
        self.assertLess(n_params(m), n_params(Model(depth=3, shared=False)))
        calls = []
        hook = m.blocks[0].register_forward_hook(lambda module, inputs, out: calls.append(module))
        try:
            x = batch(2, 10, 3, torch.Generator().manual_seed(0))[0]
            self.assertEqual(m(x).shape, (2, 10))
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(block is m.blocks[0] for block in calls))
            m(x, steps=5)
            self.assertEqual(len(calls), 8)
        finally:
            hook.remove()

    def test_tied_grad_matches_sum_of_untied_grads(self):
        torch.manual_seed(8)
        tied, untied = Model(depth=3).double(), Model(depth=3, shared=False).double()
        untied.value.load_state_dict(tied.value.state_dict())
        untied.position.load_state_dict(tied.position.state_dict())
        untied.output.load_state_dict(tied.output.state_dict())
        for block in untied.blocks:
            block.load_state_dict(tied.blocks[0].state_dict())
        x, y = batch(4, 10, 3, torch.Generator().manual_seed(7))
        a, b = tied(x), untied(x)
        torch.testing.assert_close(a, b)
        nn.functional.cross_entropy(a, y).backward()
        nn.functional.cross_entropy(b, y).backward()
        for name, p in tied.blocks[0].named_parameters():
            parts = [dict(block.named_parameters())[name].grad for block in untied.blocks]
            torch.testing.assert_close(p.grad, sum(parts), rtol=1e-8, atol=1e-10)

    def test_damping_simple_increment(self):
        m = Model(depth=3, shared=False)
        m.blocks = nn.ModuleList([nn.Identity(), AddConstant(), nn.Identity()])
        m.output = nn.Identity()
        x = batch(3, 10, 3, torch.Generator().manual_seed(0))[0]
        baseline = m(x)
        torch.testing.assert_close(m(x, repeat_middle=3, damp=True), baseline)
        torch.testing.assert_close(m(x, repeat_middle=3), baseline + 4)

    def test_invalid_depth(self):
        x = batch(2, 10, 3, torch.Generator().manual_seed(0))[0]
        with self.assertRaises(ValueError):
            Model()(x, steps=0)
        with self.assertRaises(ValueError):
            Model(shared=False)(x, steps=2)


if __name__ == "__main__":
    unittest.main()

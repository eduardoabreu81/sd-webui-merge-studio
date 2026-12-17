"""Krea 2's queries and keys at another scale: the picture is the same, the merge was not (issue #1)."""

import unittest

import torch
from torch import nn

from merge_studio.qk_align import THRESHOLD, QKAligner, is_krea2
from tests.test_llm_adapter_merge import import_checkpoint_merge


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq, self.wk, self.wv = (nn.Linear(8, 8, bias=False) for _ in range(3))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()


class Krea2(nn.Module):
    def __init__(self, seed):
        torch.manual_seed(seed)
        super().__init__()
        self.txtfusion = nn.Module()
        self.txtfusion.layerwise_blocks = nn.ModuleList([Block()])
        self.blocks = nn.ModuleList([Block(), Block()])


class Other(nn.Module):
    """The same attention in a model that is not Krea 2."""

    def __init__(self, seed):
        torch.manual_seed(seed)
        super().__init__()
        self.blocks = nn.ModuleList([Block()])


def scaled(model, factor, names=(".wq", ".wk")):
    with torch.no_grad():
        for name, module in model.named_modules():
            if name.endswith(names):
                module.weight.mul_(factor)
    return model


class AlignerTests(unittest.TestCase):
    def test_only_krea2_is_recognised(self):
        self.assertTrue(is_krea2(n for n, _ in Krea2(0).named_modules()))
        self.assertFalse(is_krea2(n for n, _ in Other(0).named_modules()))

    def test_a_small_difference_is_left_alone(self):
        weight = torch.randn(8, 8)
        for factor in (1.0, 1.2, 1 / 1.2):
            align = QKAligner()
            other = weight * factor
            self.assertIs(align("blocks.0.attn.wq", weight, other), other)
            self.assertEqual(align.summary(), "")
        self.assertEqual(THRESHOLD, 1.25)

    def test_values_and_outputs_are_never_scaled(self):
        weight = torch.randn(8, 8)
        other = weight * 100
        self.assertIs(QKAligner()("blocks.0.attn.wv", weight, other), other)
        self.assertIs(QKAligner()("blocks.0.attn.wo", weight, other), other)

    def test_a_zero_or_broken_matrix_is_left_alone(self):
        weight = torch.randn(8, 8)
        for other in (torch.zeros(8, 8), torch.full((8, 8), float("inf"))):
            self.assertIs(QKAligner()("blocks.0.attn.wq", weight, other), other)


class MergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.merge = import_checkpoint_merge()

    def blend(self, a, b, c=None, mode="weighted_sum", multiplier=0.5):
        self.merge._merge_module_tree(a, b, c, mode, multiplier)
        return {k: v.clone() for k, v in a.state_dict().items()}

    def assertClose(self, x, y):
        for key in x:
            self.assertTrue(torch.allclose(x[key], y[key], atol=1e-5), key)

    def test_the_scale_of_b_no_longer_decides_the_merge(self):
        for factor in (100.0, 0.01):
            plain = self.blend(Krea2(1), scaled(Krea2(2), factor))
            again = self.blend(Krea2(1), scaled(Krea2(2), factor * 3))
            self.assertClose(plain, again)

    def test_model_c_is_brought_along(self):
        plain = self.blend(Krea2(1), Krea2(2), Krea2(3), "add_difference", 1.0)
        moved = self.blend(Krea2(1), scaled(Krea2(2), 50), scaled(Krea2(3), 0.02), "add_difference", 1.0)
        values = [k for k in plain if ".wv" in k]
        self.assertClose({k: plain[k] for k in values}, {k: moved[k] for k in values})
        for key in plain:
            self.assertLess(float(moved[key].norm()), 5 * float(Krea2(1).state_dict()[key].norm()), key)

    def test_an_ordinary_merge_is_the_same_bytes(self):
        a, b = Krea2(1), scaled(Krea2(1), 1.1)
        expected = {k: v * 0.5 + b.state_dict()[k] * 0.5 for k, v in a.state_dict().items()}
        self.assertClose(self.blend(a, b), expected)

    def test_another_architecture_keeps_its_scales(self):
        b = scaled(Other(2), 100)
        merged = self.blend(Other(1), b)
        self.assertGreater(float(merged["blocks.0.attn.wq.weight"].norm()), 20 * float(Other(1).state_dict()["blocks.0.attn.wq.weight"].norm()))


if __name__ == "__main__":
    unittest.main()

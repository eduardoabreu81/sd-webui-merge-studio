"""Trim Difference, Low-Rank Difference and the two Cosine Sums.

Every case runs on numpy, and on torch too where it is installed: the merge
uses torch, and the two libraries have to agree on the same formula.
"""

import os
import unittest

import numpy as np

from merge_studio.checkpoint_inspector import _describe_merge_math
from merge_studio.merge_modes import (
    INTERP_ADD_DIFFERENCE,
    INTERP_COSINE_A,
    INTERP_COSINE_B,
    INTERP_LOW_RANK_DIFFERENCE,
    INTERP_TRIM_DIFFERENCE,
    INTERP_WEIGHTED_SUM,
    blend_tensors,
    low_rank,
    merge_mode,
    merge_mode_panel,
    row_agreement,
)

try:
    import torch
except ImportError:
    torch = None

RNG = np.random.default_rng(3)


def noise(*shape):
    return RNG.standard_normal(shape).astype("float32")


class DifferenceModeCase(unittest.TestCase):
    def blend(self, method, alpha, beta, a, b, c=None, **kwargs):
        """The result on numpy, checked against torch on the way."""
        result = blend_tensors(method, alpha, beta, a, b, c, xp=np, **kwargs)
        if torch is not None and result is not None:
            tensors = [None if t is None else torch.from_numpy(t.copy()) for t in (a, b, c)]
            other = blend_tensors(method, alpha, beta, *tensors, xp=torch, **kwargs)
            np.testing.assert_allclose(other.numpy(), result, atol=2e-3)
        return result


class TrimTests(DifferenceModeCase):
    a = np.zeros(10, dtype="float32")
    b = np.array([1, -2, 3, -4, 5, -6, 7, -8, 9, -10], dtype="float32")

    def test_only_the_largest_changes_arrive_whatever_their_sign(self):
        out = self.blend(INTERP_TRIM_DIFFERENCE, 1.0, 0.7, self.a, self.b)
        np.testing.assert_allclose(out, [0, 0, 0, 0, 0, 0, 0, -8, 9, -10])

    def test_nothing_trimmed_is_a_weighted_sum(self):
        a, b = noise(8, 8), noise(8, 8)
        np.testing.assert_allclose(
            self.blend(INTERP_TRIM_DIFFERENCE, 0.3, 0.0, a, b),
            self.blend(INTERP_WEIGHTED_SUM, 0.3, 0.0, a, b),
            atol=1e-6,
        )

    def test_everything_trimmed_is_model_a(self):
        a = noise(4, 4)
        np.testing.assert_array_equal(self.blend(INTERP_TRIM_DIFFERENCE, 1.0, 1.0, a, noise(4, 4)), a)

    def test_unchanged_values_are_not_taken_for_changes(self):
        b = np.zeros(10, dtype="float32")
        b[0] = 5
        np.testing.assert_array_equal(self.blend(INTERP_TRIM_DIFFERENCE, 1.0, 0.5, self.a, b), b)


class LowRankTests(DifferenceModeCase):
    def setUp(self):
        self.a = noise(200, 120)
        self.c = noise(200, 120)
        #: What the finetune really did: four directions.
        self.change = noise(200, 4) @ noise(4, 120)

    def test_the_strong_directions_arrive_and_the_scatter_stays_out(self):
        scatter = 0.1 * noise(200, 120)
        b = self.c + self.change + scatter
        out = self.blend(INTERP_LOW_RANK_DIFFERENCE, 1.0, 0.0, self.a, b, self.c, rank=4)
        left = np.linalg.norm(out - self.a - self.change)
        self.assertLess(left, 0.35 * np.linalg.norm(scatter))

    def test_it_matches_an_exact_svd(self):
        delta = self.change + 0.1 * noise(200, 120)
        u, s, vh = np.linalg.svd(delta, full_matrices=False)
        exact = np.linalg.norm(delta - (u[:, :4] * s[:4]) @ vh[:4])
        self.assertLess(np.linalg.norm(delta - low_rank(delta, 4, np)), 1.001 * exact)

    def test_a_rank_as_large_as_the_layer_is_add_difference(self):
        b = noise(200, 120)
        np.testing.assert_allclose(
            self.blend(INTERP_LOW_RANK_DIFFERENCE, 0.5, 0.0, self.a, b, self.c, rank=512),
            self.blend(INTERP_ADD_DIFFERENCE, 0.5, 0.0, self.a, b, self.c),
        )

    def test_the_same_merge_gives_the_same_file(self):
        delta = noise(200, 120)
        np.testing.assert_array_equal(low_rank(delta, 8, np), low_rank(delta, 8, np))

    def test_a_convolution_is_reduced_and_keeps_its_shape(self):
        delta = noise(64, 32, 3, 3)
        reduced = low_rank(delta, 4, np)
        self.assertEqual(reduced.shape, delta.shape)
        self.assertEqual(np.linalg.matrix_rank(reduced.reshape(64, -1), tol=1e-3), 4)

    def test_vectors_and_untouched_layers_come_back_whole(self):
        for delta in (noise(50), np.zeros((64, 64), dtype="float32")):
            np.testing.assert_array_equal(low_rank(delta, 4, np), delta)

    def test_an_empty_model_c_measures_b_from_a(self):
        b = self.a + self.change
        out = self.blend(INTERP_LOW_RANK_DIFFERENCE, 1.0, 0.0, self.a, b, None, rank=4, c_is_a=True)
        np.testing.assert_allclose(out, b, atol=2e-3)

    def test_a_layer_model_c_lacks_is_skipped_and_not_measured_from_a(self):
        self.assertIsNone(blend_tensors(INTERP_LOW_RANK_DIFFERENCE, 1.0, 0.0, self.a, self.a, None, xp=np))

    def test_no_other_mode_accepts_an_empty_model_c(self):
        self.assertIsNone(blend_tensors(INTERP_ADD_DIFFERENCE, 1.0, 0.0, self.a, self.a, None, xp=np, c_is_a=True))


class CosineTests(DifferenceModeCase):
    def setUp(self):
        self.a = noise(300, 64)
        # From row 0, nearly the same, to row 299, very different.
        self.b = self.a + np.linspace(0.001, 2, 300, dtype="float32")[:, None] * noise(300, 64)

    def test_a_stays_where_the_models_differ_most(self):
        out = self.blend(INTERP_COSINE_A, 0.5, 0.0, self.a, self.b)
        worst = int(np.argmin(row_agreement(self.a, self.b, np)))
        np.testing.assert_allclose(out[worst], self.a[worst], atol=1e-6)
        np.testing.assert_allclose(out[0], (self.a[0] + self.b[0]) / 2, atol=1e-4)

    def test_b_takes_over_where_the_models_differ_most(self):
        out = self.blend(INTERP_COSINE_B, 0.25, 0.0, self.a, self.b)
        worst = int(np.argmin(row_agreement(self.a, self.b, np)))
        np.testing.assert_allclose(out[worst], self.b[worst], atol=1e-6)
        np.testing.assert_allclose(out[0], 0.75 * self.a[0] + 0.25 * self.b[0], atol=1e-4)

    def test_one_odd_row_does_not_flatten_the_others(self):
        before = row_agreement(self.a, self.b, np)
        odd = self.b.copy()
        odd[299] = -self.a[299]
        after = row_agreement(self.a, odd, np)
        self.assertLess(np.abs(after[:290] - before[:290]).mean(), 0.05)

    def test_identical_models_and_empty_rows_are_left_alone(self):
        a = self.a.copy()
        a[5] = 0
        for method in (INTERP_COSINE_A, INTERP_COSINE_B):
            out = self.blend(method, 0.5, 0.0, a, a.copy())
            np.testing.assert_allclose(out, a, atol=1e-6)

    def test_vectors_get_a_plain_blend(self):
        a, b = noise(20), noise(20)
        for method in (INTERP_COSINE_A, INTERP_COSINE_B):
            np.testing.assert_allclose(self.blend(method, 0.3, 0.0, a, b), a + 0.3 * (b - a), atol=1e-6)

    def test_convolutions_keep_their_shape(self):
        out = self.blend(INTERP_COSINE_A, 0.5, 0.0, noise(16, 8, 3, 3), noise(16, 8, 3, 3))
        self.assertEqual(out.shape, (16, 8, 3, 3))


class DescriptionTests(unittest.TestCase):
    def test_the_panel_says_model_c_is_optional_and_that_there_is_a_rank(self):
        panel = merge_mode_panel(INTERP_LOW_RANK_DIFFERENCE)
        self.assertIn("C (optional)", panel)
        self.assertIn("rank", panel)

    def test_the_inspector_shows_what_the_difference_was_measured_from(self):
        recipe = {"multiplier": 0.5, "rank": 32}
        _, with_c = _describe_merge_math(INTERP_LOW_RANK_DIFFERENCE, recipe)
        _, without = _describe_merge_math(INTERP_LOW_RANK_DIFFERENCE, {**recipe, "c_is_a": True})
        self.assertIn("B &minus; C", with_c)
        self.assertIn("B &minus; A", without)
        self.assertIn("32", with_c)

    def test_none_of_them_is_random(self):
        for key in (INTERP_TRIM_DIFFERENCE, INTERP_LOW_RANK_DIFFERENCE, INTERP_COSINE_A, INTERP_COSINE_B):
            self.assertFalse(merge_mode(key).needs_seed)


class LowRankRobustnessTests(unittest.TestCase):
    def test_a_layer_with_nan_does_not_stop_the_merge(self):
        # The SVD raises on it. Seen in published SDXL files, in a text
        # encoder layer that nothing reads.
        from merge_studio.merge_modes import INTERP_LOW_RANK_DIFFERENCE, blend_tensors

        rng = np.random.default_rng(0)
        a, b = rng.standard_normal((2, 90, 80))
        b[3, 5] = np.nan
        out = blend_tensors(INTERP_LOW_RANK_DIFFERENCE, 0.5, 0.0, a, b, xp=np, rank=8, c_is_a=True)
        self.assertEqual(a.shape, out.shape)
        self.assertEqual([[3, 5]], np.argwhere(np.isnan(out)).tolist())

    def test_layers_are_only_sent_to_the_gpu_when_the_choice_was_left_open(self):
        # checkpoint_merge needs torch and Forge, so this reads its source.
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "merge_studio", "checkpoint_merge.py")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn('if mode.needs_rank and target_device.type == "cpu" and device_choice == "auto":', text)
        self.assertIn("except torch.cuda.OutOfMemoryError:", text)


if __name__ == "__main__":
    unittest.main()

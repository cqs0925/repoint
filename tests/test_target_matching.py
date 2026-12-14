import unittest

import numpy as np
import torch

from unipoint.datasets.target_matching import random_target_permutation, sinkhorn_barycentric_target


class TargetMatchingTest(unittest.TestCase):
    def test_random_permutation_is_seeded_bijection(self):
        first = random_target_permutation(17, 23)
        np.testing.assert_array_equal(first, random_target_permutation(17, 23))
        np.testing.assert_array_equal(np.sort(first), np.arange(17))
        self.assertFalse(np.array_equal(first, random_target_permutation(17, 24)))

    def test_sinkhorn_is_balanced_finite_and_permutation_equivariant(self):
        generator = torch.Generator().manual_seed(7)
        source = torch.randn(2, 11, 3, generator=generator)
        target = torch.randn(2, 11, 3, generator=generator)
        result, diagnostics = sinkhorn_barycentric_target(
            source, target, epsilon=0.2, iterations=100
        )
        self.assertEqual(result.shape, source.shape)
        self.assertTrue(torch.isfinite(result).all())
        self.assertLess(float(diagnostics["row_marginal_max_error"].max()), 1e-2)
        self.assertLess(float(diagnostics["column_marginal_max_error"].max()), 2e-5)
        source_order = torch.tensor([3, 1, 9, 0, 5, 2, 10, 7, 4, 8, 6])
        target_order = torch.tensor([6, 4, 8, 1, 10, 0, 7, 2, 9, 3, 5])
        permuted, _ = sinkhorn_barycentric_target(
            source[:, source_order], target[:, target_order], epsilon=0.2, iterations=100
        )
        torch.testing.assert_close(permuted, result[:, source_order], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()

import unittest
import numpy as np
from src.metrics.pci import (
    binarize_spatiotemporal_response,
    compute_bootstrap_max_thresholds,
    compute_casali_pci,
    compute_casali_pci_with_thresholds,
    compute_evoked_response,
    compute_per_cell_thresholds,
    compute_per_layer_thresholds,
    lempel_ziv_76,
    pci_from_binary_matrix,
)


class TestCasaliPCI(unittest.TestCase):

    def test_lz76_complexity(self):
        # Uniform pattern
        c_ones = lempel_ziv_76("1111111111")
        self.assertLess(c_ones, 5)

        # Alternating pattern
        c_alt = lempel_ziv_76("1010101010")
        self.assertGreaterEqual(c_alt, 2)

    def test_evoked_response_isolation(self):
        shape = (12, 20)
        base = np.zeros(shape)
        pert = np.ones(shape) * 2.0
        delta = compute_evoked_response(base, pert)
        self.assertEqual(delta.shape, (12, 20))
        self.assertAlmostEqual(delta[0, 0], 2.0, places=3)

    def test_pci_zero_perturbation(self):
        evoked = np.zeros((12, 30))
        noise = np.ones((12, 30))
        pci = compute_casali_pci(evoked, baseline_noise=noise, significance_percentile=99.0)
        self.assertEqual(pci, 0.0)

    def test_pci_high_complexity(self):
        np.random.seed(42)
        # 50% exceeding threshold, highly differentiated spatial-temporal pattern
        evoked = np.random.choice([0.0, 10.0], size=(12, 40))
        noise = np.full((12, 40), 1.0)
        pci = compute_casali_pci(evoked, baseline_noise=noise, significance_percentile=99.0)
        self.assertGreater(pci, 0.5)
        self.assertLessEqual(pci, 1.0)


class TestLempelZivFast(unittest.TestCase):
    def test_fast_matches_reference_on_random_and_structured_strings(self):
        import numpy as np
        from src.metrics.pci import lempel_ziv_76, lempel_ziv_76_fast
        rng = np.random.default_rng(0)
        cases = ["0", "1", "01", "0001101001000101", "0" * 50, "01" * 40, "1" * 7 + "0"]
        cases += ["".join(rng.integers(0, 2, n).astype(str)) for n in (10, 57, 300, 1000)]
        cases += ["".join((rng.random(800) < p).astype(int).astype(str)) for p in (0.05, 0.3)]
        for s in cases:
            self.assertEqual(lempel_ziv_76_fast(s), lempel_ziv_76(s), msg=s[:30])


class TestThresholdVariantsAndBinaryPCI(unittest.TestCase):
    def test_pci_from_binary_matrix_matches_compute_casali_pci(self):
        rng = np.random.default_rng(7)
        evoked = rng.normal(0.0, 2.0, size=(12, 20))
        noise = rng.normal(0.0, 0.5, size=(12, 20))
        binary, _ = binarize_spatiotemporal_response(evoked, baseline_noise=noise, significance_percentile=95.0)
        for clip in (True, False):
            expected = compute_casali_pci(evoked, baseline_noise=noise, significance_percentile=95.0, clip=clip)
            actual = pci_from_binary_matrix(binary, clip=clip)
            self.assertAlmostEqual(actual, expected, places=12)

    def test_pci_from_binary_matrix_supports_3d_full_states(self):
        rng = np.random.default_rng(11)
        binary_3d = (rng.random((4, 8, 16)) < 0.25).astype(np.uint8)
        score = pci_from_binary_matrix(binary_3d, clip=False)
        self.assertGreater(score, 0.5)
        self.assertEqual(pci_from_binary_matrix(np.zeros((4, 8, 16), dtype=np.uint8)), 0.0)
        self.assertEqual(pci_from_binary_matrix(np.ones((4, 8, 16), dtype=np.uint8)), 0.0)

    def test_bootstrap_max_thresholds_shapes_determinism_and_pos0_isolation(self):
        rng = np.random.default_rng(42)
        realizations = np.abs(rng.normal(0.0, 1.0, size=(32, 6, 12)))
        # Inject layer-dependent scale and a massive pos=0 attention-sink column
        scales = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])[None, :, None]
        realizations = realizations * scales
        realizations[:, :, 0] *= 50.0

        th_all_a = compute_bootstrap_max_thresholds(realizations, n_boot=300, seed=5, exclude_pos0=False)
        th_all_b = compute_bootstrap_max_thresholds(realizations, n_boot=300, seed=5, exclude_pos0=False)
        th_no0 = compute_bootstrap_max_thresholds(realizations, n_boot=300, seed=5, exclude_pos0=True)

        np.testing.assert_array_equal(th_all_a, th_all_b)
        self.assertEqual(th_all_a.shape, (6, 1))
        self.assertEqual(th_no0.shape, (6, 1))
        # Excluding pos=0 removes the 50x attention-sink inflation at every layer
        self.assertTrue(np.all(th_all_a > 10.0 * th_no0))
        # Deeper layers have strictly higher thresholds due to layer scale
        self.assertGreater(float(th_no0[-1, 0]), float(th_no0[0, 0]) * 15.0)

        # 4D full hidden-state realizations
        full_r = np.abs(rng.normal(0.0, 1.0, size=(8, 4, 6, 8)))
        th_4d = compute_bootstrap_max_thresholds(full_r, n_boot=100, seed=3)
        self.assertEqual(th_4d.shape, (4, 1, 1))
        self.assertTrue(np.all(th_4d > 0.0))

    def test_per_layer_and_per_cell_thresholds_and_zero_evoked(self):
        rng = np.random.default_rng(19)
        realizations = np.abs(rng.normal(0.0, 1.0, size=(24, 5, 10)))
        realizations[:, :, 0] = 20.0 + np.abs(rng.normal(0.0, 1.0, size=(24, 5)))

        pl_2d = compute_per_layer_thresholds(realizations[0], significance_percentile=99.0, exclude_pos0=False)
        pl_2d_no0 = compute_per_layer_thresholds(realizations[0], significance_percentile=99.0, exclude_pos0=True)
        pl_3d = compute_per_layer_thresholds(realizations, significance_percentile=99.0, exclude_pos0=True)
        pc_3d = compute_per_cell_thresholds(realizations, significance_percentile=99.0)

        self.assertEqual(pl_2d.shape, (5, 1))
        self.assertEqual(pl_3d.shape, (5, 1))
        self.assertEqual(pc_3d.shape, (5, 10))
        self.assertTrue(np.all(pl_2d > pl_2d_no0))
        # Per-cell isolates pos=0 without inflating pos>=1 thresholds
        self.assertGreater(float(pc_3d[:, 0].mean()), float(pc_3d[:, 1:].mean()) * 10.0)

        zero_evoked = np.zeros((5, 10))
        for th in (float(np.percentile(realizations[0], 99.0)), pl_3d, pc_3d):
            pci, rate = compute_casali_pci_with_thresholds(zero_evoked, th)
            self.assertEqual(pci, 0.0)
            self.assertEqual(rate, 0.0)

    def test_threshold_floor_and_validation_errors(self):
        zeros = np.zeros((4, 3, 5))
        th = compute_bootstrap_max_thresholds(zeros, n_boot=20, seed=0)
        np.testing.assert_allclose(th, 1e-4)
        with self.assertRaises(ValueError):
            compute_bootstrap_max_thresholds(np.ones((3, 5)))
        with self.assertRaises(ValueError):
            compute_bootstrap_max_thresholds(zeros, n_boot=0)
        with self.assertRaises(ValueError):
            pci_from_binary_matrix(np.ones((5,)))

    def test_finite_size_causal_wedge_non_monotonicity(self):
        """A growing contiguous causal wedge jumps at p1=0.015 then drops as occupancy fills."""
        n_layers, n_tok = 24, 14
        cone = sorted(
            ((l - 3) / 21.0 + (t - 4) / 10.0, l, t)
            for l in range(3, n_layers)
            for t in range(4, n_tok)
        )
        scores = {}
        for k in (4, 6, 34, 168):  # p1 = 0.012, 0.018, 0.101, 0.500
            mat = np.zeros((n_layers, n_tok), dtype=np.uint8)
            for _, l, t in cone[:k]:
                mat[l, t] = 1
            scores[k] = pci_from_binary_matrix(mat, clip=True)
        self.assertEqual(scores[4], 0.0)
        self.assertGreater(scores[6], 0.8)
        self.assertGreater(scores[6], scores[34])
        self.assertGreater(scores[34], scores[168])


if __name__ == "__main__":
    unittest.main()

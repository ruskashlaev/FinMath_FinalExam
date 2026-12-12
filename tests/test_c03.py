"""Checks for the C03 paired tests and input rules."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulation import c03


class StatisticsTests(unittest.TestCase):
    def test_mean_test_uses_the_paired_differences(self):
        effect, t, p, low, high = c03.mean_test(np.array([-1., -2., -3.]), 'less')
        self.assertEqual(effect, -2.)
        self.assertAlmostEqual(t, -2 * np.sqrt(3))
        self.assertAlmostEqual(p, .03708995011372426)
        self.assertAlmostEqual(low + high, 2 * effect)
        _, _, reverse_p, _, _ = c03.mean_test(np.array([-1., -2., -3.]), 'greater')
        self.assertAlmostEqual(p + reverse_p, 1.)

    def test_exact_sign_omits_zero_pairs(self):
        used, negatives, effect, p, low, high = c03.sign_test(np.array([-3., -2., -1., 0., 1.]))
        self.assertEqual((used, negatives, effect, p), (4, 3, .75, .3125))
        self.assertLess(low, effect)
        self.assertGreater(high, effect)

    def test_holm_retains_the_three_test_family_and_original_order(self):
        np.testing.assert_allclose(c03.holm([.04, .01, .03]), [.06, .03, .06])
        np.testing.assert_allclose(c03.holm([.04, .01, np.nan]), [.08, .03, np.nan])

    def test_undefined_inference_is_not_reported_as_a_rejection(self):
        pairs = pd.DataFrame({'seed': [1, 2, 3], 'h1_diff': [-1., -1., -1.],
                              'h2_diff': [0., 0., 0.], 'h3_diff': [1., 1., 1.]})
        results = c03.test_hypotheses(pairs)
        self.assertTrue(results['p_holm'].isna().all())
        self.assertTrue(results['decision'].eq('not testable').all())

    def test_reused_seed_is_rejected(self):
        rows = pd.DataFrame({'seed': [1, 1], 'h1_d': [.3, .4], 'h1_dg': [.2, .3], 'h1_diff': [-.1, -.1]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.csv'
            rows.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'one integer seed'):
                c03.read_pairs(path, ('h1',))


if __name__ == '__main__':
    unittest.main()

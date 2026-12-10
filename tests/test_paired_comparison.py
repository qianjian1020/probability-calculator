"""逐期配对比较（McNemar 精确检验）回归测试。"""

import unittest

from engine.backtest.experiments import paired_comparison


class TestPairedComparison(unittest.TestCase):
    def test_counts(self):
        a = [True, True, False, False, True]
        b = [True, False, True, False, False]
        out = paired_comparison(a, b)
        self.assertEqual(out["both_hit"], 1)
        self.assertEqual(out["a_only"], 2)
        self.assertEqual(out["b_only"], 1)
        self.assertEqual(out["neither"], 1)
        self.assertEqual(out["discordant"], 3)

    def test_mcnemar_known_value(self):
        # a_only=10、b_only=2：双侧 p = (1+12+66+66+12+1)/4096 = 0.038574
        a = [True] * 10 + [False] * 2
        b = [False] * 10 + [True] * 2
        out = paired_comparison(a, b)
        self.assertEqual(out["a_only"], 10)
        self.assertEqual(out["b_only"], 2)
        self.assertAlmostEqual(out["mcnemar_p"], 0.038574, places=6)

    def test_no_discordant_gives_p_one(self):
        a = [True, False, True]
        out = paired_comparison(a, list(a))
        self.assertEqual(out["discordant"], 0)
        self.assertEqual(out["mcnemar_p"], 1.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            paired_comparison([True], [True, False])


if __name__ == "__main__":
    unittest.main()

"""看板纯函数回归测试（不依赖 torch）。"""

import unittest

from scripts.build_dashboard import next_issue, streaks, svg_dots, svg_line, wilson_ci


class TestDashboardHelpers(unittest.TestCase):
    def test_next_issue(self):
        self.assertEqual(next_issue("2026330"), "2026331")
        self.assertEqual(next_issue("2026365"), "2027001")

    def test_wilson_ci(self):
        lo, hi = wilson_ci(66, 201)
        self.assertAlmostEqual(lo, 0.2672, delta=0.001)
        self.assertAlmostEqual(hi, 0.3960, delta=0.001)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_streaks(self):
        out = streaks([True, True, False, True, True, True])
        self.assertEqual(out["current"], 3)
        self.assertTrue(out["current_hit"])
        self.assertEqual(out["longest_hit"], 3)
        self.assertEqual(out["longest_miss"], 1)
        out2 = streaks([True, False, False])
        self.assertEqual(out2["current"], 2)
        self.assertFalse(out2["current_hit"])
        self.assertEqual(streaks([])["current"], 0)

    def test_svg_helpers(self):
        line = svg_line([0.3, 0.35, 0.33], ref=0.343)
        self.assertIn("<svg", line)
        self.assertIn("34%", line)
        rows = [
            {"issue": "2026330", "date": "2026-12-10", "actual": "144",
             "kept": "0136789/0123489/0125679", "hit": True},
            {"issue": "2026329", "date": "2026-12-09", "actual": "820",
             "kept": "0136789/0123489/0125679", "hit": False},
        ]
        dots = svg_dots(rows, kind="freq")
        self.assertEqual(dots.count("<circle"), 2)
        self.assertIn('data-kind="freq"', dots)
        self.assertIn('data-idx="0"', dots)
        self.assertIn("#d32f2f", dots)
        self.assertIn("2026330期", dots)


if __name__ == "__main__":
    unittest.main()

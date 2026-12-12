"""七选杀号规则回归测试：每位按频率排除最低 3 个，剩 7 个组 343 注直选。"""

import unittest
from pathlib import Path
from unittest.mock import patch

from engine.prediction.seven_pick import build_picks, build_straight_combos, pick_seven
from engine.sources.draw_loader import DrawRecord, load_draws


def _draw(issue: str, digits):
    return DrawRecord(
        lottery="pl3",
        issue=issue,
        draw_date="2026-12-10",
        d1=digits[0],
        d2=digits[1],
        d3=digits[2],
        trial_d1=None,
        trial_d2=None,
        trial_d3=None,
        sales_rmb=0,
        is_promo=False,
        limit_note="",
        source_type="test",
    )


class TestSevenPick(unittest.TestCase):
    def test_excludes_lowest_frequency_three_per_position(self):
        # 构造 10 期：百位 0 出现 5 次、1 出现 3 次、2 出现 2 次，其余 0 次；
        # 频率最低的 3 个应为数字升序的 3、4、5（0 次并列取最小数字）。
        draws = (
            [_draw(f"202600{i}", (0, 0, 0)) for i in range(5)]
            + [_draw(f"202601{i}", (1, 1, 1)) for i in range(3)]
            + [_draw(f"202602{i}", (2, 2, 2)) for i in range(2)]
        )
        picks = pick_seven(draws, window=10)
        for pos in ("百位", "十位", "个位"):
            self.assertEqual(picks[pos]["excluded"], [3, 4, 5])
            self.assertEqual(picks[pos]["kept"], [0, 1, 2, 6, 7, 8, 9])

    def test_combos_are_343_distinct_and_within_kept(self):
        picks = {
            "百位": {"excluded": [4, 6, 7], "kept": [0, 1, 2, 3, 5, 8, 9]},
            "十位": {"excluded": [0, 1, 3], "kept": [2, 4, 5, 6, 7, 8, 9]},
            "个位": {"excluded": [4, 5, 8], "kept": [0, 1, 2, 3, 6, 7, 9]},
        }
        combos = build_straight_combos(picks)
        self.assertEqual(len(combos), 343)
        self.assertEqual(len(set(combos)), 343)
        self.assertEqual(combos[0], "020")
        self.assertEqual(combos[-1], "999")
        for c in combos:
            self.assertIn(int(c[0]), picks["百位"]["kept"])
            self.assertIn(int(c[1]), picks["十位"]["kept"])
            self.assertIn(int(c[2]), picks["个位"]["kept"])

    def test_build_picks_on_real_snapshot(self):
        result = build_picks(Path(__file__).resolve().parent.parent, lottery="pl3", window=100)
        self.assertEqual(result["combo_count"], 343)
        self.assertEqual(result["cost_rmb"], 686)
        self.assertEqual(result["coverage"], 0.343)
        self.assertEqual(result["expected_value_rmb"], -329.28)

    def test_walkforward_hit_rate_matches_theory(self):
        # 零前视滚动检验：命中率应在理论 34.3% 附近（±3 sigma 量级区间），
        # 逐位“实际数字落在排除集里”的比例应在 30% 附近。
        from scripts.verify_seven_pick import verify_seven_pick

        root = Path(__file__).resolve().parent.parent
        draws = [draw for draw in load_draws(root, "fc3d") if "2026030" <= draw.issue <= "2026330"]
        with patch("scripts.verify_seven_pick.load_draws", return_value=draws):
            result = verify_seven_pick(root, lottery="fc3d", window=100)
        self.assertEqual(result["trials"], 201)
        self.assertGreaterEqual(result["hit_rate"], 0.25)
        self.assertLessEqual(result["hit_rate"], 0.45)
        self.assertGreaterEqual(result["binomial_p_vs_expected"], 0.05)
        for pos in ("百位", "十位", "个位"):
            self.assertGreaterEqual(result["excluded_hit_rate"][pos], 0.20)
            self.assertLessEqual(result["excluded_hit_rate"][pos], 0.40)


if __name__ == "__main__":
    unittest.main()

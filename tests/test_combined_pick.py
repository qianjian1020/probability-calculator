"""结合选号（频率 + LSTM）回归测试。"""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from engine.prediction.combined_pick import build_combined_picks, combine_position
from engine.sources.draw_loader import load_draws

HAS_TORCH = importlib.util.find_spec("torch") is not None
ROOT = Path(__file__).resolve().parent.parent


class TestCombinePosition(unittest.TestCase):
    def test_excludes_lowest_combined_score(self):
        # 频率最低的数字 4、LSTM 概率最低的数字 7；等权合成后排除 4、5、7。
        freq_norm = {d: 0.10 for d in range(10)}
        freq_norm.update({4: 0.05, 5: 0.06, 6: 0.12})
        lstm_probs = [0.10] * 10
        lstm_probs[7] = 0.02
        lstm_probs[5] = 0.05
        out = combine_position(freq_norm, lstm_probs, weight=0.5)
        self.assertEqual(out["excluded"], [4, 5, 7])
        self.assertEqual(len(out["kept"]), 7)
        self.assertNotIn(4, out["kept"])

    def test_weight_zero_uses_lstm_only(self):
        freq_norm = {d: 0.10 for d in range(10)}
        freq_norm[0] = 0.01  # 频率最低，但权重为 0 时不应影响排除
        lstm_probs = [0.10] * 10
        lstm_probs[9] = 0.01
        lstm_probs[8] = 0.02
        lstm_probs[7] = 0.03
        out = combine_position(freq_norm, lstm_probs, weight=0.0)
        self.assertEqual(out["excluded"], [7, 8, 9])

    def test_build_combined_picks_on_real_snapshot(self):
        # Use the draw history available when the checked-in model was trained.
        draws = [draw for draw in load_draws(ROOT, "fc3d") if draw.issue <= "2026330"]
        with patch("engine.prediction.combined_pick.load_draws", return_value=draws):
            result = build_combined_picks(ROOT, lottery="fc3d", window=100)
        self.assertEqual(result["based_on_issue"], "2026330")
        self.assertEqual(result["combo_count"], 343)
        self.assertEqual(result["cost_rmb"], 686)
        self.assertEqual(result["coverage"], 0.343)
        self.assertEqual(result["weight_freq"], 0.5)
        for pos in ("百位", "十位", "个位"):
            self.assertEqual(len(result["picks"][pos]["kept"]), 7)
            self.assertEqual(len(result["picks"][pos]["excluded"]), 3)


@unittest.skipUnless(HAS_TORCH, "需 torch（.venv-lstm）")
class TestLstmSignal(unittest.TestCase):
    def test_forward_shape_and_probs_sum_to_one(self):
        import torch

        from engine.prediction.lstm_signal import KittenCN3D, build_sequences

        draws = [(i % 10, (i + 1) % 10, (i + 2) % 10) for i in range(12)]
        x, y = build_sequences(draws, window=5)
        self.assertEqual(x.shape, (7, 5, 3))
        model = KittenCN3D()
        model.eval()
        with torch.no_grad():
            log_probs = model(x)
        self.assertEqual(log_probs.shape, (7, 3, 10))
        probs = torch.exp(log_probs)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(7, 3), atol=1e-5))

    def test_trained_probs_file_matches_snapshot(self):
        import json

        payload = json.loads(
            (ROOT / "data" / "fc3d" / "lstm_probs_2026330.json").read_text(encoding="utf-8")
        )
        self.assertEqual(payload["based_on_issue"], "2026330")
        self.assertEqual(len(payload["probs"]), 3)
        for row in payload["probs"]:
            self.assertEqual(len(row), 10)
            self.assertAlmostEqual(sum(row), 1.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()

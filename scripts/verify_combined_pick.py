"""滚动验证结合选号：冻结 LSTM + 滚动频率，零前视检验。

方法：
- LSTM 只在试验窗口开始之前的数据上训练一次，试验期内冻结；
  每一期只用该期之前的数据（频率取前 100 期，LSTM 输入取前 5 期），
  检验该期实际开奖是否在 343 注内；
- 对照组：纯频率七选、每位随机排除 3 个（固定种子），同样 343 注；
- 试验期数默认 20 期（LSTM 每试验期重训成本高，冻结模型只够支撑
  短窗口验证；样本小，结论只看方向，不下强结论）。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict

from engine.backtest.experiments import _two_sided_binomial_p, paired_comparison
from engine.prediction.combined_pick import POSITIONS, combine_position
from engine.prediction.lstm_signal import (
    EPOCHS,
    LEARNING_RATE,
    SEED,
    WINDOW as LSTM_WINDOW,
    predict_next,
    train_model,
)
from engine.prediction.seven_pick import build_straight_combos, pick_seven
from engine.prediction.stats import compute_position_stats
from engine.sources.draw_loader import load_draws

EXPECTED_COVERAGE = 0.343


def verify_combined(
    root_dir: Path,
    lottery: str = "fc3d",
    window: int = 100,
    trials: int = 20,
    epochs: int = EPOCHS,
    seed: int = SEED,
) -> Dict:
    draws = load_draws(root_dir, lottery)
    if len(draws) < window + trials + LSTM_WINDOW:
        raise ValueError("快照期数不足以支撑该试验窗口")
    first_trial = len(draws) - trials
    train_digits = [tuple(d.digits) for d in draws[:first_trial]]
    model, train_report = train_model(
        train_digits, window=LSTM_WINDOW, epochs=epochs, learning_rate=LEARNING_RATE, seed=seed
    )

    rng = random.Random(seed)
    hits = {"combined": 0, "frequency": 0, "random": 0}
    hit_lists: Dict[str, list] = {"combined": [], "frequency": [], "random": []}
    for i in range(first_trial, len(draws)):
        hist = draws[:i]
        actual_digits = draws[i].digits
        actual = "".join(str(d) for d in actual_digits)

        stats = compute_position_stats(hist, window=window)
        probs = predict_next(
            model, [tuple(d.digits) for d in hist], window=LSTM_WINDOW
        )
        combined_picks: Dict[str, Dict[str, list]] = {}
        for pos_idx, pos in enumerate(POSITIONS):
            freq_norm = {r["digit"]: r["freq"] / window for r in stats[pos]}
            combined_picks[pos] = combine_position(freq_norm, probs[pos_idx])
        combined_hit = actual in set(build_straight_combos(combined_picks))
        hit_lists["combined"].append(combined_hit)
        if combined_hit:
            hits["combined"] += 1

        freq_picks = pick_seven(hist, window=window)
        freq_hit = actual in set(build_straight_combos(freq_picks))
        hit_lists["frequency"].append(freq_hit)
        if freq_hit:
            hits["frequency"] += 1

        random_picks: Dict[str, Dict[str, list]] = {}
        for pos in POSITIONS:
            excluded = sorted(rng.sample(range(10), 3))
            random_picks[pos] = {
                "excluded": excluded,
                "kept": sorted(set(range(10)) - set(excluded)),
            }
        random_hit = actual in set(build_straight_combos(random_picks))
        hit_lists["random"].append(random_hit)
        if random_hit:
            hits["random"] += 1

    result = {
        "lottery": lottery,
        "window": window,
        "trials": trials,
        "first_trial_issue": draws[first_trial].issue,
        "last_trial_issue": draws[-1].issue,
        "lstm_train_draws": len(train_digits),
        "lstm_val_position_accuracy": train_report["val_position_accuracy"],
        "expected_coverage": EXPECTED_COVERAGE,
    }
    for name in ("combined", "frequency", "random"):
        result[f"{name}_hits"] = hits[name]
        result[f"{name}_hit_rate"] = round(hits[name] / trials, 4)
        result[f"{name}_binomial_p"] = round(
            _two_sided_binomial_p(hits[name], trials, EXPECTED_COVERAGE), 4
        )
    result["paired"] = {
        "combined_vs_frequency": paired_comparison(
            hit_lists["combined"], hit_lists["frequency"]
        ),
        "combined_vs_random": paired_comparison(
            hit_lists["combined"], hit_lists["random"]
        ),
        "frequency_vs_random": paired_comparison(
            hit_lists["frequency"], hit_lists["random"]
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="滚动验证结合选号（冻结 LSTM，零前视）")
    parser.add_argument("--lottery", choices=["pl3", "fc3d"], default="fc3d")
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--root", type=str, default=".")
    args = parser.parse_args()

    r = verify_combined(
        Path(args.root),
        lottery=args.lottery,
        window=args.window,
        trials=args.trials,
        epochs=args.epochs,
        seed=args.seed,
    )
    print(f"彩种 {r['lottery']}，LSTM 训练 {r['lstm_train_draws']} 期，验证集每位准确率 {r['lstm_val_position_accuracy']:.1%}")
    print(f"滚动检验 {r['trials']} 期（{r['first_trial_issue']}–{r['last_trial_issue']}），理论覆盖 34.3%")
    for name, label in (("combined", "结合组"), ("frequency", "纯频率组"), ("random", "随机组")):
        print(f"{label}：命中 {r[f'{name}_hits']}/{r['trials']} = {r[f'{name}_hit_rate']:.1%}，二项检验 p={r[f'{name}_binomial_p']}")
    for key, label in (
        ("combined_vs_frequency", "逐期配对（结合 vs 纯频率）"),
        ("combined_vs_random", "逐期配对（结合 vs 随机）"),
        ("frequency_vs_random", "逐期配对（纯频率 vs 随机）"),
    ):
        p = r["paired"][key]
        print(
            f"{label}：都中 {p['both_hit']} 期，仅前者中 {p['a_only']} 期，"
            f"仅后者中 {p['b_only']} 期，都不中 {p['neither']} 期；McNemar 精确检验 p={p['mcnemar_p']}"
        )
    print("结论：样本仅 20 期，只看方向；三组无显著差异即结合没有可验证的增量信息。")


if __name__ == "__main__":
    main()

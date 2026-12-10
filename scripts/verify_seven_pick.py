"""滚动验证七选杀号：零前视回测，检验“按频率排除”是否优于随机排除。

方法（严格按时间顺序，零前视）：
- 对每一期 i（从第 window 期之后开始），只用 i 之前的 window 期数据
  按频率排除每位最低的 3 个数字，生成 343 注，检验第 i 期实际开奖
  是否在其中；
- 对照组：同一期、每位随机排除 3 个数字（固定种子），同样生成 343 注，
  检验覆盖情况。两组覆盖注数相同，唯一差别是“按频率”还是“随机”；
- 逐位统计：实际开奖数字落在排除集里的比例，理论值 3/10 = 30%。
  若冷号下一期真的更难出现，该比例应显著低于 30%；
- 用仓库已有的精确双侧二项检验，对比实测命中率与理论值 34.3%。

结论判定：若频率组命中率与 34.3% 及随机组均无显著差异，则频率排除
没有增量信息——排除哪 3 个只决定是哪 343 注，不改变中奖概率。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List

from engine.backtest.experiments import _two_sided_binomial_p, paired_comparison
from engine.prediction.seven_pick import (
    POSITIONS,
    build_straight_combos,
    pick_seven,
)
from engine.sources.draw_loader import load_draws

EXPECTED_COVERAGE = 0.343
EXPECTED_EXCLUDED_HIT_RATE = 0.30


def verify_seven_pick(
    root_dir: Path, lottery: str = "fc3d", window: int = 100, seed: int = 20261210
) -> Dict:
    draws = load_draws(root_dir, lottery)
    if len(draws) <= window:
        raise ValueError(f"快照只有 {len(draws)} 期，不足窗口 {window} 期")

    rng = random.Random(seed)
    trials = 0
    hits = 0
    control_hits = 0
    freq_hit_list: List[bool] = []
    control_hit_list: List[bool] = []
    excluded_hit = {pos: 0 for pos in POSITIONS}

    for i in range(window, len(draws)):
        hist = draws[:i]
        actual_digits = draws[i].digits
        actual = "".join(str(d) for d in actual_digits)

        picks = pick_seven(hist, window=window)
        combos = set(build_straight_combos(picks))
        trials += 1
        freq_hit = actual in combos
        freq_hit_list.append(freq_hit)
        if freq_hit:
            hits += 1
        for pos, idx in (("百位", 0), ("十位", 1), ("个位", 2)):
            if actual_digits[idx] in picks[pos]["excluded"]:
                excluded_hit[pos] += 1

        # 对照组：每位随机排除 3 个，同样 343 注
        control_picks = {}
        for pos in POSITIONS:
            excluded = sorted(rng.sample(range(10), 3))
            control_picks[pos] = {
                "excluded": excluded,
                "kept": sorted(set(range(10)) - set(excluded)),
            }
        control_hit = actual in set(build_straight_combos(control_picks))
        control_hit_list.append(control_hit)
        if control_hit:
            control_hits += 1

    hit_rate = hits / trials
    control_rate = control_hits / trials
    return {
        "lottery": lottery,
        "window": window,
        "trials": trials,
        "first_trial_issue": draws[window].issue,
        "last_trial_issue": draws[-1].issue,
        "hits": hits,
        "hit_rate": round(hit_rate, 4),
        "expected_coverage": EXPECTED_COVERAGE,
        "expected_hits": round(trials * EXPECTED_COVERAGE, 1),
        "binomial_p_vs_expected": round(
            _two_sided_binomial_p(hits, trials, EXPECTED_COVERAGE), 4
        ),
        "control_hits": control_hits,
        "control_hit_rate": round(control_rate, 4),
        "control_binomial_p_vs_expected": round(
            _two_sided_binomial_p(control_hits, trials, EXPECTED_COVERAGE), 4
        ),
        "paired_freq_vs_random": paired_comparison(freq_hit_list, control_hit_list),
        "excluded_hit_rate": {
            pos: round(excluded_hit[pos] / trials, 4) for pos in POSITIONS
        },
        "excluded_hit_expected": EXPECTED_EXCLUDED_HIT_RATE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="滚动验证七选杀号（零前视，含随机排除对照组）")
    parser.add_argument("--lottery", choices=["pl3", "fc3d"], default="fc3d")
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--root", type=str, default=".")
    args = parser.parse_args()

    r = verify_seven_pick(Path(args.root), lottery=args.lottery, window=args.window, seed=args.seed)
    print(f"彩种 {r['lottery']}，窗口 {r['window']} 期，滚动检验 {r['trials']} 期（{r['first_trial_issue']}–{r['last_trial_issue']}）")
    print(f"频率排除组：命中 {r['hits']}/{r['trials']} = {r['hit_rate']:.1%}，理论期望 {r['expected_hits']} 次，二项检验 p={r['binomial_p_vs_expected']}")
    print(f"随机排除组：命中 {r['control_hits']}/{r['trials']} = {r['control_hit_rate']:.1%}，二项检验 p={r['control_binomial_p_vs_expected']}")
    paired = r["paired_freq_vs_random"]
    print(
        f"逐期配对（频率 vs 随机）：都中 {paired['both_hit']} 期，仅频率中 {paired['a_only']} 期，"
        f"仅随机中 {paired['b_only']} 期，都不中 {paired['neither']} 期；McNemar 精确检验 p={paired['mcnemar_p']}"
    )
    for pos in POSITIONS:
        print(f"{pos} 实际开奖数字落在排除集里：{r['excluded_hit_rate'][pos]:.1%}（理论 30%）")
    if r["binomial_p_vs_expected"] >= 0.05:
        print("结论：频率排除组命中率与理论 34.3% 无显著差异，频率排除没有可验证的增量信息。")
    else:
        print("结论：频率排除组命中率显著偏离理论值，需进一步核查。")


if __name__ == "__main__":
    main()

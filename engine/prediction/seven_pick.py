"""七选杀号：每位按近 N 期频率排除最低的 3 个数字，剩 7 个组直选单式。

规则（用户定，2026-12-10）：
- 每位（百位 / 十位 / 个位）都是 0-9 共 10 个数；
- 按近 ``window`` 期（默认 100 期）出现频率，每位排除最低的 3 个数字，
  频率并列时按数字从小到大取，口径确定、可复现；
- 每位剩 7 个数字，组合出直选单式 7 x 7 x 7 = 343 注。

数学口径（不随选号改变）：
- 直选单注中奖概率 0.1%，343 注覆盖 343/1000，中奖概率 34.3%；
- 成本 343 x 2 = 686 元，直选中奖奖金 1040 元，长期期望约 -329 元/期，
  返奖率 52%。历史频率对下一期没有任何预测作用，排除哪 3 个只决定
  是哪 343 注，不改变中奖概率。
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List

from engine.prediction.stats import compute_position_stats
from engine.sources.draw_loader import DrawRecord, load_draws

POSITIONS = ("百位", "十位", "个位")
DIGITS = list(range(10))
EXCLUDE_PER_POSITION = 3
PRICE_PER_BET_RMB = 2
STRAIGHT_PRIZE_RMB = 1040
TOTAL_STRAIGHT_COMBOS = 1000


def pick_seven(draws: List[DrawRecord], window: int = 100) -> Dict[str, Dict[str, List[int]]]:
    """按近 window 期频率，每位排除最低的 3 个数字，返回每位排除/保留。

    返回 ``{位名: {"excluded": [...], "kept": [...]}}``，两组均按数字升序。
    """
    stats = compute_position_stats(draws, window=window)
    result: Dict[str, Dict[str, List[int]]] = {}
    for pos in POSITIONS:
        rows = stats[pos]
        # 频率升序、数字升序：频率并列时确定性地取较小的数字。
        ranked = sorted(rows, key=lambda r: (r["freq"], r["digit"]))
        excluded = sorted(r["digit"] for r in ranked[:EXCLUDE_PER_POSITION])
        kept = sorted(set(DIGITS) - set(excluded))
        assert len(kept) == len(DIGITS) - EXCLUDE_PER_POSITION
        result[pos] = {"excluded": excluded, "kept": kept}
    return result


def build_straight_combos(picks: Dict[str, Dict[str, List[int]]]) -> List[str]:
    """百 x 十 x 个保留数字的全部直选单式，343 注，按字典序。"""
    combos = [
        f"{b}{t}{g}"
        for b, t, g in itertools.product(
            picks["百位"]["kept"], picks["十位"]["kept"], picks["个位"]["kept"]
        )
    ]
    assert len(combos) == len(set(combos)) == 7 ** 3
    return combos


def build_picks(root_dir: Path, lottery: str = "pl3", window: int = 100) -> Dict:
    """基于最新快照生成七选杀号全套结果（不写盘）。"""
    draws = load_draws(root_dir, lottery)
    if len(draws) < window:
        raise ValueError(f"快照只有 {len(draws)} 期，不足窗口 {window} 期")
    latest = draws[-1]
    picks = pick_seven(draws, window=window)
    combos = build_straight_combos(picks)
    cost = len(combos) * PRICE_PER_BET_RMB
    return {
        "lottery": lottery,
        "rule": "seven_pick_lowest_freq",
        "window": window,
        "total_draws": len(draws),
        "based_on_issue": latest.issue,
        "based_on_date": latest.draw_date,
        "based_on_digits": list(latest.digits),
        "picks": picks,
        "combo_count": len(combos),
        "cost_rmb": cost,
        "coverage": round(len(combos) / TOTAL_STRAIGHT_COMBOS, 4),
        "straight_prize_rmb": STRAIGHT_PRIZE_RMB,
        "expected_value_rmb": round(
            len(combos) / TOTAL_STRAIGHT_COMBOS * STRAIGHT_PRIZE_RMB - cost, 2
        ),
        "combos": combos,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="七选杀号：每位按近 N 期频率排除最低 3 个，剩 7 个组直选单式")
    parser.add_argument("--lottery", choices=["pl3", "fc3d"], default="pl3")
    parser.add_argument("--window", type=int, default=100, help="统计窗口期数，默认 100")
    parser.add_argument("--root", type=str, default=".", help="项目根目录，默认当前目录")
    parser.add_argument("--out", type=str, default="", help="输出 JSON 路径，默认 data/<彩种>/seven_pick_<期号>.json")
    parser.add_argument("--with-combos", action="store_true", help="同时输出 343 注清单（默认只输出数据，不生成清单）")
    args = parser.parse_args()

    root_dir = Path(args.root)
    result = build_picks(root_dir, lottery=args.lottery, window=args.window)

    out_path = (
        Path(args.out)
        if args.out
        else root_dir / "data" / args.lottery / f"seven_pick_{result['based_on_issue']}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 默认只输出数据：JSON 不含 combos，不写 TXT 清单。
    output = result if args.with_combos else {k: v for k, v in result.items() if k != "combos"}
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.with_combos:
        txt_path = out_path.with_suffix(".txt")
        txt_path.write_text("\n".join(result["combos"]) + "\n", encoding="utf-8")

    for pos in POSITIONS:
        print(
            f"{pos} 排除 {result['picks'][pos]['excluded']}，保留 {result['picks'][pos]['kept']}"
        )
    print(f"直选单式 {result['combo_count']} 注，成本 {result['cost_rmb']} 元，覆盖 {result['coverage']:.1%}")
    print(f"基于 {result['based_on_issue']} 期（{result['based_on_date']}，开奖 {result['based_on_digits']}），窗口 {result['window']} 期")
    print(f"JSON: {out_path}")
    if args.with_combos:
        print(f"TXT: {txt_path}")
    else:
        print("清单未生成（默认只输出数据）")


if __name__ == "__main__":
    main()

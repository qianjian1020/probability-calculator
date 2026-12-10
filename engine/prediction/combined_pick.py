"""结合选号：频率信号 + LSTM 分位信号，各占一半权重。

规则（用户定，2026-12-10）：
- 每位（百位 / 十位 / 个位）0-9 共 10 个数，排除 3 个、保留 7 个，
  组直选单式 7×7×7=343 注；
- 排除依据是两路信号的等权合成：近 window 期出现频率（频率/窗口，
  0–1）与 LSTM 预测的下一期分位概率（0–1），得分 = 0.5×频率 + 0.5×LSTM
  概率；每位排除得分最低的 3 个数字，得分并列按数字从小到大取。
- LSTM 信号来自 engine/prediction/lstm_signal.py（KittenCN 282 星项目
  sd 配置的 PyTorch 同构复现），以 JSON 文件传入，不在这里训练。

数学口径（不随选号改变）：直选单注 0.1%，343 注覆盖 34.3%，成本 686 元，
长期期望约 -329 元/期。两路信号都没有可验证的预测作用（见
scripts/verify_combined_pick.py），合成只决定是哪 343 注。
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List

from engine.prediction.seven_pick import (
    POSITIONS,
    PRICE_PER_BET_RMB,
    STRAIGHT_PRIZE_RMB,
    TOTAL_STRAIGHT_COMBOS,
)
from engine.prediction.stats import compute_position_stats
from engine.sources.draw_loader import load_draws

DEFAULT_WEIGHT = 0.5  # 频率信号权重；LSTM 信号权重为 1 - weight


def combine_position(
    freq_norm: Dict[int, float], lstm_probs: List[float], weight: float = DEFAULT_WEIGHT
) -> Dict[str, object]:
    """合成一路分位信号：返回排除/保留与每位数字的合成得分。"""
    if len(lstm_probs) != 10:
        raise ValueError("LSTM 分位概率应为 10 个数字的分布")
    scores = {
        d: round(weight * freq_norm.get(d, 0.0) + (1.0 - weight) * lstm_probs[d], 4)
        for d in range(10)
    }
    ranked = sorted(scores.items(), key=lambda kv: (kv[1], kv[0]))
    excluded = sorted(d for d, _ in ranked[:3])
    kept = sorted(set(range(10)) - set(excluded))
    return {"excluded": excluded, "kept": kept, "scores": scores}


def build_combined_picks(
    root_dir: Path,
    lottery: str = "fc3d",
    window: int = 100,
    lstm_probs_path: Path | None = None,
    weight: float = DEFAULT_WEIGHT,
) -> Dict:
    """基于最新快照 + LSTM 概率文件生成结合选号全套结果（不写盘）。"""
    draws = load_draws(root_dir, lottery)
    if len(draws) < window:
        raise ValueError(f"快照只有 {len(draws)} 期，不足窗口 {window} 期")
    if lstm_probs_path is None:
        lstm_probs_path = (
            root_dir / "data" / lottery / f"lstm_probs_{draws[-1].issue}.json"
        )
    payload = json.loads(lstm_probs_path.read_text(encoding="utf-8"))
    if payload.get("based_on_issue") != draws[-1].issue:
        raise ValueError(
            f"LSTM 概率基于 {payload.get('based_on_issue')} 期，与最新快照 "
            f"{draws[-1].issue} 期不一致，请先重新训练"
        )
    probs = payload["probs"]
    stats = compute_position_stats(draws, window=window)
    latest = draws[-1]

    picks: Dict[str, Dict[str, List[int]]] = {}
    scores: Dict[str, Dict[int, float]] = {}
    for pos_idx, pos in enumerate(POSITIONS):
        freq_norm = {r["digit"]: r["freq"] / window for r in stats[pos]}
        combined = combine_position(freq_norm, probs[pos_idx], weight=weight)
        picks[pos] = {"excluded": combined["excluded"], "kept": combined["kept"]}
        scores[pos] = combined["scores"]

    combos = [
        f"{b}{t}{g}"
        for b, t, g in itertools.product(
            picks["百位"]["kept"], picks["十位"]["kept"], picks["个位"]["kept"]
        )
    ]
    cost = len(combos) * PRICE_PER_BET_RMB
    return {
        "lottery": lottery,
        "rule": "combined_freq_lstm",
        "weight_freq": weight,
        "weight_lstm": round(1.0 - weight, 4),
        "window": window,
        "total_draws": len(draws),
        "based_on_issue": latest.issue,
        "based_on_date": latest.draw_date,
        "based_on_digits": list(latest.digits),
        "lstm_probs_path": str(lstm_probs_path),
        "lstm_probs": probs,
        "picks": picks,
        "scores": scores,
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
    parser = argparse.ArgumentParser(description="结合选号：频率 + LSTM 分位信号等权合成，每位排除 3 个")
    parser.add_argument("--lottery", choices=["pl3", "fc3d"], default="fc3d")
    parser.add_argument("--window", type=int, default=100, help="频率统计窗口期数，默认 100")
    parser.add_argument("--weight", type=float, default=DEFAULT_WEIGHT, help="频率信号权重，默认 0.5")
    parser.add_argument("--lstm-probs", type=str, default="", help="LSTM 概率 JSON 路径，默认 data/<彩种>/lstm_probs_<最新期号>.json")
    parser.add_argument("--root", type=str, default=".", help="项目根目录，默认当前目录")
    parser.add_argument("--out", type=str, default="", help="输出 JSON 路径，默认 data/<彩种>/combined_pick_<期号>.json")
    parser.add_argument("--with-combos", action="store_true", help="同时输出 343 注清单（默认只输出数据，不生成清单）")
    args = parser.parse_args()

    root_dir = Path(args.root)
    result = build_combined_picks(
        root_dir,
        lottery=args.lottery,
        window=args.window,
        lstm_probs_path=Path(args.lstm_probs) if args.lstm_probs else None,
        weight=args.weight,
    )

    out_path = (
        Path(args.out)
        if args.out
        else root_dir / "data" / args.lottery / f"combined_pick_{result['based_on_issue']}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    print(f"基于 {result['based_on_issue']} 期（{result['based_on_date']}，开奖 {result['based_on_digits']}），频率窗口 {result['window']} 期，权重 频率:{result['weight_freq']}/LSTM:{result['weight_lstm']}")
    print(f"JSON: {out_path}")
    print("清单未生成（默认只输出数据）" if not args.with_combos else f"TXT: {txt_path}")


if __name__ == "__main__":
    main()

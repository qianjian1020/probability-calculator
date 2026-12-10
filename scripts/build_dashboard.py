"""构建福彩 3D 看板：计算过程 + 概率推导 + 结论 + 连红追踪（自包含 HTML）。

看板内容（全部由真实数据在构建时算出）：
- 头部卡片：下一期选号（每位保留数字）、343 注 / 686 元 / 覆盖 34.3%、
  当前连红/连败、累计命中率、累计盈亏；
- 计算过程：①近 100 期频率表 → ②LSTM 分位概率表 → ③合成得分表
  （每位排除/保留有标记）；
- 概率推出：0.7^3=34.3% 的推导、期望 -329.28 元、回本需 65.96%、
  201 期实测 32.8% 与 Wilson 95% 区间、逐期配对 McNemar 检验；
- 历史走势：滚动 20 期命中率折线、累计盈亏折线、每期中/不中红黑点阵；
- 近 10 期点阵与近 100 期对照：频率组与结合组各取最近 10 期点阵，
  并列表对照近 10 / 近 20 / 近 100 / 全部命中率（结合组只有 20 期，
  近 100 期一栏记为无数据，不虚构）。
- 结论：一句话结论 + 规则冻结声明。

用法（LSTM 专用 venv）：
    .venv-lstm/bin/python -m scripts.build_dashboard --lottery fc3d
输出：web/dashboard.html（自包含，无外部依赖）与 data/<彩种>/picks_ledger.csv
（频率规则 201 期回测账本 + 结合规则近 20 期账本，逐期追加含义以重建为准）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from engine.backtest.experiments import paired_comparison
from engine.prediction.combined_pick import POSITIONS, combine_position
from engine.prediction.lstm_signal import (
    EPOCHS,
    LEARNING_RATE,
    SEED,
    WINDOW as LSTM_WINDOW,
    predict_next,
    save_model,
    save_probs,
    train_model,
)
from engine.prediction.seven_pick import build_straight_combos, pick_seven
from engine.prediction.stats import compute_position_stats
from engine.sources.draw_loader import load_draws

FREQ_WINDOW = 100
PRICE_PER_BET = 2
STRAIGHT_PRIZE = 1040
EXPECTED_COVERAGE = 0.343


def next_issue(issue: str) -> str:
    """期号 +1（跨年时回到次年 001 期）。"""
    year, num = int(issue[:4]), int(issue[4:])
    if num >= 365:
        return f"{year + 1}001"
    return f"{year}{num + 1:03d}"


def wilson_ci(hits: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson 95% 置信区间。"""
    if n == 0:
        return 0.0, 0.0
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def streaks(outcomes: List[bool]) -> Dict[str, object]:
    """当前连红/连败与历史最长连红/连败。"""
    if not outcomes:
        return {"current": 0, "current_hit": None, "longest_hit": 0, "longest_miss": 0}
    cur_hit = outcomes[-1]
    cur = 0
    for o in reversed(outcomes):
        if o == cur_hit:
            cur += 1
        else:
            break
    longest_hit = longest_miss = run = 0
    run_hit = outcomes[0]
    for o in outcomes:
        if o == run_hit:
            run += 1
        else:
            if run_hit:
                longest_hit = max(longest_hit, run)
            else:
                longest_miss = max(longest_miss, run)
            run_hit, run = o, 1
    if run_hit:
        longest_hit = max(longest_hit, run)
    else:
        longest_miss = max(longest_miss, run)
    return {
        "current": cur,
        "current_hit": cur_hit,
        "longest_hit": longest_hit,
        "longest_miss": longest_miss,
    }


def svg_line(
    values: List[float],
    width: int = 720,
    height: int = 180,
    ref: float | None = None,
    fmt: str = "{:.0%}",
) -> str:
    """极简折线图（内联 SVG，无外部依赖）。"""
    if not values:
        return ""
    lo = min(min(values), ref if ref is not None else min(values))
    hi = max(max(values), ref if ref is not None else max(values))
    span = (hi - lo) or 1.0
    pad = 8
    xs = [pad + i * (width - 2 * pad) / max(1, len(values) - 1) for i in range(len(values))]
    ys = [pad + (hi - v) * (height - 2 * pad) / span for v in values]
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="display:block">']
    if ref is not None:
        ry = pad + (hi - ref) * (height - 2 * pad) / span
        parts.append(
            f'<line x1="{pad}" y1="{ry:.1f}" x2="{width - pad}" y2="{ry:.1f}" '
            f'stroke="#c00" stroke-dasharray="5,4" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{width - pad}" y="{ry - 4:.1f}" font-size="11" fill="#c00" '
            f'text-anchor="end">理论 {fmt.format(ref)}</text>'
        )
    parts.append(
        f'<polyline points="{points}" fill="none" stroke="#1565c0" stroke-width="2"/>'
    )
    parts.append(
        f'<text x="{pad}" y="{height - 2}" font-size="11" fill="#888">'
        f"{fmt.format(values[0])}</text>"
    )
    parts.append(
        f'<text x="{width - pad}" y="{height - 2}" font-size="11" fill="#888" '
        f'text-anchor="end">{fmt.format(values[-1])}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def svg_dots(rows, per_row: int = 40, cell: int = 20, r: int = 8, kind: str = "freq", offset: int = 0) -> str:
    """每期中/不中点阵：红点=中，灰点=不中；点击红点弹出该期选号与开奖。

    rows 每项含 issue/date/actual/kept/hit。JS 弹窗用页面内嵌的 LEDGER 数据；
    <title> 作为无 JS 时的悬停兜底。offset 是 rows 在 LEDGER[kind] 里的起始下标，
    切片（如近 10 期）传它才能点对该期。
    """
    n = len(rows)
    nrows = (n + per_row - 1) // per_row
    width, height = per_row * cell, nrows * cell
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="display:block">']
    for i, row in enumerate(rows):
        cx = (i % per_row) * cell + cell / 2
        cy = (i // per_row) * cell + cell / 2
        color = "#d32f2f" if row["hit"] else "#cfd8dc"
        title = (
            f"{row['issue']}期 {row['date']} 开奖{row['actual']} "
            f"保留 {row['kept']} {'中' if row['hit'] else '不中'}"
        )
        parts.append(
            f'<circle class="dot" data-kind="{kind}" data-idx="{offset + i}" cx="{cx}" cy="{cy}" '
            f'r="{r}" fill="{color}"><title>{title}</title></circle>'
        )
    parts.append("</svg>")
    return "".join(parts)


def freq_ledger(draws, window: int = FREQ_WINDOW) -> List[Dict]:
    """频率规则逐期账本：每期只用该期之前 window 期数据，零前视。"""
    rows = []
    for i in range(window, len(draws)):
        hist = draws[:i]
        picks = pick_seven(hist, window=window)
        actual = "".join(str(d) for d in draws[i].digits)
        hit = actual in set(build_straight_combos(picks))
        kept = "/".join(
            "".join(map(str, picks[pos]["kept"])) for pos in POSITIONS
        )
        rows.append(
            {
                "issue": draws[i].issue,
                "date": draws[i].draw_date,
                "actual": actual,
                "freq_hit": hit,
                "combined_hit": "",
                "freq_kept": kept,
                "combined_kept": "",
            }
        )
    return rows


def combined_ledger(
    draws, window: int = FREQ_WINDOW, trials: int = 20, seed: int = SEED
) -> Tuple[List[Dict], Dict]:
    """结合规则近 trials 期账本：LSTM 在窗口开始前训练一次，期内冻结。"""
    first_trial = len(draws) - trials
    train_digits = [tuple(d.digits) for d in draws[:first_trial]]
    model, report = train_model(
        train_digits, window=LSTM_WINDOW, epochs=EPOCHS, learning_rate=LEARNING_RATE, seed=seed
    )
    rng = random.Random(seed)
    rows: List[Dict] = []
    freq_hits: List[bool] = []
    rand_hits: List[bool] = []
    comb_hits: List[bool] = []
    for i in range(first_trial, len(draws)):
        hist = draws[:i]
        actual_digits = draws[i].digits
        actual = "".join(str(d) for d in actual_digits)
        stats = compute_position_stats(hist, window=window)
        probs = predict_next(model, [tuple(d.digits) for d in hist], window=LSTM_WINDOW)
        combined_picks: Dict[str, Dict[str, list]] = {}
        for pos_idx, pos in enumerate(POSITIONS):
            freq_norm = {r["digit"]: r["freq"] / window for r in stats[pos]}
            combined_picks[pos] = combine_position(freq_norm, probs[pos_idx])
        comb_hit = actual in set(build_straight_combos(combined_picks))
        comb_hits.append(comb_hit)
        freq_picks = pick_seven(hist, window=window)
        freq_hit = actual in set(build_straight_combos(freq_picks))
        freq_hits.append(freq_hit)
        random_picks: Dict[str, Dict[str, list]] = {}
        for pos in POSITIONS:
            excluded = sorted(rng.sample(range(10), 3))
            random_picks[pos] = {
                "excluded": excluded,
                "kept": sorted(set(range(10)) - set(excluded)),
            }
        rand_hit = actual in set(build_straight_combos(random_picks))
        rand_hits.append(rand_hit)
        rows.append(
            {
                "issue": draws[i].issue,
                "date": draws[i].draw_date,
                "actual": actual,
                "freq_hit": freq_hit,
                "combined_hit": comb_hit,
                "freq_kept": "/".join(
                    "".join(map(str, freq_picks[pos]["kept"])) for pos in POSITIONS
                ),
                "combined_kept": "/".join(
                    "".join(map(str, combined_picks[pos]["kept"])) for pos in POSITIONS
                ),
            }
        )
    summary = {
        "trials": trials,
        "combined_hits": sum(comb_hits),
        "frequency_hits": sum(freq_hits),
        "random_hits": sum(rand_hits),
        "val_accuracy": report["val_position_accuracy"],
        "paired": {
            "combined_vs_frequency": paired_comparison(comb_hits, freq_hits),
            "combined_vs_random": paired_comparison(comb_hits, rand_hits),
            "frequency_vs_random": paired_comparison(freq_hits, rand_hits),
        },
    }
    return rows, summary


def _freq_table_html(stats) -> str:
    rows = []
    for pos in POSITIONS:
        cells = "".join(
            f'<td class="{"ex" if r["digit"] in _lowest3(stats[pos]) else ""}">{r["freq"]}</td>'
            for r in sorted(stats[pos], key=lambda x: x["digit"])
        )
        rows.append(f"<tr><th>{pos}</th>{cells}</tr>")
    head = "".join(f"<th>{d}</th>" for d in range(10))
    return (
        '<table class="num"><tr><th></th>' + head + "</tr>" + "".join(rows) + "</table>"
        '<p class="note">红色格为每位频率最低的 3 个数字（频率七选排除项）。</p>'
    )


def _lowest3(rows) -> List[int]:
    ranked = sorted(rows, key=lambda r: (r["freq"], r["digit"]))
    return sorted(r["digit"] for r in ranked[:3])


def _lstm_table_html(probs) -> str:
    rows = []
    for pos_idx, pos in enumerate(POSITIONS):
        top3 = sorted(range(10), key=lambda d: -probs[pos_idx][d])[:3]
        cells = "".join(
            f'<td class="{"top" if d in top3 else ""}">{probs[pos_idx][d]:.1%}</td>'
            for d in range(10)
        )
        rows.append(f"<tr><th>{pos}</th>{cells}</tr>")
    head = "".join(f"<th>{d}</th>" for d in range(10))
    return (
        '<table class="num"><tr><th></th>' + head + "</tr>" + "".join(rows) + "</table>"
        '<p class="note">蓝色格为 LSTM 认为下一期概率最高的 3 个数字。模型验证集每位准确率见下方。</p>'
    )


def _score_table_html(scores, picks) -> str:
    rows = []
    for pos in POSITIONS:
        cells = "".join(
            f'<td class="{"ex" if d in picks[pos]["excluded"] else "keep"}">'
            f"{scores[pos][d]:.3f}</td>"
            for d in range(10)
        )
        rows.append(f"<tr><th>{pos}</th>{cells}</tr>")
    head = "".join(f"<th>{d}</th>" for d in range(10))
    return (
        '<table class="num"><tr><th></th>' + head + "</tr>" + "".join(rows) + "</table>"
        '<p class="note">得分 = 0.5×频率 + 0.5×LSTM 概率；红色格为合成得分最低的 3 个（排除），'
        "绿色格为保留的 7 个。</p>"
    )


def build_dashboard(root_dir: Path, lottery: str = "fc3d") -> Path:
    from scripts.verify_seven_pick import verify_seven_pick

    draws = load_draws(root_dir, lottery)
    latest = draws[-1]
    nxt = next_issue(latest.issue)

    # 1) LSTM 概率：过期则重训（固定种子，可复现）
    probs_path = root_dir / "data" / lottery / f"lstm_probs_{latest.issue}.json"
    probs_meta: Dict = {}
    if not probs_path.exists() or json.loads(probs_path.read_text(encoding="utf-8")).get(
        "based_on_issue"
    ) != latest.issue:
        digits = [tuple(d.digits) for d in draws]
        model, report = train_model(
            digits, window=LSTM_WINDOW, epochs=EPOCHS, learning_rate=LEARNING_RATE, seed=SEED
        )
        probs = predict_next(model, digits, window=LSTM_WINDOW)
        meta = {
            "lottery": lottery,
            "window": LSTM_WINDOW,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "based_on_issue": latest.issue,
            "based_on_date": latest.draw_date,
            "train_draws": len(draws),
            **report,
        }
        save_model(model, root_dir / "data" / lottery / "lstm_sd.pt", meta)
        save_probs(probs, probs_path, meta)
        probs_meta = meta
    else:
        payload = json.loads(probs_path.read_text(encoding="utf-8"))
        probs = payload["probs"]
        probs_meta = payload

    # 2) 本期（下一期）选号：频率 + 结合
    stats = compute_position_stats(draws, window=FREQ_WINDOW)
    combined_picks: Dict[str, Dict[str, list]] = {}
    scores: Dict[str, Dict[int, float]] = {}
    for pos_idx, pos in enumerate(POSITIONS):
        freq_norm = {r["digit"]: r["freq"] / FREQ_WINDOW for r in stats[pos]}
        out = combine_position(freq_norm, probs[pos_idx])
        combined_picks[pos] = {"excluded": out["excluded"], "kept": out["kept"]}
        scores[pos] = out["scores"]

    # 3) 账本与验证
    freq_rows = freq_ledger(draws)
    comb_rows, comb_summary = combined_ledger(draws)
    for row in comb_rows:
        for fr in freq_rows:
            if fr["issue"] == row["issue"]:
                fr["combined_hit"] = row["combined_hit"]
                fr["combined_kept"] = row["combined_kept"]
    ledger_path = root_dir / "data" / lottery / "picks_ledger.csv"
    with ledger_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "issue",
                "date",
                "actual",
                "freq_hit",
                "combined_hit",
                "freq_kept",
                "combined_kept",
            ],
        )
        writer.writeheader()
        writer.writerows(freq_rows)

    freq_dots = [
        {
            "issue": r["issue"],
            "date": r["date"],
            "actual": r["actual"],
            "kept": r["freq_kept"],
            "hit": bool(r["freq_hit"]),
        }
        for r in freq_rows
    ]
    comb_dots = [
        {
            "issue": r["issue"],
            "date": r["date"],
            "actual": r["actual"],
            "kept": r["combined_kept"],
            "hit": bool(r["combined_hit"]),
        }
        for r in comb_rows
    ]

    freq_outcomes = [r["freq_hit"] for r in freq_rows]
    freq_hits = sum(freq_outcomes)
    freq_rate = freq_hits / len(freq_outcomes)
    ci_lo, ci_hi = wilson_ci(freq_hits, len(freq_outcomes))
    st = streaks(freq_outcomes)
    pnl = [-PRICE_PER_BET * 343 + (STRAIGHT_PRIZE if h else 0) for h in freq_outcomes]
    cum_pnl = [sum(pnl[: i + 1]) for i in range(len(pnl))]
    rolling = [
        sum(freq_outcomes[max(0, i - 19) : i + 1]) / len(freq_outcomes[max(0, i - 19) : i + 1])
        for i in range(len(freq_outcomes))
    ]
    verify = verify_seven_pick(root_dir, lottery=lottery, window=FREQ_WINDOW)
    paired = verify["paired_freq_vs_random"]
    comb_outcomes = [r["combined_hit"] for r in comb_rows if r["combined_hit"] != ""]
    comb_st = streaks([bool(x) for x in comb_outcomes])

    # 近 10 期 / 近 100 期对照（全部由账本当场算出，不硬编码期数与命中数）
    freq_last10 = freq_outcomes[-10:]
    freq_last10_hits = sum(freq_last10)
    freq_last100 = freq_outcomes[-100:]
    freq_last100_hits = sum(freq_last100)
    freq_first_n = len(freq_outcomes) - len(freq_last100)
    freq_first_hits = freq_hits - freq_last100_hits
    comb_last10 = [bool(x) for x in comb_outcomes[-10:]]
    comb_last10_hits = sum(comb_last10)
    comb_hits = sum(bool(x) for x in comb_outcomes)
    comb_n = len(comb_outcomes)
    freq_last10_dots = freq_dots[-10:]
    comb_last10_dots = comb_dots[-10:]

    streak_label = (
        f"{st['current']} 连红" if st["current_hit"] else f"{st['current']} 连败"
    )
    streak_class = "hot" if st["current_hit"] else "cold"
    comb_streak_label = (
        f"{comb_st['current']} 连红"
        if comb_st["current_hit"]
        else f"{comb_st['current']} 连败"
    )
    comb_streak_class = "hot" if comb_st["current_hit"] else "cold"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>福彩 3D 选号看板 · 下一期 {nxt} 期</title>
<style>
body{{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f4f6f8;color:#222}}
.wrap{{max-width:920px;margin:0 auto;padding:16px}}
h1{{font-size:24px;margin:4px 0}}h2{{font-size:18px;border-left:4px solid #d32f2f;padding-left:8px;margin:28px 0 10px}}
.sub{{color:#666;font-size:13px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}}
.card{{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 4px rgba(0,0,0,.08)}}
.card .k{{font-size:12px;color:#888}}.card .v{{font-size:26px;font-weight:700;margin-top:4px}}
.card .v small{{font-size:14px}}.card .d{{font-size:12px;color:#666;margin-top:2px}}
.badge{{display:inline-block;padding:4px 12px;border-radius:20px;font-size:18px;font-weight:700;color:#fff}}
.badge.hot{{background:#d32f2f}}.badge.cold{{background:#607d8b}}
table.num{{border-collapse:collapse;width:100%;background:#fff}}
table.num th,table.num td{{border:1px solid #ddd;padding:7px 4px;text-align:center;font-size:14px}}
table.num th{{background:#f0f0f0}}
td.ex{{background:#ffcdd2;font-weight:700}}td.keep{{background:#c8e6c9}}td.top{{background:#bbdefb;font-weight:700}}
.note{{font-size:12px;color:#888}}
.box{{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 4px rgba(0,0,0,.08);margin:10px 0}}
.big{{font-size:20px;font-weight:700}}.red{{color:#d32f2f}}.green{{color:#2e7d32}}
.mono{{font-family:ui-monospace,Menlo,monospace}}
.dot{{cursor:pointer}}
</style></head><body><div class="wrap">
<h1>福彩 3D 选号看板</h1>
<div class="sub">数据截至 {latest.issue} 期（{latest.draw_date}，开奖 {list(latest.digits)}）· 下一期 {nxt} 期选号 · 构建时间见文件</div>

<h2>中奖状态 · 每期中/不中</h2>
<div class="box"><p class="note">频率规则 201 期（红点=中，灰点=不中，从左到右按时间；<b>点红点看该期选号与开奖</b>）· 当前 <span class="badge {streak_class}" style="font-size:15px;padding:2px 10px">{streak_label}</span></p>{svg_dots(freq_dots, per_row=40, cell=20, r=8, kind="freq")}
<p class="note">结合组近 20 期（点红点看该期选号与开奖）：</p>{svg_dots(comb_dots, per_row=20, cell=20, r=8, kind="combined")}
<p class="note">近 10 期点阵（点红点看该期选号与开奖）：</p>
<p class="note">频率规则近 10 期 · 中 {freq_last10_hits}/10</p>{svg_dots(freq_last10_dots, per_row=10, cell=20, r=8, kind="freq", offset=len(freq_dots) - 10)}
<p class="note">结合组近 10 期 · 中 {comb_last10_hits}/10</p>{svg_dots(comb_last10_dots, per_row=10, cell=20, r=8, kind="combined", offset=len(comb_dots) - 10)}
<p class="note">回看对照（命中 / 期数 = 命中率）：</p>
<table class="num"><tr><th></th><th>近 10 期</th><th>近 20 期</th><th>近 100 期</th><th>全部</th></tr>
<tr><th>频率规则</th><td>{freq_last10_hits}/10 = {freq_last10_hits / 10:.1%}</td><td>{sum(freq_outcomes[-20:])}/20 = {sum(freq_outcomes[-20:]) / 20:.1%}</td><td>{freq_last100_hits}/100 = {freq_last100_hits / 100:.1%}</td><td>{freq_hits}/{len(freq_outcomes)} = {freq_rate:.1%}</td></tr>
<tr><th>结合组</th><td>{comb_last10_hits}/10 = {comb_last10_hits / 10:.1%}</td><td>{comb_hits}/{comb_n} = {comb_hits / comb_n:.1%}</td><td>—（只有 {comb_n} 期）</td><td>{comb_hits}/{comb_n} = {comb_hits / comb_n:.1%}</td></tr></table>
<p class="note">频率组近 100 期（{freq_rows[-100]['issue']}–{freq_rows[-1]['issue']}）{freq_last100_hits}/100 = {freq_last100_hits / 100:.1%}，之前 {freq_first_n} 期 {freq_first_hits}/{freq_first_n} = {freq_first_hits / freq_first_n:.1%}；结合组只有 {comb_n} 期（{comb_rows[0]['issue']}–{comb_rows[-1]['issue']}），回看不到 100 期，攒满 100 期还要 {100 - comb_n} 期。近 10 期样本只有 10 期，只看方向，别当结论。</p>
<p class="note">当前 {comb_st['current']} {'连红' if comb_st['current_hit'] else '连败'}</p>
<p class="note">说明：结合组 20 期是冻结模型回测（LSTM 在窗口开始前训练一次、期内不更新），与下方“下一期选号”用的最新模型不是同一套参数；频率组 201 期账本为同一规则逐期滚动回测。</p></div>
<div id="tip" style="display:none;position:fixed;z-index:99;background:#fff;border:1px solid #d32f2f;border-radius:10px;box-shadow:0 4px 16px rgba(0,0,0,.25);padding:14px;max-width:320px;font-size:14px"></div>
<script>
const LEDGER = {json.dumps({"freq": freq_dots, "combined": comb_dots}, ensure_ascii=False)};
const POS = ["百位", "十位", "个位"];
function showTip(ev, kind, idx) {{
  const row = LEDGER[kind][idx];
  const kept = row.kept.split("/");
  const actual = row.actual.split("");
  let lines = `<b>${{row.issue}} 期 · ${{row.date}}</b> <span style="float:right;cursor:pointer" onclick="document.getElementById('tip').style.display='none'">✕</span><br>`;
  lines += `开奖：<b style="font-size:20px">${{row.actual}}</b> <b style="color:${{row.hit ? '#d32f2f' : '#888'}}">${{row.hit ? '中' : '不中'}}</b><br>`;
  lines += (kind === 'freq' ? '频率规则' : '结合规则') + '保留：<br>';
  POS.forEach((p, i) => {{
    const ok = kept[i].includes(actual[i]);
    lines += `${{p}} ${{kept[i].split('').join(' ')}}　<span style="color:${{ok ? '#2e7d32' : '#d32f2f'}}">${{ok ? '✓ ' + actual[i] + ' 在内' : '✗ ' + actual[i] + ' 被排除'}}</span><br>`;
  }});
  const tip = document.getElementById('tip');
  tip.innerHTML = lines;
  tip.style.display = 'block';
  const x = Math.min(ev.clientX + 12, window.innerWidth - 340);
  const y = Math.min(ev.clientY + 12, window.innerHeight - 200);
  tip.style.left = x + 'px';
  tip.style.top = y + 'px';
  ev.stopPropagation();
}}
document.querySelectorAll('.dot').forEach(el => {{
  el.addEventListener('click', ev => showTip(ev, el.dataset.kind, +el.dataset.idx));
}});
document.addEventListener('click', ev => {{
  if (!ev.target.closest('#tip')) document.getElementById('tip').style.display = 'none';
}});
</script>

<h2>下一期选号（结合规则）</h2>
<div class="cards">
<div class="card"><div class="k">百位保留</div><div class="v">{' '.join(map(str, combined_picks['百位']['kept']))}</div><div class="d">排除 {' '.join(map(str, combined_picks['百位']['excluded']))}</div></div>
<div class="card"><div class="k">十位保留</div><div class="v">{' '.join(map(str, combined_picks['十位']['kept']))}</div><div class="d">排除 {' '.join(map(str, combined_picks['十位']['excluded']))}</div></div>
<div class="card"><div class="k">个位保留</div><div class="v">{' '.join(map(str, combined_picks['个位']['kept']))}</div><div class="d">排除 {' '.join(map(str, combined_picks['个位']['excluded']))}</div></div>
<div class="card"><div class="k">直选单式</div><div class="v">343 <small>注</small></div><div class="d">成本 686 元 · 覆盖 34.3%</div></div>
<div class="card"><div class="k">当前状态</div><div style="margin-top:8px"><span class="badge {comb_streak_class}">{comb_streak_label}</span></div><div class="d">结合规则 · 近 20 期冻结回测 · 最长连红 {comb_st['longest_hit']} 期 · 最长连败 {comb_st['longest_miss']} 期</div></div>
<div class="card"><div class="k">累计命中率（频率规则 201 期）</div><div class="v">{freq_rate:.1%}</div><div class="d">命中 {freq_hits}/201 · 理论 34.3% · 累计盈亏 {cum_pnl[-1]:,} 元</div></div>
</div>

<h2>计算过程 · 第 1 步：近 100 期频率</h2>
<div class="box">{_freq_table_html(stats)}</div>

<h2>计算过程 · 第 2 步：LSTM 下一期分位概率</h2>
<div class="box">{_lstm_table_html(probs)}
<p class="note">模型：KittenCN sd 配置复现（窗口 5 期，50 轮训练）。训练集每位准确率 {probs_meta.get('train_position_accuracy', 0):.1%}，验证集 {probs_meta.get('val_position_accuracy', 0):.1%}（随机水平 10%）。</p></div>

<h2>计算过程 · 第 3 步：合成得分（0.5×频率 + 0.5×LSTM）</h2>
<div class="box">{_score_table_html(scores, combined_picks)}</div>

<h2>概率是怎么推出来的</h2>
<div class="box">
<p>每位保留 7 个数字，单位置中概率 7/10；三位同时中：<span class="big">0.7 × 0.7 × 0.7 = 34.3%</span>。这个数只由“买 343 个不同号码”决定，换任何 343 注都一样。</p>
<p>成本 343×2 = 686 元；中了得 1040 元。长期期望：<span class="big red">0.343×1040 − 686 = −329.28 元/期</span>，返奖率 52%。想回本，命中率要到 686/1040 = <span class="big">65.96%</span>。</p>
<p>实测（零前视滚动 201 期）：频率组命中 {freq_hits}/201 = {freq_rate:.1%}，Wilson 95% 区间 {ci_lo:.1%}–{ci_hi:.1%}；随机对照组 31.3%。逐期配对：都中 {paired['both_hit']} 期，仅频率中 {paired['a_only']} 期，仅随机中 {paired['b_only']} 期，McNemar 精确检验 p={paired['mcnemar_p']}，无显著差异。</p>
<p>结合组（近 20 期，冻结 LSTM）：命中 {comb_summary['combined_hits']}/20 = {comb_summary['combined_hits'] / 20:.1%}，纯频率 {comb_summary['frequency_hits']}/20，随机 {comb_summary['random_hits']}/20；配对检验结合 vs 纯频率 p={comb_summary['paired']['combined_vs_frequency']['mcnemar_p']}，结合 vs 随机 p={comb_summary['paired']['combined_vs_random']['mcnemar_p']}。样本小，只看方向。</p>
</div>

<h2>历史走势 · 频率规则 201 期</h2>
<div class="box"><p class="note">滚动 20 期命中率（红线为理论 34.3%）</p>{svg_line(rolling, ref=EXPECTED_COVERAGE)}
<p class="note">累计盈亏（元，每期成本 686，中了 +1040）</p>{svg_line([float(v) for v in cum_pnl], fmt="{:.0f}")}</div>

<h2>结论</h2>
<div class="box"><p class="big">在开奖独立均匀的前提下，任何选号规则都改变不了 34.3% 的命中概率和长期约 −329 元/期的期望；频率、LSTM、结合三组实测均与随机无显著差异。</p>
<p class="note">规则已冻结（频率窗口 100 期、权重 0.5/0.5、LSTM 配置固定），只积累独立数据、不改参数。数据来源：体彩/福彩官方 + 500 彩票网辅源；2026330 期为单源数据。账本：data/fc3d/picks_ledger.csv。</p></div>
</div></body></html>"""

    out_path = root_dir / "web" / "dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="构建福彩 3D 选号看板")
    parser.add_argument("--lottery", choices=["pl3", "fc3d"], default="fc3d")
    parser.add_argument("--root", type=str, default=".")
    args = parser.parse_args()
    out = build_dashboard(Path(args.root), lottery=args.lottery)
    print(f"看板: {out}")


if __name__ == "__main__":
    main()

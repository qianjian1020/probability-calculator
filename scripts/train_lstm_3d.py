"""训练 LSTM 分位模型（KittenCN sd 配置同构复现），输出下一期分位概率。

用法（在 digit3-engine 根目录，用 LSTM 专用 venv）：
    .venv-lstm/bin/python -m scripts.train_lstm_3d --lottery fc3d
输出：
    data/<彩种>/lstm_sd.pt                 模型权重 + 训练元数据
    data/<彩种>/lstm_probs_<期号>.json      下一期每位数字概率（3×10）
训练只用 --upto-issue（含）之前的开奖，默认用全部快照。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.prediction.lstm_signal import (
    EPOCHS,
    LEARNING_RATE,
    SEED,
    WINDOW,
    load_model,
    predict_next,
    save_model,
    save_probs,
    train_model,
)
from engine.sources.draw_loader import load_draws


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 LSTM 分位模型并输出下一期分位概率")
    parser.add_argument("--lottery", choices=["pl3", "fc3d"], default="fc3d")
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--upto-issue", type=str, default="", help="只用该期号（含）之前的开奖训练")
    parser.add_argument("--root", type=str, default=".")
    args = parser.parse_args()

    root_dir = Path(args.root)
    draws = load_draws(root_dir, args.lottery)
    if args.upto_issue:
        draws = [d for d in draws if d.issue <= args.upto_issue]
    if len(draws) < args.window + 10:
        raise ValueError(f"训练数据只有 {len(draws)} 期，不足")
    digits = [tuple(d.digits) for d in draws]
    latest = draws[-1]

    model, report = train_model(
        digits, window=args.window, epochs=args.epochs, learning_rate=args.lr, seed=args.seed
    )
    probs = predict_next(model, digits, window=args.window)

    model_path = root_dir / "data" / args.lottery / "lstm_sd.pt"
    probs_path = root_dir / "data" / args.lottery / f"lstm_probs_{latest.issue}.json"
    meta = {
        "lottery": args.lottery,
        "window": args.window,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "seed": args.seed,
        "based_on_issue": latest.issue,
        "based_on_date": latest.draw_date,
        "train_draws": len(draws),
        **report,
    }
    save_model(model, model_path, meta)
    save_probs(probs, probs_path, meta)

    print(f"训练 {len(draws)} 期（截至 {latest.issue}），训练集每位准确率 {report['train_position_accuracy']:.1%}，验证集 {report['val_position_accuracy']:.1%}（随机水平约 10%）")
    for pos, name in enumerate(("百位", "十位", "个位")):
        top3 = sorted(range(10), key=lambda d: -probs[pos][d])[:3]
        print(f"{name} LSTM 概率最高 3 个：{[(d, probs[pos][d]) for d in top3]}")
    print(f"模型: {model_path}")
    print(f"概率: {probs_path}")


if __name__ == "__main__":
    main()

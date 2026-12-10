"""LSTM 分位信号：KittenCN/predict_Lottery_ticket 同构复现（PyTorch CPU 版）。

架构与 282 星项目 KittenCN/predict_Lottery_ticket 的福彩 3D 配置（sd）一致：
输入最近 5 期、每期 3 位数字；Embedding(10→32)；每位独立 LSTM(64)；
全局 LSTM(32)；Dropout(0.2)；每位 Dense(10)+Softmax，输出下一期每位
数字的概率分布（3×10）。

与原项目不同之处（假设，已记录）：
1. 原项目用 TensorFlow 2.15.1 + Python 3.11（conda python311）；本机只有
   Python 3.12，故用 PyTorch CPU 同构复现其 sd 配置，未直接运行原项目代码。
2. 原项目 predict_next_draw 对三位做贪心去重（已选数字概率置 -1），
   会导致 144、155 这类带重复数字的结果永远预测不出来；福彩 3D 允许
   重复数字，这里不做跨位去重，直接取每位 softmax。
3. 训练数据用 digit3-engine 已核验的快照（data/<彩种>/draws.csv），
   不用原项目的数据抓取（datachart.500.com）。

输出只是“模型认为的下一期分位分布”，不是真实概率：开奖独立均匀，
模型在 300 期量级的数据上学不到可验证的预测信号，见
scripts/verify_combined_pick.py 的滚动检验。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# 与 KittenCN sd 配置一致的默认值
WINDOW = 5
NUM_CLASSES = 10
SEQUENCE_LEN = 3
EMBEDDING_DIM = 32
HIDDEN_UNITS = (64, 32)
DROPOUT = 0.2
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 4e-4
SEED = 20261210


class KittenCN3D(nn.Module):
    """Embedding → 每位 LSTM(64) → 全局 LSTM(32) → 每位 Softmax(10)。"""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_units: Tuple[int, int] = HIDDEN_UNITS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_classes, embedding_dim)
        self.per_ball_lstm = nn.LSTM(embedding_dim, hidden_units[0], batch_first=True)
        self.global_lstm = nn.LSTM(hidden_units[0], hidden_units[1], batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_units[1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, window, 3) 数字 id；返回 (batch, 3, 10) log 概率。"""
        emb = self.embedding(x)  # (B, W, 3, E)
        per_ball = emb.permute(0, 2, 1, 3)  # (B, 3, W, E)
        batch, pos, win, emb_dim = per_ball.shape
        flat = per_ball.reshape(batch * pos, win, emb_dim)
        _, (hidden, _) = self.per_ball_lstm(flat)
        encoded = hidden.squeeze(0).reshape(batch, pos, -1)  # (B, 3, 64)
        out, _ = self.global_lstm(encoded)  # (B, 3, 32)
        out = self.dropout(out)
        logits = self.fc(out)  # (B, 3, 10)
        return torch.log_softmax(logits, dim=-1)


def build_sequences(
    draws: List[Tuple[int, int, int]], window: int = WINDOW
) -> Tuple[torch.Tensor, torch.Tensor]:
    """由开奖序列构造训练样本：X 为连续 window 期，y 为下一期。"""
    xs, ys = [], []
    for i in range(window, len(draws)):
        xs.append(draws[i - window : i])
        ys.append(draws[i])
    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
    )


def train_model(
    draws: List[Tuple[int, int, int]],
    window: int = WINDOW,
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    val_fraction: float = 0.1,
) -> Tuple[KittenCN3D, Dict[str, float]]:
    """在给定开奖序列上训练，返回模型与训练/验证每位准确率（期望约 10%）。"""
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    x, y = build_sequences(draws, window=window)
    n = len(x)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator)
    n_val = max(1, int(n * val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    model = KittenCN3D()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.NLLLoss()
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_train))
        for start in range(0, len(x_train), batch_size):
            batch_idx = order[start : start + batch_size]
            optimizer.zero_grad()
            log_probs = model(x_train[batch_idx])  # (B, 3, 10)
            loss = loss_fn(
                log_probs.reshape(-1, NUM_CLASSES), y_train[batch_idx].reshape(-1)
            )
            loss.backward()
            optimizer.step()

    def _position_accuracy(x_part: torch.Tensor, y_part: torch.Tensor) -> float:
        model.eval()
        with torch.no_grad():
            pred = model(x_part).argmax(dim=-1)
        return float((pred == y_part).float().mean().item())

    return model, {
        "train_position_accuracy": round(_position_accuracy(x_train, y_train), 4),
        "val_position_accuracy": round(_position_accuracy(x_val, y_val), 4),
        "train_sequences": int(len(x_train)),
        "val_sequences": int(len(x_val)),
    }


def predict_next(
    model: KittenCN3D, recent_draws: List[Tuple[int, int, int]], window: int = WINDOW
) -> List[List[float]]:
    """用最近 window 期预测下一期：返回每位 10 个数字的概率（3×10）。"""
    if len(recent_draws) < window:
        raise ValueError(f"需要至少 {window} 期数据，当前只有 {len(recent_draws)} 期")
    model.eval()
    x = torch.tensor([recent_draws[-window:]], dtype=torch.long)
    with torch.no_grad():
        log_probs = model(x)
    probs = torch.exp(log_probs).squeeze(0).tolist()
    return [[round(float(p), 4) for p in row] for row in probs]


def save_model(model: KittenCN3D, path: Path, meta: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_model(path: Path) -> Tuple[KittenCN3D, Dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = KittenCN3D()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint.get("meta", {})


def save_probs(probs: List[List[float]], path: Path, meta: Optional[Dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"probs": probs, **(meta or {})}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

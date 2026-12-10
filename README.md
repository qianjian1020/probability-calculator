# Digit3 Engine（排列3 / 福彩3D 概率统计、五大玩法推荐与可审计回测系统）

面向**体彩排列3**与**福彩3D**的概率统计、五大玩法推荐生成、全维度缩水工作台、多窗口滚动回测与可审计复盘系统。工程骨架与实验纪律迁移自 [Sporttery Engine](https://github.com/wlrwx/football-engine)，支持 GitHub Actions 每日自动同步、锁盘结算并发布静态工作台到 GitHub Pages。

> **免责声明**：本项目仅用于概率统计研究、彩民圈术语标准化与系统开发验证，**不构成任何购彩建议，不承诺任何命中率或收益**。排列3与福彩3D均为独立随机事件，长期数学期望为负。

## 核心能力覆盖（v0.3）

- **五大玩法完整纳入**：`直选（定位精选）`、`和值（主走廊组六精选，3D 另附官方 14 档和数单注口径）`、`胆拖（排3不定位2胆全拖 / 3D同步附定位胆拖）`、`组三（对子精选）`、`组六（10选5半包复式）`，均独立控在 20 元预算上限内并明确提示择一参考。
- **全维度缩水筛选工作台**：支持**直选单式 / 组选去重切换**、和值（主走廊 12–16 / 杀极端区）、跨度（3–7）、形态（组六/组三/豹子）、胆码/杀号、大小比、单双比、质合比（圈内口径 `12357` 质）、边中比（`89012` 边）、012 路结构、排除定位拖拉机（16注）与组选顺子（48注）、按权重截断至 20 元预算内、一键复制号码及派奖加奖试算。
- **多窗口滚动回测与 SVG 盈亏曲线**：严格按时间顺序（Zero Look-Ahead）支持近 10 / 30 / 100 期逐日滚动推演，内置零依赖 SVG 累计盈亏对比曲线（五大玩法 vs 随机理论期望）。
- **精确二项检验与冻结实验**：使用基于 `math.lgamma` 的精确双侧二项检验替代正态近似，并在 `EXP-01` 中强制校验前后半段独立窗口方向一致性。

- **七选杀号（`engine/prediction/seven_pick.py`）**：每位按近 100 期出现频率排除最低的 3 个数字（频率并列按数字从小到大取），剩 7 个组直选单式 7×7×7=343 注，成本 686 元，覆盖 34.3%。运行 `python3 -m engine.prediction.seven_pick --lottery fc3d`，默认只输出数据（每位排除/保留、注数、成本、覆盖率）到 `data/<彩种>/seven_pick_<期号>.json`，不生成注单清单；加 `--with-combos` 才同时输出 343 注清单。口径说明：历史频率对下一期无预测作用，排除哪 3 个只决定是哪 343 注，不改变中奖概率与长期期望（约 -329 元/期）。滚动验证见 `scripts/verify_seven_pick.py`：福彩 3D 近 201 期实测命中 32.8%，随机排除对照组 31.3%，均与理论 34.3% 无显著差异；逐期配对 McNemar 精确检验 p=0.826（都中 23 期，仅频率中 43 期，仅随机中 40 期）。

- **结合选号：频率 + LSTM（`engine/prediction/combined_pick.py` + `lstm_signal.py`）**：把 282 星项目 KittenCN/predict_Lottery_ticket 的福彩 3D 配置（窗口 5 期、Embedding 32、每位 LSTM 64、全局 LSTM 32、Dropout 0.2、每位 Softmax 10 类）用 PyTorch CPU 同构复现，输出下一期每位数字概率；与近 100 期频率等权合成（得分 = 0.5×频率 + 0.5×LSTM 概率），每位排除得分最低的 3 个。跑法：`.venv-lstm/bin/python -m scripts.train_lstm_3d --lottery fc3d`（训练并输出分位概率），再 `python3 -m engine.prediction.combined_pick --lottery fc3d`（默认只输出数据）。依赖见 `requirements-lstm.txt`，环境为 `.venv-lstm`。注意两点：①原项目用 TensorFlow 2.15.1 + Python 3.11，本机只有 Python 3.12，故用 PyTorch 复现，未直接跑原项目代码；②原项目 `predict_next_draw` 对三位贪心去重，会导致 144、155 这类带重复数字的结果永远预测不出来，这里不做跨位去重。验证见 `scripts/verify_combined_pick.py`（冻结 LSTM 滚动 20 期）：结合组 35.0%、纯频率组 30.0%、随机组 50.0%，均与理论 34.3% 无显著差异；逐期配对 McNemar 检验：结合 vs 纯频率 p=1.0，结合 vs 随机 p=0.549，纯频率 vs 随机 p=0.289；LSTM 验证集每位准确率 7.4%（随机水平 10%），结合没有可验证的增量信息。
- **选号看板（`scripts/build_dashboard.py` → `web/dashboard.html`）**：自包含 HTML（无外部依赖），分五块：①头部卡片（下一期每位保留数字、343 注/686 元/34.3%、当前连红/连败、累计命中率与累计盈亏）；②计算过程（近 100 期频率表 → LSTM 分位概率表 → 合成得分表，排除/保留有标记）；③概率推出（0.7³=34.3%、期望 −329.28 元/期、回本需 65.96%、201 期实测与 Wilson 区间、逐期配对 McNemar 检验）；④历史走势（滚动 20 期命中率折线、累计盈亏折线、每期中/不中红黑点阵）；⑤结论。账本在 `data/fc3d/picks_ledger.csv`（频率规则 201 期 + 结合规则近 20 期逐期回测，含当前与最长连红/连败）。构建：`.venv-lstm/bin/python -m scripts.build_dashboard --lottery fc3d`。每日约 21:40 定时任务 `fc3d-dashboard-daily` 同步当晚开奖后重建看板并推送下一期选号。
- **双源交叉核验与真实锁盘闭环结算**：
  - `engine/sources/fetcher.py` 集成排列3官方（`webapi.sporttery.cn`）、福彩3D官方（`www.cwl.gov.cn`）与 500 彩票网历史表格辅源，支持双源交叉核验、跨年期号推算、补采升序原子落盘与演示数据一键替换。
  - `engine/review/ledger.py` 支持对开奖前生成的 SHA-256 锁盘快照执行真实核验与幂等结算，并按自然月主力参考策略驱动真实月度止损与连黑熔断监控。

## 标准 GitHub 项目结构

```text
digit3-engine/
├── .github/workflows/      # ci.yml（Ruff + 单测 + 自检）+ daily-forecast.yml（同步 + 结算 + Pages发布）+ pages.yml
├── config/                 # lotteries.json / strategy.json / experiments.json
├── data/                   # pl3/ 与 fc3d/ 物理隔离的 draws.csv、snapshots/、ledger.csv
├── docs/                   # UI_DESIGN.md / EXPERIMENT_REGISTRY.md / DATA_SCHEMA.md / BACKTEST_REVIEW.md / RULES_REFERENCE.md
├── engine/
│   ├── sources/            # draw_loader.py（隔离加载与跨年期号）+ fetcher.py（双源抓取与交叉核验）
│   ├── prediction/         # morphology.py（全维度切号与组选去重）+ stats.py + recommender.py（五大玩法生成）
│   ├── strategy/           # play_templates.py（圈内手法速算）+ budget_guard.py（月度止损与连黑熔断）
│   ├── backtest/           # walk_forward.py（多窗口滚动回测与曲线）+ experiments.py（精确二项冻结实验）
│   ├── integrity/          # lock_chain.py（SHA-256防篡改锁盘）
│   ├── review/             # ledger.py（真实锁盘结算 + 固定基线对照 + 月度风控统计）
│   ├── main.py / selfcheck.py / build_site.py
├── scripts/                # sync_draws.py（排3 / 福彩3D 历史补采与每日双源同步）
├── tests/                  # test_engine.py（Python标准库unittest回归测试）
├── web/                    # index.html（4标签静态工作台）+ data/latest.json
├── pyproject.toml / requirements.txt / LICENSE / .gitignore
```

## 快速开始

```bash
# 1. 运行全量单元测试（Python 3.9+ 零外部依赖）
python3 -m unittest discover -s tests -v

# 2. （可选，联网环境）双源同步最新官方开奖数据并替换演示快照
python3 -m scripts.sync_draws --lottery all --mode backfill --pages 10 --replace-demo

# 3. 运行真实锁盘结算、基线影子结算、多窗口滚动回测并构建静态站数据
python3 -m engine.main --lottery all

# 4. 运行隔离性、预算锁、账本口径与锁盘哈希完整性自检
python3 -m engine.selfcheck --fail-on-critical

# 5. 本地预览静态页面
python3 -m http.server 8080 --directory web
```

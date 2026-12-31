# A股多因子科学选股

一个**可自我验证**的 A 股多因子选股工具：每个交易日自动抓全市场数据，
清洗 → 因子打分 → 排名，再对靠前的候选做**深度校验**（基本面 / 技术面 / 雷区），
输出带信号徽章的 Top 组合报告；每日快照归档，积累历史后**自动回测自身因子有效性**。

- 数据源：腾讯批量行情/日 K + 东财 datacenter 接口（无需 token；push2 已被 IP 级限流，2026-12-28 起不再依赖）
- 部署：GitHub Actions 每日定时
- 可选：AI 白话解读（任意 OpenAI 兼容接口）、飞书群推送
- 仅供研究参考，**不构成投资建议**

---

## 特色

**三环流水线**

1. **好公司**：清洗股票池（剔除 ST/退市/次新/停牌/流动性差/亏损股/当日涨停/资不抵债/量比过热追高），
   按 价值、质量（ROE/净利同比/负债率）、动量（12-1 中期动量剔近月反转）、
   低波（防御）四类因子打分（2.5σ 去极值 + 秩正态化 + 市值/行业双重中性化），
   换手率只做可交易性硬约束（20 日均换手 0.5%~15% + 日成交额 ≥5000 万，剔除
   暴涨暴跌票），综合分排名后按 0-100 相对强度分展示。
2. **深度校验**：对综合分靠前的候选逐只核验——
   - 基本面：ROE 连续达标、经营现金流/净利、毛利率、负债率、营收/净利同比
   - 技术面：均线排列、20 日线、量能、筹码分布估算（获利盘/成本均线）、近一年价格分位
   - 雷区：商誉/净资产、存贷双高、应收高、大股东质押
   - 每只给出**信号徽章 + 规则建议**（优选 / 等买点 / 观望 / 回避·雷区），并附建议买入价与止损参考
3. **自我检验**：每日快照归档后自动回测（RankIC / 分位收益差 / 组合超额），诚实展示这套因子当前到底有没有效，而不是拍胸脯承诺收益。回测做了**可交易性处理**（涨跌停当天不记买卖）、**真 point-in-time 财务对齐**（按披露日 `notice_date ≤ 快照日` 取数，晚于快照日自动回溯上一期；覆盖/回溯比例写进回测结果），以及**组合硬约束**（单行业 ≤20%、单票 ≤3%，超出留现金）。

**基准**：默认**中证500（000905）**（`BENCHMARK=csi_all` 切中证全指，`BENCHMARK=300500` 切沪深300/中证500 各半）；组合超额 = 约束后等权组合收益 − 指数收益。指数缺失的日期回退打分池等权并计数，不静默换口径。

**对照基准（固定披露）**：主基准之外，报告/网页/飞书同时给出同一组合相对 **沪深300 / 中证1000 / 中证全指** 的超额（`backtest.json` 的 `cmp_excess`），三档不随行情挑选。读法：打赢沪深300才算跑赢机构标准；输给中证1000说明超额只是小盘 beta（本榜单多为中小盘）；中证全指是原口径，可与历史报告对比。换主基准时这三行照旧，避免"挑基准"刷超额。

**数据可信度（2026-12 v6）**：财务字段带披露日期并做 as-of 回溯；两融余额（沪深交易所官方接口）与股东户数变化已入池但**默认 0 权重**——只积累统计样本，验证有效后再加权重，不给回测掺水分；报告头实时显示四类因子的**实测方差占比 vs 设计目标**，因子跑偏会红条提示。`data/static/fin_hist.csv`（PIT 财务面板，约 4.6MB）是 NAS 本地缓存、不进仓库，缺失时回测退回旧口径并在报告红条告警。

**组合层（2026-12 P2）**：回测多了两样东西——真实**成本分档**（佣金万1含最低 5 元/笔 + 过户 0.001% + 经手 0.00341% + 印花税 0.05% 仅卖出，再加 k·σ·√参与度 的冲击成本，按 `BT_AUM` 资金量逐票算）与**组合净值/回撤曲线**（20 日重叠持仓日频净值，与指数同图）。成本对资金量是 **U 形**：小资金被最低佣金吃（10 万 / 50 只 = 每只 2000 元 → 佣金 25bp/边、往返 58bp），大资金被冲击吃，1000 万左右最省；报告直接给资金量阶梯和容量上限（单票 ≤10%ADV）。旧的固定 15bp/边 对小资金高估 3 倍、对 5000 万以上低估。

**数据源兜底（2026-12 v7）**：东财对家用出口 IP 会**阵发限封**（实测全镜像 0.1s 连接重置，12-15 K 线覆盖掉到 20%、12-17/18 只有 65%，而 K 线缺失的票既躲过流动性硬约束、低波又只能记中性）。现在 K 线走**三源链**：东财（主，逐镜像各 1 次、单只 8s 上限）→ **baostock**（换手/成交额精确，~0.23s/只，整体预算 300s）→ **腾讯前复权日线**（快，只补 close → 波动率/动量/absr20）；源构成写进 `meta.kline` 并在报告红条披露。缺 K 线（`turnover20` 为空）的票**不再进打分池**（覆盖 ≥50% 时生效，全源熔断日不剔避免空池）；深检覆盖 <80% 用 baostock 逐只补缺，仍 <50% 则当日标 degraded、不入 paper 台账。`quality_hist.csv` 每天记 `kline_cov`，`paper/ledger.csv` 每批记 `kline_cov`。

**摆脱 push2（2026-12-28）**：东财 push2 系（clist/push2his）对家用出口 IP 变成「换 IP 只放 1 发」的长期封禁，2026-12-28 起主链路拆成 4 个不再碰 push2 的源：① 实时行情 = 腾讯 `qt.gtimg.cn` 批量（300 只/请求，全市场 19 请求 ~8s）；② 行业 + 流通股本 = 东财 datacenter `RPT_VALUEANALYSIS_DET`（按交易日全市场 12 页，BOARD_NAME 与 clist f100 一致）；③ 财务 = 本地 PIT 面板 `fin_hist.csv`（`RPT_LICO_FN_CPD` + `RPT_DMSK_FN_BALANCE`，20h 缓存）；④ 上市日 = `RPT_F10_ORG_BASICINFO`（只看近 400 天新股，1 页）。K 线源链改为 腾讯 newfqkline（含换手%/成交额，双域名轮换 + 0.25s/发节流 + WAF 熔断）→ 新浪日 K（换手=volume/流通股本）→ baostock（串行兜底）→ 东财 push2his（末位）。快照 `meta.source=eastmoney_mix`（`SNAPSHOT_SRC=eastmoney` 可回退旧 clist），K 线顺序用 `KLINE_SRC_ORDER` 覆盖；`ret_60` 改由 K 线收盘序列计算。基准指数改走腾讯并**只落已收盘日**（修掉了盘中午盘 bar 被永久落库的问题）。

**工程可信度（2026-12 P3）**：`requirements.lock` 逐项锁定依赖（实测 pandas 3.1.1 / numpy 2.5.4），`meta.provenance` 记录 python/库版本/git commit/配置指纹 + 输入的规范化 sha256，`scripts/verify_repro.py --day YYYYMMDD` 可事后验证"同一快照 → 同一榜单"（hash 已做跨平台/跨 dtype 归一，且对旧归档按旧口径自动兼容判定）；`quality.py` 每日在**清洗前**原始快照上出数据质量日报（缺失率 / 亏损股占比 / 停牌 / 复权跳变 / 字段中位数突变，异常进日志 + 报告红条）；`paper.py` 把每日榜单写入不可变台账 `data/paper/ledger.csv`，满 20 个交易日后自动结算到 `settle.csv`，长期统计**样本外**胜率与平均超额（t 值按批次算，不按股票算）。

**透明规则，不是荐股**：所有徽章与建议都来自写死的可查规则，可随时在代码里核对。

---

## 快速开始

需要 Python 3.10+：

```bash
cd ashare-quant
pip install -r requirements.lock   # 锁定版本（复现的前提）
pip install --no-deps .
python -m ashare_quant run        # 完整跑（含深度校验）
python -m ashare_quant top        # 只看今日 Top 表
python -m ashare_quant backtest   # 只看自我检验（含净值曲线/成本分档）
python -m ashare_quant paper      # 结算 paper 台账 + 打印样本外成绩
python scripts/verify_repro.py --day 20261211   # 校验归档榜单可复现
```

产出：`reports/report.md`（文字报告）、`reports/latest.json`（结构化结果）、
`docs/index.html`（网页版）、`data/history/*.csv`（每日快照，回测素材）、
`data/paper/ledger.csv` + `settle.csv`（样本外台账）、`data/static/quality_hist.csv`（质量基线）。

## 部署到 GitHub（每日自动 + 网页报告）

```bash
git init && git add . && git commit -m "init"
git branch -M main
git remote add origin https://github.com/你的用户名/ashare-quant.git
git push -u origin main
```

- **开 Pages**：Settings → Pages → Source 选 Deploy from a branch → `main` / `/docs`
- **手动跑一次**：Actions → `daily-a-share-quant` → Run workflow
- 之后每个工作日开盘后自动跑，节假日无行情自动跳过

### 可选开关（都可在仓库 Secrets/Variables 里配，不配就自动跳过）

| 功能 | 配置 |
|---|---|
| AI 白话解读 | Secrets 加 `AI_API_KEY`（可接任意 OpenAI 兼容服务），可选 `AI_BASE_URL` / `AI_MODEL` |
| 飞书群推送 | 群里加自定义机器人，Secrets 加 `FEISHU_WEBHOOK`，可选 `PAGE_URL`（消息里附报告链接）|
| 成本口径 | `BT_COST_MODE=tiered`（默认，真实分档）/ `fixed`（旧固定 15bp·单边）；`BT_AUM` 组合资金量，默认 10 万；`BT_COMMISSION_BP` 佣金，默认 1.0（万1；单笔<5万仍按 5 元最低佣金计，50 只需 ≥250 万才摆脱）；`BT_MIN_COMMISSION` 最低佣金，默认 5 元（免五券商设 0）|
| 数据质量 | `QUALITY_ENABLED=1`（默认开）；`QUALITY_ROW_TOL` 行数波动容忍、`QUALITY_MISS_JUMP_PP` 缺失率跃升阈值 |
| K 线源兜底 | `KLINE_FALLBACK=1`（默认，东财→baostock→腾讯）；`KLINE_CALL_DEADLINE=8` 单只东财上限(秒)；`KLINE_BS_BUDGET=1200` baostock 补抓预算(秒；实测 0.31s/只，全市场约 930s)；`KLINE_REQUIRED=1` 缺 K 线不进打分池、`KLINE_REQUIRED_MIN_COV=0.5` 覆盖低于此值不剔；`DEEP_MIN_RATIO=0.8` 深检不足此比例用 baostock 补缺、`DEEP_MIN_COV=0.5` 仍低于此比例标 degraded 不入台账 |
| paper 台账 | `PAPER_ENABLED=1`（默认开）；`PAPER_HORIZON` 结算持有期，默认 20 个交易日 |

选股参数（Top N、因子权重、清洗门槛、雷区阈值等）都支持环境变量覆盖，
默认值在 `src/ashare_quant/config.py`，改 GitHub Actions 的话编辑 `.github/workflows/daily.yml` 的 `env:` 段。

---

## 使用提醒

- 数据来自公开接口，偶有缺失/延迟；**9:30 开盘前快照无效**，定时任务请安排在开盘后
- 筹码分布是**估算**（基于换手率衰减，非精确数据），主力对倒/锁仓会失真，别当主力底牌
- 已知偏误：价值+质量因子天然对银行/白酒友好，银行板块的"高负债⚠"是结构性误报，需自行心里剔除
- 大股东质押检查依赖 akshare（`pip install akshare`），没装则自动跳过
- 自我检验需**积累约 60 个交易日**后才有统计意义
- 工具管不到交易纪律：分散、分批、止损靠你自己，报告里只提示单票仓位上限
- 所有"建议买入价/止损参考"均为技术面参考值，**不是买卖指令**

---

MIT License © 2026 · 仅供学习研究，投资有风险，入市需谨慎。

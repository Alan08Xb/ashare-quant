"""滚动回测 / 因子有效性检验。

这是工具自我验证的核心：分数越高，后续收益是否真越高，数据会自己说话。

2026-12 方法论修正（原实现的四个硬伤）：
1. **幸存者偏差**：前向收益原先从"当日清洗后的股票池"里 shift(-N) 取，被 ST/停牌/
   成交额不达标挤出去的票没有 fwd 收益（而"挤出去"与"之后下跌"高度相关），底部组
   被系统性删掉 → IC 偏高。现在前向收益一律从**全市场收盘价面板** panel_<day>.csv
   取（未清洗），池子只决定"当日打分横截面"，不决定收益能否观测。
2. **重叠窗口**：5/20 日 horizon 用日频快照算 IC，序列强自相关，ICIR 被高估约 √N 倍。
   现在同时给"全样本 IC（描述）"和"步长 n 的非重叠 IC + t 值（推断）"。
3. **多空 spread 对不能做空的用户无意义**：A股无法做空 Q1，且多空差里混着风格落差。
   现在主指标改为**多头组相对全市场等权基准的超额**（long-excess），多空差降为参考。
4. **成本假设偏乐观**：只扣一次 2×0.15%，没有换手估算。现在输出 Top 组换手率与
   多档成本（0/10/15/25/40 bp）下的超额，让成本敏感性可见。

2026-12-11 P0 修正：
5. **前视**：财务字段按 notice_date ≤ 快照日 as-of 匹配，晚于则回溯上一期，重算
   价值/质量因子（pit.apply_asof）；原先只统计不纠正。
6. **组合**：多头不再是"全池最高分五分之一"，而是行业上限 20% + 单票 3% 的真实
   组合（core.select_top + core.target_weights），不足 top_n 留现金。
7. **基准**：默认中证500 000905（benchmark.forward_returns；BENCHMARK=csi_all 可切回
   中证全指 000985），不再拿打分池等权当基准——清洗规则本身带来正偏，池等权会低估超额。

同时：回测用**当前权重从 f_* 重算 score**（存档里 f_* 列齐全），而不是读存档的死列——
权重一改，历史 score 就是旧口径的化石；重算后不同天的分数才可比。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .core import select_top, target_weights
from .factors import attribution_block, score_exposure, weight_fingerprint
from .history import load_history, load_panel, load_panel_extra
from . import benchmark
from . import pit

# 回测周期（单位：快照日，即历史快照序列上的位置差）
HORIZONS = (1, 5, 20, 60)

FACTORS = ("f_value", "f_quality", "f_momentum", "f_lowvol", "f_liquidity",
           "f_lowrisk", "f_margin", "f_holder")


def _limit_pct(codes: pd.Series, names: pd.Series | None) -> np.ndarray:
    """涨跌幅限制（%）：主板 10、ST 5、创业板/科创板 20、北交所 30。"""
    c = codes.astype(str)
    lim = np.where(c.str.startswith(("300", "301", "688", "689")), 20.0,
                   np.where(c.str.match(r"^(43|83|87|92)\d{4}$"), 30.0, 10.0))
    if names is not None:
        is_st = names.astype(str).str.upper().str.contains("ST", na=False).to_numpy()
        lim = np.where(is_st, 5.0, lim)
    return lim


def recompute_score(h: pd.DataFrame, cfg: Config) -> tuple[pd.Series, str]:
    """用当前权重从存档的 f_* 列重算综合分；列不全时回退存档 score。

    存档 score 是"当时那套权重"算的，权重改一次它就不能再和新的混算 IC。
    """
    exp = score_exposure(cfg)
    cols = [c for c in exp if c in h.columns and exp[c] > 0]
    if not cols:
        return pd.to_numeric(h.get("score"), errors="coerce"), "stored"
    total = sum(exp[c] for c in cols)
    s = pd.Series(0.0, index=h.index, dtype=float)
    for c in cols:
        s = s + (exp[c] / total) * pd.to_numeric(h[c], errors="coerce").fillna(0.0)
    return s, "recomputed"


def _panel_forward(h: pd.DataFrame, panel: pd.DataFrame,
                   cfg: Config | None = None,
                   extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """从价格面板取前向收益（修幸存者偏差），并扣除涨停/跌停不可成交的样本。

    面板是宽表 index=YYYYMMDD、columns=code。停牌日 panel 缺价格 → 先 ffill(20) 用
    停牌前最后收盘（估值连续），再 shift(-N) 取第 N 个快照日。

    可交易性（2026-12）：A股不能做空，涨停日买不进（一字板更甚）、跌停日卖不出，
    若按收盘价计入会系统性虚高多头组收益。extra（load_panel_extra，含 pct/name）存在
    且 cfg.bt_exclude_limit=True 时：买入日 pct ≥ 涨停幅度−tol → 该样本 fwd 置 NaN；
    卖出日（date+N）pct ≤ −(跌停幅度−tol) → 同样剔除。旧存档无 pct 列 → 自动跳过。
    """
    p = panel.copy()
    p.index = pd.to_datetime(p.index.astype(str), format="%Y%m%d", errors="coerce")
    p = p[~p.index.isna()].sort_index()
    p.columns = p.columns.astype(str).str.zfill(6)
    p = p.ffill(limit=20)
    # h 的日期列可能是字符串（测试直传）——统一按 %Y%m%d 解析（pandas 2.x 对 8 位
    # 整数串会误按纳秒纪元解析成 1970 年）
    from .history import _parse_date_col
    dates = _parse_date_col(pd.Series(h["date"].values)).dt.normalize()
    codes = h["code"].astype(str).str.zfill(6)
    mi = pd.MultiIndex.from_arrays([dates, codes])
    price_now = pd.to_numeric(h["price"], errors="coerce").to_numpy(dtype=float)

    # 涨停/跌停掩码（可选）：pct 宽表 + 每只的涨跌幅限制
    pct_wide = None
    lim = np.zeros(len(h), dtype=float)
    tol = 0.5
    if (cfg is not None and getattr(cfg, "bt_exclude_limit", True)
            and extra is not None and not extra.empty and "pct" in extra.columns):
        ex = extra.copy()
        ex["date"] = pd.to_datetime(ex["date"].astype(str), format="%Y%m%d",
                                    errors="coerce")
        ex = ex[~ex["date"].isna()]
        pct_wide = ex.pivot_table(index="date", columns="code", values="pct",
                                  aggfunc="last")
        pct_wide.columns = pct_wide.columns.astype(str).str.zfill(6)
        name_map = (ex.drop_duplicates("code", keep="last").set_index("code")["name"]
                    if "name" in ex.columns else None)
        lim = _limit_pct(codes, codes.map(name_map) if name_map is not None else None)
        tol = float(getattr(cfg, "bt_limit_tol", 0.5))

    stats = {"excluded": 0, "days": 0}
    for n in HORIZONS:
        sh = p.shift(-n)
        # 新 pandas 的 stack 不再支持 dropna 参数（NA 行本来就保留），直接 stack
        long = sh.stack()
        vals = pd.to_numeric(long.reindex(mi), errors="coerce").to_numpy(dtype=float)
        fwd = vals / price_now - 1.0
        if pct_wide is not None:
            buy_pct = pd.to_numeric(pct_wide.stack().reindex(mi),
                                    errors="coerce").to_numpy(dtype=float)
            sell_pct = pd.to_numeric(pct_wide.shift(-n).stack().reindex(mi),
                                     errors="coerce").to_numpy(dtype=float)
            blocked = ((buy_pct >= lim - tol) | (sell_pct <= -(lim - tol)))
            blocked = np.where(np.isnan(blocked), False, blocked)
            stats["excluded"] += int(blocked.sum())
            fwd = np.where(blocked, np.nan, fwd)
        h[f"fwd_{n}"] = fwd
    h.attrs["limit_excluded"] = stats
    return h


def _lookahead(h: pd.DataFrame) -> dict:
    """前视偏差检查：notice_date（财报披露日）晚于快照日的行占比。

    快照里的 roe/净利同比来自东财 clist「当日值」，理论上按披露进度更新；但如果
    数据商提前更新（或静态库回填了未来报告期），回测就会用上未来数据。>5% 视为可疑。
    """
    if "notice_date" not in h.columns or "date" not in h.columns:
        return {}
    nd = pd.to_datetime(h["notice_date"], errors="coerce")
    if nd.notna().sum() == 0:
        return {}
    d = pd.to_datetime(h["date"], errors="coerce")
    bad = (nd.notna() & d.notna() & (nd > d)).to_numpy()
    rows = int(bad.sum())
    if rows == 0:
        return {"rows": 0, "ratio": 0.0, "days": 0}
    return {"rows": rows, "ratio": round(rows / max(1, len(h)), 4),
            "days": int(pd.Series(d[bad]).dt.normalize().nunique())}


def _forward_returns(h: pd.DataFrame, panel: pd.DataFrame | None = None,
                    cfg: Config | None = None,
                    extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """为每个 (date, code) 计算到未来第 N 个快照日的区间收益。

    有价格面板 → 从面板取（无幸存者偏差）；无面板（旧存档）→ 回退按当日池序列 shift。
    """
    h = h.sort_values(["code", "date"]).copy()
    if panel is not None and not panel.empty:
        try:
            return _panel_forward(h, panel, cfg, extra)
        except Exception:
            pass
    g = h.groupby("code", group_keys=False)
    for n in HORIZONS:
        h[f"fwd_{n}"] = g["price"].shift(-n) / h["price"] - 1.0
    return h


def per_factor_ic(h: pd.DataFrame) -> dict:
    """单因子 IC 分解：每个因子的横截面 RankIC / ICIR，步长=horizon（非重叠）。

    用途：①识别"帮倒忙"的因子；②攒够 ~60 日后作为 IC/IR 滚动加权的输入。
    ICIR 用**非重叠采样**（每 n 个快照日取一次）：日频重叠窗口的自相关会让 ICIR
    虚高约 √n 倍，直接拿来做因子加权等于放大噪声。
    """
    out: dict[str, dict] = {}
    for f in FACTORS:
        if f not in h.columns:
            continue
        for n in HORIZONS:
            fwd = f"fwd_{n}"
            if fwd not in h.columns:
                continue
            ics = []
            for _, grp in h.groupby("date"):
                g = grp.dropna(subset=[f, fwd])
                if len(g) < 50 or g[f].nunique() < 4:
                    continue
                ics.append(g[f].corr(g[fwd], method="spearman"))
            if len(ics) < 3:
                continue
            sub = pd.Series(ics, dtype=float).iloc[::max(1, int(n))]
            out.setdefault(f, {})[str(n)] = {
                "ic_mean": float(pd.Series(ics, dtype=float).mean()),
                "icir": float(sub.mean() / sub.std(ddof=0))
                if len(sub) > 2 and sub.std(ddof=0) > 0 else float("nan"),
                "n_nonoverlap": int(len(sub)),
                "days": len(ics),
            }
    return out


def _health(bt: dict, cfg: Config) -> dict:
    """策略健康度闸门：历史太短只提示；主周期 IC 为负且多头占优不足 → 红条警告。"""
    if not bt.get("ok"):
        return {"status": "unknown",
                "reason": f"历史快照不足（{bt.get('days', 0)} 个交易日），继续积累后再生效。"}
    days = int(bt.get("days", 0))
    if days < int(cfg.health_min_days):
        return {"status": "review",
                "reason": f"仅 {days} 个交易日历史（<{cfg.health_min_days}），统计不具意义，仅供观察。"}
    m = (bt.get("horizons") or {}).get(str(bt.get("main_horizon")))
    if not m:
        return {"status": "review", "reason": "主周期样本不足。"}
    ic = float(m.get("ic_mean") or 0.0)
    hit = float(m.get("port_hit", m.get("hit_rate")) or 0.0)
    excess = float(m.get("excess_mean") or 0.0)
    lk = bt.get("lookahead") or {}
    lk_ratio = float(lk.get("ratio") or 0.0)
    # PIT 已纠正时，前视要以 as-of 后的口径判断；存档原值只作诊断（可能含旧库泄漏）。
    pstats = bt.get("pit") or {}
    if pstats.get("enabled"):
        lk_ratio = float(pstats.get("lookahead") or 0.0)
    if ic < 0 and hit < cfg.health_hit_warn:
        return {"status": "fail",
                "reason": (f"主周期 {bt.get('main_horizon')}日 RankIC={ic:+.3f}、组合超额胜率 "
                           f"{hit:.0%}、相对基准超额 {excess:+.2%} —— 因子方向存疑，"
                           f"请勿据此下单，先按报告的分因子 IC 排查哪一环在帮倒忙。")}
    if lk_ratio > 0.05:
        return {"status": "warn",
                "reason": (f"财务数据疑似前视：{lk_ratio:.0%} 的历史行 notice_date 晚于快照日"
                           f"（{lk.get('days', 0)} 天），质量因子回测可能偏高，需核查数据商更新时点。")}
    if ic < 0 or excess < 0:
        return {"status": "warn",
                "reason": (f"主周期 RankIC={ic:+.3f}、相对基准超额 {excess:+.2%}，"
                           f"有因子在拖后腿，参考分因子 IC 表。")}
    return {"status": "ok", "reason": f"主周期 RankIC={ic:+.3f}、相对基准超额 {excess:+.2%}。"}


def run_backtest(cfg: Config) -> dict:
    """对已积累的历史快照做多周期 IC + 分位 + 多头超额检验。历史不足时返回空报告。"""
    h = load_history(cfg)
    if h.empty or h["date"].nunique() < 3:
        return {"ok": False, "days": int(h["date"].nunique()) if not h.empty else 0}

    h = h.drop_duplicates(subset=["date", "code"]).copy()
    try:
        panel = load_panel(cfg)
    except Exception:
        panel = pd.DataFrame()
    try:
        extra = load_panel_extra(cfg)
    except Exception:
        extra = pd.DataFrame()
    h = _forward_returns(h, panel, cfg, extra)
    # P0-1 真 as-of 回测：财务字段按 notice_date ≤ 快照日 匹配，晚于则回溯上一期，
    # 重算价值/质量因子与综合分。面板缺失（无 fin_hist.csv）时退回旧口径并记录原因。
    h, pit_stats = pit.apply_asof(h, cfg)
    if pit_stats.get("enabled"):
        h["score_use"] = pd.to_numeric(h["score_pit"], errors="coerce")
        score_src = "pit"
        print(f"      PIT：财务 as-of 覆盖 {pit_stats.get('coverage', 0):.0%}，"
              f"回溯上一期 {pit_stats.get('backfilled', 0):.0%}，"
              f"口径修正影响 {pit_stats.get('changed', 0):.0%} 行")
    else:
        h["score_use"], score_src = recompute_score(h, cfg)
    cost = float(cfg.bt_cost_per_side)
    cost_levels = tuple(getattr(cfg, "bt_cost_levels", (0.0, cost)))
    all_dates = sorted(h["date"].dropna().unique())

    per: dict[int, dict] = {}
    bench_label = benchmark.benchmark_label(cfg)
    main_key = (cfg.benchmark or benchmark.DEFAULT_BENCHMARK).lower()
    for n in HORIZONS:
        fwd = f"fwd_{n}"
        if fwd not in h.columns:
            continue
        # 主基准 + 固定对照组一次算完（对照组恒定披露，避免"挑基准"抬超额）
        bmap = benchmark.forward_returns_map(all_dates, n, cfg)
        bseries, bench_label = bmap.get(main_key, (None, bench_label))
        if bseries is None:
            bench_label = "打分池等权（指数缺失回退）"
        cmp_series = {label: s for k, (s, label) in bmap.items()
                      if k != main_key and s is not None}
        pool_days = 0
        rows, ics, q5_sets = [], [], []
        for day, grp in h.groupby("date"):
            g = grp.dropna(subset=["score_use", fwd])
            if len(g) < 50:
                continue
            g = g.assign(q5=pd.qcut(g["score_use"].rank(method="first"), 5,
                                    labels=[1, 2, 3, 4, 5]))
            q = g.groupby("q5", observed=True)[fwd].mean()
            top, bot = q.get(5, np.nan), q.get(1, np.nan)
            bench_pool = float(g[fwd].mean())
            spread = (top - bot) if (pd.notna(top) and pd.notna(bot)) else np.nan
            # P0-2 真实组合：行业配额截断 + 单票 3% 上限（不足留现金，现金收益 0）。
            sel = select_top(g.sort_values("score_use", ascending=False)
                             .assign(score_adj=g["score_use"]), cfg)
            w = target_weights(sel, cfg)
            fw = pd.to_numeric(sel[fwd], errors="coerce")
            port = float((w * fw.fillna(0.0)).sum()) if len(sel) else np.nan
            cash = float(max(0.0, 1.0 - w.sum()))
            # P0-3 基准：中证500（或 中证全指 / 300500 各半）。指数缺失的日期回退池等权并计数。
            b = None
            if bseries is not None:
                b = bseries.get(pd.Timestamp(day))
            if b is None or pd.isna(b):
                b = bench_pool
                pool_days += 1
            rows.append({"day": day, "top": top, "bottom": bot, "spread": spread,
                         "spread_net": spread - 2 * cost if pd.notna(spread) else np.nan,
                         "bench": b, "bench_pool": bench_pool,
                         "port": port,
                         "excess": (port - b) if pd.notna(port) else np.nan,
                         "q5_excess": (top - b) if pd.notna(top) else np.nan,
                         "cash": cash, "names": len(sel)})
            if g["score_use"].nunique() > 3:
                ics.append(g["score_use"].corr(g[fwd], method="spearman"))
            q5_sets.append(set(g.loc[g["q5"] == 5, "code"].astype(str)))
        res = pd.DataFrame(rows)
        if res.empty:
            continue
        ic_all = pd.Series(ics, dtype=float)
        step = max(1, int(n))
        ic_sub = ic_all.iloc[::step]
        icir_nw = (ic_sub.mean() / ic_sub.std(ddof=0)
                   if len(ic_sub) > 2 and ic_sub.std(ddof=0) > 0 else float("nan"))
        t_stat = (ic_sub.mean() / (ic_sub.std(ddof=0) / np.sqrt(len(ic_sub)))
                  if len(ic_sub) > 2 and ic_sub.std(ddof=0) > 0 else float("nan"))
        # 换手率：相邻两次评估的 Top 组名单替换比例
        turns = []
        for a, b in zip(q5_sets, q5_sets[1:]):
            if a and b:
                turns.append(1.0 - len(a & b) / max(len(a), len(b)))
        excess = float(res["excess"].mean())
        # 对照组：同一组合、同一批日，只换基准指数（缺该指数数据的日期跳过）
        cmp_excess: dict[str, float] = {}
        cmp_days: dict[str, int] = {}
        for label, s in cmp_series.items():
            vals = []
            for day, port in zip(res["day"], res["port"]):
                if pd.isna(port):
                    continue
                b = s.get(pd.Timestamp(day))
                if b is None or pd.isna(b):
                    continue
                vals.append(float(port) - float(b))
            if vals:
                cmp_excess[label] = float(np.mean(vals))
                cmp_days[label] = len(vals)
        per[n] = {
            "valid_days": int(len(res)),
            "top_mean": float(res["top"].mean()),
            "bottom_mean": float(res["bottom"].mean()),
            "spread_mean": float(res["spread"].mean()),
            "spread_net_mean": float(res["spread_net"].mean()),
            "bench_mean": float(res["bench"].mean()),
            # 主指标：行业上限 + 单票 3% 的真实组合相对指数基准的超额
            "port_mean": float(res["port"].mean()),
            "excess_mean": excess,
            "excess_net": excess - 2 * cost,
            "q5_excess_mean": float(res["q5_excess"].mean()),
            "cash_mean": float(res["cash"].mean()),
            "port_names": float(res["names"].mean()),
            "bench_label": bench_label,
            "bench_pool_days": int(pool_days),
            # 对照基准超额（沪深300/中证1000/中证全指，同一组合只换基准）
            "cmp_excess": cmp_excess,
            "cmp_days": cmp_days,
            "turnover": float(np.mean(turns)) if turns else float("nan"),
            "ic_mean": float(ic_all.mean()),
            "icir": float(ic_all.mean() / ic_all.std(ddof=0))
            if len(ic_all) > 2 and ic_all.std(ddof=0) > 0 else float("nan"),
            "icir_nonoverlap": float(icir_nw),
            "t_stat": float(t_stat),
            "n_nonoverlap": int(len(ic_sub)),
            "hit_rate": float((res["spread"] > 0).mean()),
            "excess_hit": float((res["excess"] > 0).mean()),
            "port_hit": float((res["excess"] > 0).mean()),
        }

    if not per:
        return {"ok": False, "days": int(h["date"].nunique())}

    # 主指标：优先 20 日周期（持仓周期），次选 5 日、60 日、1 日
    main_n = next((n for n in (20, 5, 60, 1) if n in per), 20)
    main = per[main_n]
    out = {
        "ok": True,
        "days": int(h["date"].nunique()),
        "horizons": {str(k): v for k, v in per.items()},
        "main_horizon": main_n,
        "per_factor_ic": per_factor_ic(h),
        "cost_per_side": cost,
        "cost_levels": [{"cost": c, "excess_net": main["excess_mean"] - 2 * c}
                        for c in cost_levels],
        "score_src": score_src,
        "pit": pit_stats,
        "benchmark": cfg.benchmark,
        "benchmark_label": main.get("bench_label", bench_label),
        "cmp_excess": main.get("cmp_excess", {}),
        "cmp_days": main.get("cmp_days", {}),
        "wfp": weight_fingerprint(cfg),
        "fwd_src": "panel" if (panel is not None and not panel.empty) else "pool",
        "limit_excluded": (h.attrs or {}).get("limit_excluded", {}).get("excluded", 0),
        "lookahead": _lookahead(h),
        # 兼容旧字段：报告/飞书读这些
        "valid_days": main["valid_days"],
        "n_cross": int(len(h) / max(1, h["date"].nunique())),
        "top_mean": main["top_mean"],
        "bottom_mean": main["bottom_mean"],
        "spread_mean": main["spread_mean"],
        "ic_mean": main["ic_mean"],
        "icir": main["icir"],
        "hit_rate": main["hit_rate"],
        "excess_mean": main["excess_mean"],
    }
    # 标定纪律：最新一天的实测方差占比 / 因子相关 / 偏离告警
    try:
        latest = h[h["date"] == h["date"].max()].assign(score=h["score_use"])
        out.update(attribution_block(latest, cfg))
    except Exception:
        pass
    out["health"] = _health(out, cfg)
    return out

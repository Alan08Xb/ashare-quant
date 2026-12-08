"""2026-12 专业复盘修复的回归测试：动量逐只回退 / 价值缺数据不砍半 / 筹码惩罚标定 /
组合行业上限 / 价格面板幸存者偏差 / 健康度闸门 / 权重标定。"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ashare_quant.config import Config, weights_label
from ashare_quant import backtest as btmod
from ashare_quant import history
from ashare_quant.core import select_top
from ashare_quant.deep import chip_adjust
from ashare_quant.factors import (add_momentum_columns, compute_factors,
                                  score_exposure, standardize, variance_attribution,
                                  weight_fingerprint)
from ashare_quant.universe import clean_universe


def _cfg(**kw) -> Config:
    cfg = Config()
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_momentum_per_stock_fallback_to_ret60():
    """缺 ret_120 的股票逐只回退 ret_60（旧实现整列全空才回退，部分缺失静默归 0）。"""
    cfg = _cfg()
    closes = {}
    for i in range(40):
        n = 140 if i < 30 else 60          # 后 10 只 K 线不够 121 根
        closes[f"{i:06d}"] = pd.Series(np.linspace(100, 100 + i, n))
    df = pd.DataFrame({"code": [f"{i:06d}" for i in range(40)],
                       "ret_60": [float(i * 2) for i in range(40)]})
    df = add_momentum_columns(df, closes, cfg)
    out = compute_factors(df, cfg)
    # 缺 ret_120 的 10 只：动量因子必须非 0（回退 ret_60 生效），而非中性 0
    tail = out.sort_values("code").tail(10)["f_momentum"]
    assert (tail.abs() > 1e-6).all(), "缺 ret_120 的股票动量被静默归 0（应回退 ret_60）"
    # ret_60 单调递增 → 回退后动量也单调
    assert tail.is_monotonic_increasing


def test_value_factor_missing_profit_not_half_dispersion():
    """net_profit 缺失 → NaN（不参与），不能当 0（0 会把价值因子离散度砍半）。"""
    cfg = _cfg(rank_normalize=True, industry_neutral=False, size_neutral=False)
    rng = np.random.default_rng(0)
    n = 300
    base = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(n)],
        "pb": np.exp(rng.normal(0, 0.6, n)), "mktcap": 1e10,
        "roe": 10.0, "np_yoy": 5.0, "debt": 40.0, "ret_60": 10.0,
        "amplitude": 2.0, "industry": "电子",
        "net_profit": rng.lognormal(17, 1.2, n),
    })
    v1 = standardize(base, _raw_value_proxy(base), cfg)
    base2 = base.copy()
    base2["net_profit"] = np.nan
    v2 = standardize(base2, _raw_value_proxy(base2), cfg)
    assert abs(v1.std() - v2.std()) < 0.15, \
        f"缺净利把价值因子离散度砍半: {v1.std():.3f} vs {v2.std():.3f}"


def _raw_value_proxy(df):
    from ashare_quant.factors import _raw_value
    return _raw_value(df)


def test_chip_penalty_scaled_not_kickout():
    """筹码惩罚按 config 标定：dev=1.0 → -0.4（≈0.4σ），不再是旧量纲的 -1.6（-3.4σ）。"""
    cfg = _cfg()
    d = {"chip_ok": True, "close_vs_cost": 1.0, "profit": 0.5,
         "roe_n": 3, "cash_ratio": 1.5, "conc90": 0.3}
    adj = chip_adjust(d, cfg)
    assert -0.6 <= adj <= -0.3, f"chip_adj={adj} 超出标定量纲"
    # 加分上限（贴成本+集中）与惩罚同量纲：惩罚不超过加分上限的 ~3 倍
    d2 = dict(d, close_vs_cost=0.05, profit=0.5)
    assert chip_adjust(d2, cfg) >= 0.15


def test_select_top_industry_cap():
    """组合层行业上限：单行业最多 ceil(top_n×ratio) 只（行业缺失不受限）。"""
    cfg = _cfg(top_n=4, industry_cap_ratio=0.5, industry_cap_min=2)
    df = pd.DataFrame({
        "code": [f"60000{i}" for i in range(8)],
        "industry": ["银行", "银行", "银行", "银行", "电子", "电子", "电子", "电子"],
        "score_adj": [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
    })
    top = select_top(df, cfg)
    assert len(top) == 4
    vc = top["industry"].value_counts()
    assert vc.max() <= 2, f"行业上限失效: {vc.to_dict()}"
    # 行业缺失不参与限制
    df2 = pd.DataFrame({
        "code": [f"60000{i}" for i in range(5)],
        "industry": [np.nan] * 5,
        "score_adj": [5.0, 4.0, 3.0, 2.0, 1.0],
    })
    assert len(select_top(df2, cfg)) == 4


def test_panel_forward_returns_no_survivorship(tmp_path):
    """前向收益从价格面板取：掉出当日池的票（如 ST）仍有 fwd 收益（修幸存者偏差）。"""
    hdir = os.path.join(str(tmp_path), "h")
    os.makedirs(hdir)
    cfg = _cfg(history_dir=hdir)
    days = ["20261201", "20261202", "20261203"]
    rows = []
    for i, d in enumerate(days):
        codes = ["600001", "600002"] if i < 2 else ["600001"]   # 600002 第 3 天掉出池
        for c in codes:
            rows.append({"date": d, "code": c, "price": 10.0 + i})
    h = pd.DataFrame(rows)
    h.to_csv(os.path.join(hdir, "20261203.csv"), index=False)
    # 面板：600002 第 3 天仍交易（价格继续）
    panel = pd.DataFrame({
        "date": ["20261201"] * 2 + ["20261202"] * 2 + ["20261203"] * 2,
        "code": ["600001", "600002"] * 3,
        "price": [10.0, 10.0, 11.0, 11.0, 12.0, 12.0],
    })
    panel.to_csv(os.path.join(hdir, "panel_20261203.csv"), index=False)
    p = history.load_panel(cfg)
    h2 = btmod._forward_returns(h, p)
    # 600002 在 12-02 的 fwd_1：旧口径（池内 shift）是 NaN，面板口径应为 (12-12)/11=+9.09%
    row = h2[(h2["code"] == "600002") & (h2["date"] == "20261202")]
    assert not row.empty and pd.notna(row["fwd_1"].iloc[0]), "面板前向收益缺失（幸存者偏差未修）"
    assert abs(row["fwd_1"].iloc[0] - 1.0 / 11.0) < 1e-9


def test_health_gate_flags_negative_ic():
    """健康度闸门：主周期 IC 为负且多头占优不足 → fail（红条警告而非静默）。"""
    cfg = _cfg(health_min_days=20, health_hit_warn=0.45)
    bt = {"ok": True, "days": 40, "main_horizon": 20,
          "horizons": {"20": {"ic_mean": -0.3, "hit_rate": 0.3, "excess_mean": -0.05}}}
    h = btmod._health(bt, cfg)
    assert h["status"] == "fail"
    bt2 = dict(bt, horizons={"20": {"ic_mean": 0.05, "hit_rate": 0.6, "excess_mean": 0.02}})
    assert btmod._health(bt2, cfg)["status"] == "ok"
    bt3 = dict(bt, days=5)
    assert btmod._health(bt3, cfg)["status"] == "review"


def test_score_unit_sd_and_attribution_sums_to_one():
    """权重标定：合成后 z 化 → score sd≈1；方差归因（乘 exposure）和≈1。"""
    cfg = _cfg()
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(n)],
        "industry": rng.choice(["电子", "医药", "机械", "银行"], n),
        "floatcap": rng.uniform(1e9, 8e10, n), "mktcap": rng.uniform(1e9, 9e10, n),
        "pb": rng.uniform(0.5, 8, n), "net_profit": rng.uniform(1e7, 3e9, n),
        "roe": rng.normal(8, 6, n), "np_yoy": rng.uniform(-60, 120, n),
        "debt": rng.uniform(20, 70, n), "ret_60": rng.uniform(-30, 60, n),
        "turnover": rng.uniform(0.3, 12, n), "amplitude": rng.uniform(1, 9, n),
    })
    out = compute_factors(df, cfg)
    assert abs(out["score"].std() - 1.0) < 0.05, f"score sd={out['score'].std():.3f}"
    va = variance_attribution(out, cfg)
    assert abs(sum(va.values()) - 1.0) < 0.02, f"方差归因和={sum(va.values()):.3f}"


def test_weights_label_and_fingerprint():
    """权重展示串与指纹：四因子语义（目标方差占比），换手率退出打分不展示。"""
    meta = {"w_value": 0.30, "w_quality": 0.40, "w_momentum": 0.15,
            "w_lowvol": 0.15, "w_liquidity": 0.0, "w_lowrisk": 0.0,
            "merge_lowrisk": False}
    label = weights_label(meta)
    assert "价值30%" in label and "质量40%" in label
    assert "动量15%" in label and "低波15%" in label
    assert "低换手" not in label and "低关注度" not in label
    assert weight_fingerprint(_cfg()) == weight_fingerprint(_cfg())  # 稳定
    assert score_exposure(_cfg())["f_liquidity"] == 0  # 换手率退出打分
    assert score_exposure(_cfg())["f_lowvol"] > 0


def test_liquidity_constraint_and_heat_signal():
    """2026-12：换手率降为可交易性硬约束 + 热度抬升加分（用户确认方案）。"""
    cfg = _cfg()
    n = 400
    df = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(n)],
        "industry": "电子", "floatcap": 1e10, "mktcap": 1.2e10, "pb": 2.0,
        "net_profit": 1e8, "roe": 10.0, "np_yoy": 20.0, "debt": 40.0,
        "ret_60": 10.0, "turnover": 2.0, "amplitude": 3.0,
        "turnover20": np.linspace(0.1, 20.0, n),      # 覆盖 <0.5 与 >15 两侧
        "turnover5": np.linspace(0.2, 25.0, n),
        "absr20": np.full(n, 4.0),                    # 无暴涨暴跌
    })
    out = compute_factors(df, cfg)
    lo = set(df.loc[df["turnover20"] < cfg.min_turnover20, "code"])
    hi = set(df.loc[df["turnover20"] > cfg.max_turnover20, "code"])
    oc = set(out["code"])
    assert not (lo & oc), "换手低于下限的僵尸股未剔除"
    assert not (hi & oc), "换手高于上限的投机股未剔除"

    # 热度信号：turnover5/turnover20 ≥ heat_ratio 且量比 ≥ heat_vol_ratio → 加分
    df2 = df.assign(vol_ratio=1.8)
    o2 = compute_factors(df2, cfg)
    kept = o2["turnover20"].between(cfg.min_turnover20, cfg.max_turnover20)
    cond = (df2["turnover5"] / df2["turnover20"] >= cfg.heat_ratio)
    assert (o2.loc[cond & kept, "heat_adj"] > 0).all(), "热度抬升未加分"
    assert (o2.loc[~cond & kept, "heat_adj"] == 0).all(), "未抬升的也被加分"

    # 暴涨暴跌剔除（InStock 低ATR成长口径：日均|涨跌| ≥ vol_cap）
    df3 = df.assign(absr20=np.where(df["code"] == df["code"].iloc[0], 15.0, 3.0))
    o3 = compute_factors(df3, cfg)
    assert df3["code"].iloc[0] not in set(o3["code"]), "暴涨暴跌票未剔除"


def test_exclude_loss_in_clean_universe():
    """2026-12：亏损股（ROE<0 或净利<0）直接出局；数据缺失不算亏损。"""
    cfg = _cfg()
    base = {c: [1e8 if c == "amount" else 1.0] * 6
            for c in ("price", "pct", "amount", "amplitude", "turnover", "pe",
                      "pb", "mktcap", "floatcap", "ret_60", "ret_ytd", "np_yoy",
                      "gross_margin")}
    df = pd.DataFrame({**base,
        "code": ["600000", "600001", "600002", "600003", "600004", "600005"],
        "name": ["A", "B", "C", "D", "E", "F"],
        "ipo_date": ["20150101"] * 6,
        "roe": [10.0, -5.0, float("nan"), 15.0, 8.0, -1.0],
        "net_profit": [1e8, -1e8, 2e8, float("nan"), 1e8, 3e8],
        "industry": ["电子"] * 6,
    })
    out = clean_universe(df, cfg)
    codes = set(out["code"])
    assert "600001" not in codes and "600005" not in codes   # ROE<0 剔除
    assert "600003" in codes and "600004" in codes            # 缺失不算亏损
    assert "600002" in codes and "600000" in codes

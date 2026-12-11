"""P0 三项：as-of 财务对齐 / 行业+单票硬约束 / 指数基准。"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from ashare_quant.backtest import run_backtest
from ashare_quant.benchmark import forward_returns, forward_returns_map
from ashare_quant.config import Config
from ashare_quant.core import select_top, target_weights
from ashare_quant.pit import apply_asof, legal_deadline


def _cfg(tmp_path) -> Config:
    cfg = Config()
    cfg.history_dir = str(tmp_path / "history")
    cfg.static_dir = str(tmp_path / "static")
    cfg.report_dir = str(tmp_path / "reports")
    cfg.docs_dir = str(tmp_path / "docs")
    os.makedirs(cfg.history_dir, exist_ok=True)
    os.makedirs(cfg.static_dir, exist_ok=True)
    return cfg


def _fin(rows):
    return pd.DataFrame(rows)


def _hist_row(date, code, roe, **kw):
    base = {"date": date, "code": code, "price": 10.0, "mktcap": 1e10, "pb": 2.0,
            "roe": roe, "np_yoy": 10.0, "revenue_yoy": 5.0, "debt": 40.0,
            "gross_margin": 30.0, "net_profit": 1e8, "revenue": 1e9,
            "industry": "银行", "score": 1.0}
    base.update(kw)
    return base


def test_asof_backfills_previous_period():
    """11 月快照只能用 10/27 已披露的三季报；10 月快照必须回溯到中报。"""
    fin = _fin([
        {"code": "000001", "report_date": "2025-06-30", "notice_date": "2025-08-28",
         "roe": 5.0, "np_yoy": 3.0, "revenue_yoy": 2.0, "debt": 40.0,
         "gross_margin": 30.0, "net_profit": 5e8, "revenue": 1e9, "bps": 20.0,
         "eps": 1.0},
        {"code": "000001", "report_date": "2025-09-30", "notice_date": "2025-10-27",
         "roe": 9.0, "np_yoy": 12.0, "revenue_yoy": 8.0, "debt": 42.0,
         "gross_margin": 32.0, "net_profit": 9e8, "revenue": 1e9, "bps": 21.0,
         "eps": 1.8},
    ])
    h = pd.DataFrame([_hist_row("2025-10-10", "000001", 9.0, pb=2.5),
                      _hist_row("2025-11-10", "000001", 9.0, pb=2.5)])
    out, stats = apply_asof(h, _cfg_tmp(), fin)
    assert stats["enabled"] and stats["coverage"] == 1.0
    assert out.loc[out["date"] == pd.Timestamp("2025-10-10"), "roe"].iloc[0] == 5.0
    assert out.loc[out["date"] == pd.Timestamp("2025-11-10"), "roe"].iloc[0] == 9.0
    # PB 用当日价 / 当时 BPS：10 元 / 20 = 0.5，而不是存档的未来值 2.5
    assert out.loc[out["date"] == pd.Timestamp("2025-10-10"), "pb"].iloc[0] == pytest.approx(0.5)
    assert stats["backfilled"] > 0 and stats["lookahead"] == 0.0


def _cfg_tmp() -> Config:
    cfg = Config()
    cfg.pit_enabled = True
    return cfg


def test_missing_notice_uses_legal_deadline():
    """披露日缺失 → 用法定截止日兜底（三季报 10/31），10/15 不得提前用三季报。"""
    assert legal_deadline("2025-09-30") == pd.Timestamp("2025-10-31")
    assert legal_deadline("2025-12-31") == pd.Timestamp("2026-04-30")
    fin = _fin([{"code": "000001", "report_date": "2025-09-30", "notice_date": None,
                 "roe": 9.0, "np_yoy": 12.0, "revenue_yoy": 8.0, "debt": 42.0,
                 "gross_margin": 32.0, "net_profit": 9e8, "revenue": 1e9,
                 "bps": 21.0, "eps": 1.8}])
    h = pd.DataFrame([_hist_row("2025-10-15", "000001", 9.0)])
    out, stats = apply_asof(h, _cfg_tmp(), fin)
    assert stats["enabled"] and stats["coverage"] == 0.0
    assert pd.isna(out["roe"].iloc[0])


def test_target_weights_caps():
    """50 只 × 5 行业：等权 2%/只、行业 20%；TOPN=20 时单票 3%，不足留现金。"""
    cfg = Config()
    rows = [{"code": f"{600000 + i:06d}", "industry": f"行业{i // 10}"} for i in range(50)]
    top = pd.DataFrame(rows)
    w = target_weights(top, cfg)
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.03 + 1e-9
    ind_sum = w.groupby(top["industry"]).sum()
    assert ind_sum.max() <= cfg.industry_cap_ratio + 1e-9
    # 小 Top：20 只不同行业，单票 3% → 60% 仓位，40% 现金
    top20 = pd.DataFrame([{"code": f"{600000 + i:06d}", "industry": f"行业{i}"} for i in range(20)])
    w20 = target_weights(top20, cfg)
    assert w20.max() == pytest.approx(0.03)
    assert w20.sum() == pytest.approx(0.6)
    # 20 只同一行业：行业上限 20% 先于单票上限生效 → 每只 1%，不越界
    top20b = pd.DataFrame([{"code": f"{600000 + i:06d}", "industry": "银行"} for i in range(20)])
    w20b = target_weights(top20b, cfg)
    assert w20b.max() == pytest.approx(0.01)
    assert w20b.sum() == pytest.approx(0.2)


def test_select_top_industry_cap():
    cfg = Config()
    cfg.top_n = 10
    cand = pd.DataFrame([{"code": f"{600000 + i:06d}", "industry": "银行" if i < 8 else "医药",
                          "score_adj": 100 - i} for i in range(10)])
    sel = select_top(cand.sort_values("score_adj", ascending=False), cfg)
    # 硬约束：8 只银行只留 2 只，不用剩余最高分补齐（否则 8 只又回来了）
    assert (sel["industry"] == "银行").sum() <= 2
    assert len(sel) == 4


def test_benchmark_forward_shift(tmp_path):
    cfg = _cfg(tmp_path)
    dates = pd.bdate_range("2025-01-06", periods=4)
    idx = pd.DataFrame([{"date": d.strftime("%Y%m%d"), "code": "000905",
                         "close": 1000 * (1.01 ** i)} for i, d in enumerate(dates)])
    idx.to_csv(os.path.join(cfg.static_dir, "index_hist.csv"), index=False)
    s, label = forward_returns(dates, 1, cfg)
    assert label == "中证500"
    assert s.iloc[0] == pytest.approx(0.01)
    assert pd.isna(s.iloc[-1])
    # 多基准一次算完：主基准排第一，其后是固定对照组（缺数据的给 None）
    m = forward_returns_map(dates, 1, cfg)
    assert list(m)[0] == "csi500"
    assert set(m) == {"csi500", "csi300", "csi1000", "csi_all"}
    s500 = m["csi500"][0]
    assert isinstance(s500, pd.Series) and s500.iloc[0] == pytest.approx(0.01)
    assert m["csi300"][0] is None and m["csi1000"][0] is None
    # 显式切回中证全指仍可用（BENCHMARK=csi_all）
    cfg2 = _cfg(tmp_path)
    cfg2.benchmark = "csi_all"
    idx2 = pd.DataFrame([{"date": d.strftime("%Y%m%d"), "code": "000985",
                          "close": 2000 * (1.02 ** i)} for i, d in enumerate(dates)])
    idx2.to_csv(os.path.join(cfg2.static_dir, "index_hist.csv"), index=False)
    s2, label2 = forward_returns(dates, 1, cfg2)
    assert label2 == "中证全指"
    assert s2.iloc[0] == pytest.approx(0.02)


def test_run_backtest_uses_pit_and_benchmark(tmp_path):
    cfg = _cfg(tmp_path)
    dates = [f"2025-11-{d:02d}" for d in (3, 4, 5, 6, 7, 10)]
    codes = [f"{600000 + i:06d}" for i in range(60)]
    fin = pd.DataFrame([
        {"code": c, "report_date": "2025-09-30", "notice_date": "2025-10-27",
         "roe": 5.0 + i * 0.5, "np_yoy": 10.0, "revenue_yoy": 6.0, "debt": 40.0,
         "gross_margin": 30.0, "net_profit": 1e8 + i * 1e6, "revenue": 1e9,
         "bps": 10.0, "eps": 1.0}
        for i, c in enumerate(codes)])
    fin.to_csv(os.path.join(cfg.static_dir, "fin_hist.csv"), index=False)
    idx = pd.DataFrame(
        [{"date": d.replace("-", ""), "code": "000905",
          "close": 1000 * (1.005 ** k)} for k, d in enumerate(dates)]
        + [{"date": d.replace("-", ""), "code": "000300",
            "close": 1000 * (1.01 ** k)} for k, d in enumerate(dates)]
        + [{"date": d.replace("-", ""), "code": "000985",
            "close": 1000 * (1.002 ** k)} for k, d in enumerate(dates)])
    idx.to_csv(os.path.join(cfg.static_dir, "index_hist.csv"), index=False)
    rows = []
    for k, d in enumerate(dates):
        for i, c in enumerate(codes):
            rows.append({"date": d, "code": c, "price": 10 * (1 + 0.01 * i) * (1.002 ** k),
                         "mktcap": 1e10, "pb": 2.0, "roe": 20.0, "np_yoy": 10.0,
                         "revenue_yoy": 5.0, "debt": 40.0, "gross_margin": 30.0,
                         "net_profit": 1e8, "revenue": 1e9, "industry": "银行",
                         "f_value": 0.0, "f_quality": 0.0,
                         "f_momentum": float(i), "f_lowvol": 0.0,
                         "f_liquidity": 0.0, "f_margin": 0.0, "f_holder": 0.0,
                         "score": float(i)})
    pd.DataFrame(rows).to_csv(os.path.join(cfg.history_dir, "20251110.csv"), index=False)
    bt = run_backtest(cfg)
    assert bt["ok"]
    assert bt["score_src"] == "pit"
    assert bt["pit"]["enabled"]
    assert bt["benchmark"] == "csi500"
    assert bt["benchmark_label"] == "中证500"
    h1 = bt["horizons"]["1"]
    assert h1["bench_pool_days"] == 0          # 指数可用，不回落池等权
    assert h1["bench_mean"] == pytest.approx(0.005)   # 指数日涨 0.5%
    assert h1["port_names"] <= 50
    # 对照组：同一组合只换基准，缺数据的指数自动略过（本次无中证1000）
    c1 = h1["cmp_excess"]
    assert set(c1) == {"沪深300", "中证全指"}
    assert c1["沪深300"] == pytest.approx(h1["port_mean"] - 0.01)
    assert c1["中证全指"] == pytest.approx(h1["port_mean"] - 0.002)
    # 顶层字段 = 主周期的对照组，便于报告/飞书直接读
    assert bt["cmp_excess"] == bt["horizons"][str(bt["main_horizon"])]["cmp_excess"]


def test_report_renders_benchmark_compare_line():
    """对照基准必须出现在 md/HTML 报告里（主基准之外固定披露三档）。"""
    from ashare_quant.report import cmp_line, render_html, render_markdown
    top = pd.DataFrame([{
        "rank": 1, "code": "600000", "name": "浦发银行", "price": 10.0, "pct": 1.0,
        "ret_60": 5.0, "pe": 8.0, "pb": 1.0, "roe": 15.0, "np_yoy": 20.0,
        "gross_margin": 30.0, "mktcap": 1e9, "floatcap": 8e8, "turnover": 2.0,
        "score": 1.0, "score_adj": 1.2}])
    cmp = {"沪深300": 0.004, "中证1000": -0.002, "中证全指": 0.006}
    p20 = {"valid_days": 3, "top_mean": 0.01, "bottom_mean": 0.0, "spread_mean": 0.01,
           "spread_net_mean": 0.007, "bench_mean": 0.005, "port_mean": 0.008,
           "excess_mean": 0.003, "excess_net": 0.0, "q5_excess_mean": 0.002,
           "cash_mean": 0.0, "port_names": 50.0, "bench_pool_days": 0, "turnover": 0.3,
           "ic_mean": 0.05, "icir": 1.0, "icir_nonoverlap": 1.0, "t_stat": 1.5,
           "n_nonoverlap": 3, "hit_rate": 0.6, "excess_hit": 0.6, "port_hit": 0.6,
           "bench_label": "中证500", "cmp_excess": cmp,
           "cmp_days": {k: 3 for k in cmp}}
    bt = {"ok": True, "days": 60, "main_horizon": 20, "horizons": {"20": p20},
          "benchmark_label": "中证500", "cmp_excess": cmp, "health_min_days": 20}
    assert cmp_line({}, bt) == "沪深300 +0.40%／中证1000 -0.20%／中证全指 +0.60%"
    assert "对照（同一组合只换基准" in render_markdown(top, {}, bt)
    assert "沪深300 +0.40%" in render_html(top, {}, bt)
    # 缺对照数据时不渲染残句
    assert cmp_line({}, {"ok": True, "horizons": {"1": {"cmp_excess": {}}}}) == ""

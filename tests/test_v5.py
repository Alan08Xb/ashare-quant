"""2026-12-09 复盘修复的回归测试：盘中稳定性 / 过滤器回退 / 一次性损益 / 分档规则 / 展示截尾。"""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from ashare_quant.config import Config
from ashare_quant.universe import clean_universe, session_progress
from ashare_quant.factors import apply_liquidity_filter, flag_oneoff_profit, compute_factors
from ashare_quant.report import norm_score
from ashare_quant.ai import grade_stock, grade_groups, _verify_grades


def _mini_df(n=20):
    """小型干净快照：够跑 clean_universe/compute_factors。"""
    df = pd.DataFrame({
        "code": [f"{600000 + i:06d}" for i in range(n)],
        "name": [f"票{i}" for i in range(n)],
        "price": np.linspace(5, 50, n),
        "pct": 0.5,
        "amount": 1e8,
        "amplitude": 2.0,
        "turnover": 1.5,
        "pe": np.linspace(5, 60, n),
        "pb": np.linspace(0.5, 5, n),
        "mktcap": 1e10,
        "floatcap": 1e10,
        "ret_60": np.linspace(-20, 60, n),
        "ret_ytd": 5.0,
        "ipo_date": 20100101,
        "roe": np.linspace(5, 30, n),
        "revenue": 5e9,
        "net_profit": 1e9,
        "np_yoy": np.linspace(-10, 100, n),
        "gross_margin": np.linspace(10, 60, n),
        "total_assets": 3e10,
        "industry": "电子",
    })
    return df


# ---------- P1：盘中成交额折算 ----------

def test_session_progress_boundaries():
    assert session_progress(dt.datetime(2026, 12, 9, 9, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))) == pytest.approx(0.03)
    assert session_progress(dt.datetime(2026, 12, 9, 10, 7, tzinfo=dt.timezone(dt.timedelta(hours=8)))) == pytest.approx(37 / 240, abs=1e-9)
    assert session_progress(dt.datetime(2026, 12, 9, 10, 33, tzinfo=dt.timezone(dt.timedelta(hours=8)))) == pytest.approx(63 / 240, abs=1e-9)
    assert session_progress(dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))) == pytest.approx(0.5)
    assert session_progress(dt.datetime(2026, 12, 9, 15, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))) == pytest.approx(1.0)


def test_clean_universe_amount_scaled_intraday():
    """同一天 10:07 与 10:33 跑，同一只票判定一致（日均 5000 万的票两时点都过）。"""
    cfg = Config()
    bj = dt.timezone(dt.timedelta(hours=8))
    df = _mini_df()
    df["amount"] = 6e7          # 全日估算法下两时点都够
    a = clean_universe(df.copy(), cfg, now_bj=dt.datetime(2026, 12, 9, 10, 7, tzinfo=bj))
    b = clean_universe(df.copy(), cfg, now_bj=dt.datetime(2026, 12, 9, 10, 33, tzinfo=bj))
    assert set(a["code"]) == set(b["code"])
    # 极端尾盘快照（15:00 后）用全日口径
    c = clean_universe(df.copy(), cfg, now_bj=dt.datetime(2026, 12, 9, 15, 5, tzinfo=bj))
    assert set(c["code"]) == set(a["code"])


def test_clean_universe_amount_scaled_no_miskill():
    """旧行为：早盘 10:07 只有 2000 万成交的票（日均估算 1.3 亿）被误杀；新行为：保留。"""
    cfg = Config()
    bj = dt.timezone(dt.timedelta(hours=8))
    df = _mini_df()
    df["amount"] = 2e7
    out = clean_universe(df.copy(), cfg, now_bj=dt.datetime(2026, 12, 9, 10, 7, tzinfo=bj))
    assert len(out) == len(df)


# ---------- P2：流动性过滤器不回退盘中换手 ----------

def test_liquidity_filter_no_fallback_to_turnover():
    """缺 turnover20 列时不得用当日 turnover 卡 0.5% 下限（早盘换手天然低 → 误杀大盘低换手票）。"""
    cfg = Config()
    df = _mini_df(5)
    df["turnover"] = 0.3          # 盘中换手 0.3% < 0.5% 阈值
    out = apply_liquidity_filter(df, cfg)
    assert len(out) == len(df)    # 全保留（中性），不剔除


def test_liquidity_filter_uses_turnover20_when_present():
    cfg = Config()
    df = _mini_df(5)
    df["turnover20"] = [0.3, 8.0, 0.7, 1.0, 2.0]   # 20 日均换手，盘中不漂移
    out = apply_liquidity_filter(df, cfg)
    assert len(out) == 4           # 仅 0.3% 低于下限被剔（8% 仍在 15% 上限内）


def test_liquidity_filter_uses_amt20_gate():
    """成交额权威门槛用 20 日均额：日均不足 5000 万剔除；缺值（新股）保留。"""
    cfg = Config()
    df = _mini_df(3)
    df["amt20"] = [4e7, 6e7, np.nan]      # 4000万剔 / 6000万留 / 未知留
    out = apply_liquidity_filter(df, cfg)
    assert len(out) == 2
    assert df["code"].iloc[0] not in set(out["code"])


def test_clean_universe_coarse_gate_half_ratio():
    """粗筛 ×0.5 折让：折算额略低于全日门槛的票不再被早盘钟表误杀；远低于的仍剔。"""
    cfg = Config()
    bj = dt.timezone(dt.timedelta(hours=8))
    now = dt.datetime(2026, 12, 9, 10, 7, tzinfo=bj)   # prog≈0.154
    df = _mini_df(2)
    # 500万 / 0.154 ≈ 3243万 全日估算：< 5000万（权威门槛会拦）但 > 2500万（粗筛放行）
    df.loc[0, "amount"] = 5e6
    df.loc[1, "amount"] = 2e6          # 2e6/0.154≈1297万 < 2500万 → 粗筛剔
    out = clean_universe(df.copy(), cfg, now_bj=now)
    assert list(out["code"]) == [df["code"].iloc[0]]


# ---------- P5：一次性损益识别 ----------

def test_flag_oneoff_net_profit_gt_revenue():
    """好想你案例：净利 11.7 亿 > 营收 10.3 亿 → 标 True，质量因子中性化。"""
    df = _mini_df(5)
    df["revenue"] = 10.3e8
    df["net_profit"] = 11.7e8
    df["np_yoy"] = 24939.0
    flag = flag_oneoff_profit(df)
    assert flag.iloc[0]
    out = compute_factors(df, Config(), None)
    assert out["oneoff_profit"].iloc[0]
    assert pd.isna(out["roe"].iloc[0]) and pd.isna(out["np_yoy"].iloc[0])


def test_flag_oneoff_npy_surge_revenue_decline():
    df = _mini_df(5)
    df["np_yoy"] = 500.0
    df["revenue_yoy"] = -5.0
    assert flag_oneoff_profit(df).iloc[0]


# ---------- P4：AI 分档规则 ----------

def _stock_row(name="鸿富诚", code="301716", **kw):
    row = {"code": code, "name": name, "roe_years": 2, "roe": 48.0, "cash_ratio": 0.75,
           "debt": 0.10, "goodwill_ratio": 0.0, "gross_margin": 69.0, "np_yoy": 74.0}
    row.update(kw)
    return row


def test_grade_stock_quality_needs_cash():
    # 现金流 0.75 < 0.8 → 一般（复现鸿富诚两次解读漂移：规则后稳定为一般）
    assert grade_stock(_stock_row()) == "一般"
    assert grade_stock(_stock_row(cash_ratio=0.9)) == "优质"
    assert grade_stock(_stock_row(roe=-5.0)) == "有雷"
    assert grade_stock(_stock_row(debt=0.80)) == "有雷"
    assert grade_stock(_stock_row(goodwill_ratio=0.25)) == "有雷"
    assert grade_stock(_stock_row(np_yoy=-30.0)) == "有雷"
    # 速览行（无 roe_years）：ROE≥15 + 净利同比≥0 + 毛利≥25 → 优质
    assert grade_stock({**_stock_row(), "roe_years": None}) == "优质"
    assert grade_stock({**_stock_row(), "roe_years": None, "roe": 10.0}) == "一般"


def test_verify_grades_detects_violation():
    groups = {"优质": [("鸿富诚", "301716")], "一般": [], "有雷": []}
    ok_text = "优质（1只）\n鸿富诚(301716)：现金流 0.9 达标。"
    assert _verify_grades(ok_text, groups) == []
    bad_text = "一般（1只）\n鸿富诚(301716)：现金流不足。"
    assert len(_verify_grades(bad_text, groups)) == 1


def test_grade_groups_uses_deep_rows_first():
    top = [_stock_row()]
    deep = [_stock_row(cash_ratio=-0.4)]      # 深检数据更全更准 → 以它为准（现金含量为负 = 有雷）
    g = grade_groups(top, deep)
    assert g["有雷"] == [("鸿富诚", "301716")]


# ---------- P3：展示层截尾 ----------

def test_norm_score_clips_outlier():
    # 真实 top50 形态：一群 3.5~6.5 的票 + 一个 8.0 的离群点（旧模型好想你场景，离群 ≈ 3σ）
    s = pd.Series(np.linspace(3.5, 6.5, 49).tolist() + [8.0])
    n = norm_score(s)
    assert n.max() == 100.0
    # 保序：第一名显示分不低于第二名
    assert n.iloc[s.idxmax()] >= n.iloc[s.nlargest(2).index[1]]
    gap = n.max() - n.nlargest(2).iloc[1]
    n_old = norm_score(pd.Series(np.linspace(3.5, 6.5, 49).tolist() + [8.0]), clip_sigma=0)
    gap_old = n_old.max() - n_old.nlargest(2).iloc[1]
    assert gap < gap_old          # 截尾后断崖显著收窄
    assert gap < 30

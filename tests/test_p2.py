"""P2 组合与风控：成本分档（9）+ 组合净值/回撤（10）。"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from ashare_quant import cost
from ashare_quant.backtest import _drawdown, overlapping_nav
from ashare_quant.config import Config


def _cfg(**kw) -> Config:
    c = Config()
    c.bt_cost_mode = kw.pop("mode", "tiered")
    c.bt_aum = kw.pop("aum", 1e5)
    c.bt_min_commission = kw.pop("min_comm", 5.0)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _top(n=50, amt20=1e9, price=10.0):
    return pd.DataFrame({
        "code": [f"{600000 + i:06d}" for i in range(n)],
        "weight": 1.0 / n,
        "price": price,
        "amt20": amt20,
    })


def test_fee_side_includes_min_commission():
    """10 万 / 50 只 = 每只 2000 元 → 佣金按最低 5 元 = 25bp（小资金成本由最低佣金主导）。"""
    cfg = _cfg()
    fee = cost._fee_bp(2000.0, cfg)
    # 25bp 佣金 + 0.1 过户 + 0.34 经手
    assert fee == pytest.approx(25.0 + 0.1 + 0.34, abs=1e-6)
    # 大单不被最低佣金约束：1 亿 × 万1（默认佣金 1bp/边）= 1bp
    assert cost._fee_bp(1e8, cfg) == pytest.approx(1.0 + 0.1 + 0.34, abs=1e-6)
    # 万1 + 最低 5 元 → 单笔 5 万才脱离门槛（50 只需 ≥250 万）
    assert cost._fee_bp(49999.0, cfg) == pytest.approx(5.0 / 49999.0 * 1e4 + 0.1 + 0.34, abs=1e-6)
    assert cost._fee_bp(50001.0, cfg) == pytest.approx(1.0 + 0.1 + 0.34, abs=1e-6)


def test_round_trip_adds_stamp_duty_only_on_sell():
    cfg = _cfg(min_comm=0.0)
    notional, amt, sig = 1e6, 1e8, 0.02
    buy = cost.side_cost_bp(notional, amt, sig, cfg, sell=False)
    sell = cost.side_cost_bp(notional, amt, sig, cfg, sell=True)
    assert sell - buy == pytest.approx(float(cfg.bt_stamp_bp), abs=1e-9)
    assert cost.round_trip_bp(notional, amt, sig, cfg) == pytest.approx(buy + sell, abs=1e-9)


def test_cost_is_u_shaped_in_aum():
    """成本对资金量是 U 形：小资金被最低佣金吃、大资金被冲击吃，中间最低。

    10 万 / 50 只 = 每只 2000 元，低于最低佣金门槛 5 万/只 → 佣金 25bp/边，
    往返 ≈ 56bp；这比 1000 万（每只 20 万、佣金万1）还贵——**不是 bug，是真实成本结构**。
    """
    top = _top(amt20=1e9)
    tiny = cost.portfolio_cost(top, _cfg(aum=1e5))
    mid = cost.portfolio_cost(top, _cfg(aum=1e7))
    huge = cost.portfolio_cost(top, _cfg(aum=2e9))
    assert 50 < tiny["rt_bp"] < 60          # 最低佣金主导
    assert mid["rt_bp"] < tiny["rt_bp"]     # 过了门槛，费用率降下来
    assert huge["rt_bp"] > mid["rt_bp"]     # 冲击主导后重新抬升
    assert tiny["impact_rt_bp"] < 1.0       # 小资金几乎没有冲击
    assert huge["impact_rt_bp"] > 3 * mid["impact_rt_bp"]


def test_min_commission_note_mentions_threshold():
    c = cost.portfolio_cost(_top(n=50, amt20=1e9), _cfg(aum=1e5))
    assert c["notes"] and "最低" in c["notes"][0]


def test_default_commission_is_wan1_and_label_follows_config():
    """默认佣金 万1（1bp/边），报告文案跟 config 走（曾漂移：改了费率文案没改）。"""
    cfg = _cfg()
    assert cfg.bt_commission_bp == pytest.approx(1.0)
    assert cost.fee_desc(cfg) == "佣金万1含最低5元+过户+经手+印花税"
    cfg.bt_min_commission = 0.0
    assert "免最低" in cost.fee_desc(cfg)


def test_capacity_uses_adv_and_weight():
    top = _top(n=2, amt20=1e8)
    c = cost.portfolio_cost(top, _cfg(), aum=1e6)
    # 权重 50% → 参与度 = aum*0.5/amt20；容量 = 0.1 * amt20/0.5 = 2e7
    assert c["capacity_10adv"] == pytest.approx(0.1 * 1e8 / 0.5)
    assert c["capacity_20adv"] == pytest.approx(0.2 * 1e8 / 0.5)


def test_missing_amt20_falls_back_to_fee_only():
    top = _top(n=10)
    top["amt20"] = np.nan
    c = cost.portfolio_cost(top, _cfg(min_comm=0.0), aum=1e6)
    assert c["impact_rt_bp"] == pytest.approx(0.0, abs=1e-9)
    assert c["rt_bp"] == pytest.approx(2 * (1.0 + 0.1 + 0.34) + 5.0, abs=1e-6)


def test_fixed_mode_matches_old_assumption():
    cfg = _cfg(mode="fixed")
    c = cost.portfolio_cost(_top(), cfg)
    assert c["rt_bp"] == pytest.approx(2 * cfg.bt_cost_per_side * 1e4)
    assert c["rt_frac"] == pytest.approx(2 * cfg.bt_cost_per_side)


def test_aum_ladder_reports_each_level():
    top = _top()
    rows = cost.aum_ladder(top, _cfg(), excess_mean=0.01)
    assert [r["aum"] for r in rows] == sorted(r["aum"] for r in rows)
    assert all(r["excess_net"] <= 0.01 + 1e-12 for r in rows)   # 扣成本只会更低
    # 成本随资金量不是单调的（U 形），但最低档必须比中间档贵
    assert rows[0]["rt_bp"] > rows[1]["rt_bp"]


def _panel(days, prices):
    return pd.DataFrame([prices], index=[days[0]], columns=["600519"]) if False else \
        pd.DataFrame(prices, index=days, columns=["600519"])


def test_overlapping_nav_single_name_compound():
    """单票每日 +1%、无成本：净值 = 各批累计收益的均值（批龄 1..horizon 平均）。"""
    days = ["20261207", "20261208", "20261209", "20261210", "20261211"]
    prices = [10.0 * 1.01 ** i for i in range(len(days))]
    panel = pd.DataFrame({"600519": prices}, index=days)
    w = {d: pd.DataFrame({"code": ["600519"], "weight": [1.0], "amt20": [1e9]}) for d in days}
    cfg = _cfg(mode="fixed", )
    cfg.bt_cost_per_side = 0.0
    nav = overlapping_nav(w, panel, cfg, horizon=3)
    pts = nav["points"]
    assert len(pts) == 5                      # 起点基准点 + 4 个收益日
    assert pts[0]["port"] == 1.0 and pts[0]["port_net"] == 1.0
    exp_warm = (1.01 ** 3 + 1.01 ** 2 + 1.01) / 3
    assert pts[-1]["port"] == pytest.approx(exp_warm, rel=1e-9)
    assert pts[-1]["port_net"] == pytest.approx(exp_warm, rel=1e-9)   # 成本=0
    assert all(p["port"] > 0.999 for p in pts)


def test_overlapping_nav_costs_lower_net():
    """成本必须在累计收益上体现：首点已含成本折扣的话，末值/首值会把成本约掉（曾经的 bug）。"""
    days = ["20261207", "20261208", "20261209", "20261210"]
    panel = pd.DataFrame({"600519": [10.0, 10.1, 10.2, 10.3]}, index=days)
    w = {d: pd.DataFrame({"code": ["600519"], "weight": [1.0], "amt20": [1e9]}) for d in days}
    nav = overlapping_nav(w, panel, _cfg(aum=1e9), horizon=3)
    st = nav["stats"]
    assert st["port_net"]["total"] < st["port"]["total"] - 1e-4
    assert nav["points"][0]["port"] == 1.0


def test_drawdown_series():
    dd = _drawdown([1.0, 1.1, 1.05, 0.9, 1.2])
    assert dd[0] == 0.0
    assert dd[3] == pytest.approx(0.9 / 1.1 - 1.0)
    assert dd[-1] == 0.0


def test_overlapping_nav_needs_enough_days():
    panel = pd.DataFrame({"600519": [10.0, 10.1]}, index=["20261210", "20261211"])
    w = {d: pd.DataFrame({"code": ["600519"], "weight": [1.0], "amt20": [1e9]})
         for d in panel.index}
    assert overlapping_nav(w, panel, _cfg(), horizon=20) == {}

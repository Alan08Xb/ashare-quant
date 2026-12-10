"""2026-12 三件套 + 可交易性 + point-in-time 的回归测试。

覆盖：财报报告期映射 / 股东户数与两融静态库合并 / 两融变化窗口 / 涨停不可成交剔除 /
前视偏差检查 / 标定偏离告警 / 新因子 0 权重不影响综合分 / 北向（香港中央结算）加成。
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ashare_quant import backtest as btmod
from ashare_quant import flows
from ashare_quant import staticdb
from ashare_quant.config import Config
from ashare_quant.deep import fund_holding
from ashare_quant.factors import attribution_block, compute_factors


def _cfg(**kw) -> Config:
    cfg = Config()
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_report_periods_candidates():
    """10-12 月：最新已披露应为当年三季报（披露截止 10/31）。"""
    assert flows.report_periods(dt.date(2026, 12, 10))[0] == "2026-09-30"
    assert flows.report_periods(dt.date(2026, 3, 1))[0] == "2025-09-30"


def test_fetch_report_dates_and_holders(monkeypatch):
    """东财批量报表 → {code: report_date/notice_date}；同 code 只留最新一期。"""
    def fake_pages(report_name, columns, flt, **kw):
        if "CPD" in report_name:
            return [
                {"SECURITY_CODE": "000001", "REPORTDATE": "2026-09-30 00:00:00",
                 "NOTICE_DATE": "2026-10-28 00:00:00"},
                {"SECURITY_CODE": "600519", "REPORTDATE": "2026-09-30 00:00:00",
                 "NOTICE_DATE": "2026-10-25 00:00:00"},
                {"SECURITY_CODE": "bad", "REPORTDATE": "2026-09-30"},
            ]
        return [{"SECURITY_CODE": "000001", "HOLDER_NUM": 41085,
                 "HOLDER_NUM_RATIO": -0.93},
                {"SECURITY_CODE": "600519", "HOLDER_NUM": 1000,
                 "HOLDER_NUM_RATIO": 2.5}]

    monkeypatch.setattr(flows, "_dc_pages", fake_pages)
    rd = flows.fetch_report_dates()
    assert rd["000001"]["report_date"] == "2026-09-30"
    assert rd["000001"]["notice_date"] == "2026-10-28"
    assert "bad" not in rd
    hd = flows.fetch_holder_ratios()
    assert hd["000001"]["holder_chg"] == -0.93
    assert hd["600519"]["holder_num"] == 1000


def test_merge_aux_fills_columns():
    snap = pd.DataFrame({"code": ["000001", "600519"], "price": [10.0, 20.0]})
    aux = {"report_dates": {"000001": {"report_date": "2026-09-30",
                                       "notice_date": "2026-10-28"}},
           "holders": {"000001": {"holder_num": 40000, "holder_chg": -1.2}},
           "margin_chg20": {"000001": 0.08}}
    out = staticdb.merge_aux(snap, aux)
    assert out.loc[0, "report_date"] == "2026-09-30"
    assert out.loc[0, "notice_date"] == "2026-10-28"
    assert abs(out.loc[0, "holder_chg"] + 1.2) < 1e-9
    assert abs(out.loc[0, "margin_chg20"] - 0.08) < 1e-9
    assert pd.isna(out.loc[1, "margin_chg20"])
    # aux 为空 → 原样返回
    assert list(staticdb.merge_aux(snap, {}).columns) == ["code", "price"]


def test_margin_change_window():
    dates = [f"202610{i:02d}" for i in range(1, 23)]      # 22 个交易日
    bal = [100.0 * (1.01 ** i) for i in range(22)]
    hist = pd.DataFrame({"date": dates, "code": "000001", "bal": bal})
    chg = flows.compute_margin_change(hist, window=20)
    expect = bal[-1] / bal[-21] - 1.0
    assert abs(chg["000001"] - expect) < 1e-9
    # 历史不足窗口 → 缺席（缺失中性，不虚增分数）
    assert flows.compute_margin_change(hist.head(10), window=20) == {}


def test_limit_up_not_buyable(tmp_path):
    """涨停日（pct≥9.5）不可买入、跌停日不可卖出 → fwd 置 NaN；关闭开关后保留。"""
    cfg = _cfg()
    days = ["20261201", "20261202"]
    h = pd.DataFrame({
        "date": days[0] * 3,
        "code": ["600001", "600002", "600003"],
        "price": [10.0, 10.0, 10.0],
    })
    panel = pd.DataFrame({
        "date": days * 3,
        "code": ["600001"] * 2 + ["600002"] * 2 + ["600003"] * 2,
        "price": [10.0, 11.0, 10.0, 11.0, 10.0, 9.0],
        "pct": [9.9, 0.0, 0.0, 0.0, 0.0, -9.9],
        "name": ["A", "A", "B", "B", "C", "C"],
    })
    p = panel.pivot_table(index="date", columns="code", values="price", aggfunc="last")
    extra = panel[["date", "code", "pct", "name"]]

    out = btmod._forward_returns(h, p, cfg, extra)
    v = dict(zip(out["code"], out["fwd_1"]))
    assert pd.isna(v["600001"]), "买入日涨停应剔除（买不进）"
    assert pd.isna(v["600003"]), "卖出日跌停应剔除（卖不出）"
    assert abs(v["600002"] - 0.1) < 1e-9

    out2 = btmod._forward_returns(h, p, _cfg(bt_exclude_limit=False), extra)
    v2 = dict(zip(out2["code"], out2["fwd_1"]))
    assert pd.notna(v2["600001"]) and pd.notna(v2["600003"])


def test_lookahead_check():
    h = pd.DataFrame({
        "date": ["20261201", "20261201", "20261202", "20261202"],
        "code": ["600001", "600002", "600003", "600004"],
        "notice_date": ["2026-11-15", "2026-12-22", None, "2026-11-15"],
    })
    lk = btmod._lookahead(h)
    assert lk["rows"] == 1 and abs(lk["ratio"] - 0.25) < 1e-9
    assert btmod._lookahead(h.drop(columns=["notice_date"])) == {}


def test_attribution_block_flags_deviation():
    """score 只由价值构成 → 质量实测占比 0，偏离目标 40% → 告警。"""
    cfg = _cfg()
    n = 300
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "f_value": rng.normal(0, 1, n),
        "f_quality": np.zeros(n),
        "f_momentum": rng.normal(0, 1, n),
        "f_lowvol": rng.normal(0, 1, n),
    })
    df["score"] = 3.0 * df["f_value"]
    blk = attribution_block(df, cfg)
    assert "f_quality" in blk["var_attr_warn"]
    assert "f_value|f_momentum" in blk["factor_corr"]


def test_new_factors_zero_weight_do_not_change_score():
    """f_margin/f_holder 默认 0 权重：加上两列后综合分不变，但因子列本身有离散度。"""
    cfg = _cfg()
    n = 300
    rng = np.random.default_rng(2)
    base = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(n)],
        "industry": rng.choice(["电子", "医药", "机械"], n),
        "floatcap": rng.uniform(1e9, 8e10, n), "mktcap": rng.uniform(1e9, 9e10, n),
        "pb": rng.uniform(0.5, 8, n), "net_profit": rng.uniform(1e7, 3e9, n),
        "roe": rng.normal(8, 6, n), "np_yoy": rng.uniform(-60, 120, n),
        "debt": rng.uniform(20, 70, n), "ret_60": rng.uniform(-30, 60, n),
        "turnover": rng.uniform(0.3, 12, n), "amplitude": rng.uniform(1, 9, n),
    })
    a = compute_factors(base, cfg).set_index("code")["score"]
    withaux = base.assign(margin_chg20=rng.normal(0, 0.1, n),
                          holder_chg=rng.normal(0, 5, n))
    out = compute_factors(withaux, cfg).set_index("code")
    assert (a - out["score"]).abs().max() < 1e-9, "0 权重新因子改了综合分"
    assert out["f_margin"].std() > 0.5 and out["f_holder"].std() > 0.5


def test_stale_success_db_is_reused_not_repulled(monkeypatch):
    """manifest success 但超出新鲜窗口：复用当日库，不得在云端重拉东财（2026-12-10 事故）。"""
    from ashare_quant import cli, dailydb, pull

    called = {}

    def _fake_pull(*a, **k):
        called["pull"] = True
        return 2

    def _fake_db(day, cfg, print_top_only):
        called["db"] = day
        return pd.DataFrame()

    monkeypatch.setattr(dailydb, "is_fresh", lambda *a, **k: False)
    monkeypatch.setattr(dailydb, "load_manifest",
                        lambda *a, **k: {"status": "success", "source": "eastmoney",
                                         "updated_at": "2026-12-10T10:06:45+08:00"})
    monkeypatch.setattr(pull, "pull", _fake_pull)
    monkeypatch.setattr(cli, "_run_from_db", _fake_db)
    cli._run(print_top_only=False)
    assert called.get("db"), "旧快照未被复用"
    assert "pull" not in called, "不应在云端重拉东财"


def test_hkcc_bonus_from_top_holders(monkeypatch):
    """十大股东里的「香港中央结算」持股环比 → hkcc_change/hkcc_bonus。"""
    cfg = _cfg()
    h = pd.DataFrame({
        "END_DATE": ["2026-09-30", "2026-09-30", "2026-09-30"],
        "HOLDER_NAME": ["香港中央结算有限公司", "全国社保基金一零一组合", "张三"],
        "HOLD_NUM_RATIO": [3.2, 1.1, 0.5],
        "CHANGE_RATIO": [0.8, 0.0, 0.0],
        "HOLDER_NEW": [0, 0, 0],
    })
    monkeypatch.setattr("ashare_quant.deep.fetch_top_holders", lambda *a, **k: h)
    out = fund_holding("600519", cfg)
    assert abs(out["hkcc_change"] - 0.8) < 1e-9
    assert out["hkcc_bonus"] == cfg.hkcc_bonus_up
    assert out["bonus"] > 0

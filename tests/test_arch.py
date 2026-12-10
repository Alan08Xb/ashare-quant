"""新架构测试：当日数据仓库(dailydb) / 精调分合并(apply_deep_adj) / baostock 深检兜底(deep_bs)。"""

from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pandas as pd
import pytest

from ashare_quant import dailydb
from ashare_quant.config import Config
from ashare_quant.core import apply_deep_adj
from ashare_quant.deep_bs import _deep_one_bs, deep_check_from_baostock
from tests.test_deep import _kline


def _cfg(tmp) -> Config:
    cfg = Config()
    cfg.dailydb_dir = os.path.join(tmp, "dailydb")
    cfg.history_dir = os.path.join(tmp, "history")
    cfg.report_dir = os.path.join(tmp, "reports")
    cfg.docs_dir = os.path.join(tmp, "docs")
    return cfg


def test_listing_days_baostock_dashed_and_numeric(tmp_path):
    """次新复核必须兼容 baostock '2001-08-27'（横线）与东财 20261128（数字）两种格式，
    并按真实自然日差过滤（跨月/跨年整数相减会虚增天数，导致次新过滤失效）。"""
    import datetime as dt
    from ashare_quant.universe import listing_days
    today = dt.date.today()
    # 90 天前上市（放行）+ 15 天前上市（拦截）+ NaN（缺数据，放行）
    old = (today - dt.timedelta(days=90)).strftime("%Y-%m-%d")
    recent = (today - dt.timedelta(days=15)).strftime("%Y-%m-%d")
    # 数字格式：8 天前上市（拦截）——今天 20261205-20261128=77 天，整数相减会虚增成放行
    eight_ago = (today - dt.timedelta(days=8)).strftime("%Y%m%d")
    s = pd.Series([old, recent, None, eight_ago])
    days = listing_days(s)
    keep = days.isna() | (days >= 60)
    assert keep.tolist() == [True, False, True, False]
    # 同一自然日上市 → 0 天（整数相减旧逻辑得到 0 天但跨月跨年会虚增）
    d_int = listing_days(pd.Series([int(today.strftime("%Y%m%d"))]))
    assert d_int.iloc[0] == 0


def _force_manifest_ts(cfg, day, hms: str):
    """把当日 manifest 的 updated_at 固定为某时刻（北京，带时区）。

    is_fresh 有"北京时间 09:45 之后 + 距今 ≤1h"的硬门槛，直接依赖挂钟——测试必须
    注入固定时间戳，否则早上 09:45 前跑 pytest 必红（test_v3 已示范，这里两条漏了）。
    """
    import json as _json
    p = dailydb.manifest_path(cfg, day)
    m = _json.load(open(p, encoding="utf-8"))
    m["updated_at"] = f"{dt.date.today().isoformat()}T{hms}+08:00"
    with open(p, "w", encoding="utf-8") as f:
        _json.dump(m, f, ensure_ascii=False)


def _now_bj(hh: int = 10, mm: int = 30) -> dt.datetime:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).replace(
        hour=hh, minute=mm, second=0, microsecond=0)


def test_dailydb_roundtrip_fresh(tmp_path):
    cfg = _cfg(str(tmp_path))
    day = dt.date.today().strftime("%Y%m%d")
    snap = pd.DataFrame({"code": ["600519"], "score": [1.0]})
    top = pd.DataFrame({"code": ["600519"], "rank": [1], "score_adj": [1.2]})
    deep = pd.DataFrame({"code": ["600519"], "chip_adj": [0.4]})
    meta = {"source": "eastmoney", "universe": "x", "degraded": False}
    bt = {"ok": True, "days": 5}
    dailydb.save_day(cfg, day, snapshot=snap, top=top, deep=deep, meta=meta, backtest=bt)
    _force_manifest_ts(cfg, day, "10:00:00")
    assert dailydb.is_fresh(cfg, day, now_bj=_now_bj(10, 30)) is True
    out = dailydb.load_day(cfg, day)
    assert list(out["top"]["code"]) == ["600519"]
    assert out["deep"]["chip_adj"].iloc[0] == 0.4
    assert out["meta"]["source"] == "eastmoney"
    assert out["backtest"]["days"] == 5
    # 读回 top/deep 时 code 保持字符串（含前导零）
    assert str(out["top"]["code"].iloc[0]) == "600519"


def test_dailydb_not_fresh_when_failed_or_wrong_source(tmp_path):
    cfg = _cfg(str(tmp_path))
    day = dt.date.today().strftime("%Y%m%d")
    dailydb.mark_status(cfg, day, "failed", "eastmoney", {}, "")
    assert dailydb.is_fresh(cfg, day) is False
    dailydb.mark_status(cfg, day, "success", "sina", {}, "")
    assert dailydb.is_fresh(cfg, day) is False   # 非东财来源不算新鲜


def test_apply_deep_adj_merges_and_ranks(tmp_path):
    cfg = _cfg(str(tmp_path))
    cfg.top_n = 2
    cand = pd.DataFrame({
        "code": ["600519", "000001", "300750"],
        "score": [3.0, 2.0, 1.0],
        "f_industry": [0.5, 0.0, 0.0],
    })
    deep = pd.DataFrame({
        "code": ["600519", "300750"],
        "fund_bonus": [0.5, 0.0], "chip_adj": [0.4, -0.2], "pattern_adj": [0.3, 0.0],
    })
    top, deep_disp = apply_deep_adj(cand, deep, cfg)
    # 600519: score3 + 行业0.5 + 基金0.5 + 筹码0.4 + 形态0.3 = 4.7
    # 300750: 1.0 + 0 + 0 -0.2 + 0 = 0.8
    # 000001(缺深检): 2.0 + 0 + 0 = 2.0 → 排第2
    assert top.iloc[0]["code"] == "600519"
    assert top.iloc[0]["score_adj"] == pytest.approx(4.7)
    assert top.iloc[1]["code"] == "000001"          # 缺深检 code 加成归 0，未崩
    assert set(top["code"]) == {"600519", "000001"}  # top_n=2
    assert len(deep_disp) == 1 and deep_disp.iloc[0]["code"] == "600519"
    # deep_disp 并入精调分列（deepbt 检验 score_adj 排序有效性用）
    assert deep_disp.iloc[0]["score_adj"] == pytest.approx(4.7)
    assert deep_disp.iloc[0]["score"] == pytest.approx(3.0)
    assert deep_disp.iloc[0]["rank"] == 1


def test_apply_deep_adj_deep_disp_gets_score_cols(tmp_path):
    """深检存档需要带 score/score_adj/rank——deep_check 原始表没有，apply_deep_adj 负责并入。"""
    from ashare_quant.history import DEEP_COLS
    assert {"score", "score_adj", "rank"}.issubset(DEEP_COLS)
    cfg = _cfg(str(tmp_path))
    cfg.top_n = 2
    cand = pd.DataFrame({
        "code": ["600519", "000001"],
        "score": [3.0, 2.0],
        "score_adj": [3.0, 2.0],
        "rank": [1, 2],
        "f_industry": [0.0, 0.0],
    })
    deep = pd.DataFrame({"code": ["600519"], "fund_bonus": [0.0],
                         "chip_adj": [0.0], "pattern_adj": [0.0]})
    _, deep_disp = apply_deep_adj(cand, deep, cfg)
    assert deep_disp.iloc[0]["score"] == 3.0
    assert deep_disp.iloc[0]["score_adj"] == 3.0
    assert deep_disp.iloc[0]["rank"] == 1


def test_load_history_excludes_deep_snapshots(tmp_path):
    """deep_<day>.csv 是深检信号存档（无 price/score 列），不能混进回测长表——
    否则 date.nunique() 虚增、fwd 收益被 NaN 行污染、list_available_days 把 deep 文件当交易日。"""
    from ashare_quant.history import (list_available_days, load_history,
                                      save_deep_snapshot, save_snapshot)
    cfg = _cfg(str(tmp_path))
    snap = pd.DataFrame({
        "code": ["600519", "000001"], "name": ["贵州茅台", "平安银行"],
        "price": [1500.0, 10.0], "score": [1.5, -0.2],
    })
    save_snapshot(snap, cfg, "20261201")
    deep = pd.DataFrame({
        "code": ["600519"], "name": ["贵州茅台"],
        "price": [1500.0], "score": [1.5], "score_adj": [1.8], "rank": [1],
    })
    save_deep_snapshot(deep, cfg, "20261201")
    h = load_history(cfg)
    assert len(h) == 2                     # 只有快照行，deep 行不混入
    assert h["date"].nunique() == 1        # days 不虚增
    assert list_available_days(cfg) == ["20261201"]


def test_deep_bs_one_builds_signals(monkeypatch):
    cfg = Config()
    cfg.dailydb_dir = "unused"
    k = _kline(n=320, uptrend=True)
    monkeypatch.setattr("ashare_quant.deep_bs.bs.fetch_kline", lambda code, days=520: k)
    monkeypatch.setattr("ashare_quant.deep_bs.bs.fetch_quality",
                        lambda code: {"roe": 15.0, "gross_margin": 40.0, "np_yoy": 20.0})
    d = _deep_one_bs("600519", "贵州茅台", cfg)
    assert d is not None
    assert d["code"] == "600519" and d["name"] == "贵州茅台"
    assert d["tech_ok"] is True and d["chip_ok"] is True
    assert d["fund_ok"] is True
    assert "pattern_yearly" in d and "pattern_platform" in d
    assert "pattern_adj" in d and "chip_adj" in d
    assert "buy" in d and "stop" in d and d["stop"] < d["buy"]
    assert d["badges"] and d["rec"] in ("优选·形态买点✓", "优选·可分批观察", "趋势向上·等回踩", "一般·观望", "质地好·等买点")
    # baostock 无经营现金/净利 → cash_ratio None → quality_ok False → 不强推"优选·形态"
    assert d["cash_ratio"] is None


def test_deep_bs_serial_deadline(tmp_path, monkeypatch):
    cfg = Config()
    cfg.dailydb_dir = os.path.join(str(tmp_path), "dailydb")
    k = _kline(n=320, uptrend=True)
    monkeypatch.setattr("ashare_quant.deep_bs.bs.fetch_kline", lambda code, days=520: k)
    monkeypatch.setattr("ashare_quant.deep_bs.bs.fetch_quality",
                        lambda code: {"roe": 15.0, "gross_margin": 40.0, "np_yoy": 20.0})
    cand = pd.DataFrame({"code": ["600519", "000001", "300750"], "name": ["a", "b", "c"]})
    out = deep_check_from_baostock(cand, cfg, deadline=300.0)
    assert len(out) == 3              # 全部成功（mock 即时返回）
    assert list(out["code"]) == ["600519", "000001", "300750"]


def test_dailydb_prune_old_keeps_only_today(tmp_path):
    cfg = _cfg(str(tmp_path))
    day = dt.date.today().strftime("%Y%m%d")
    old = "20260101"
    for d in (old, day):
        os.makedirs(os.path.join(cfg.dailydb_dir, d), exist_ok=True)
    dailydb.prune_old(cfg, day)
    assert os.path.isdir(os.path.join(cfg.dailydb_dir, day))
    assert not os.path.exists(os.path.join(cfg.dailydb_dir, old))


def test_dailydb_load_snapshot_roundtrip(tmp_path):
    cfg = _cfg(str(tmp_path))
    day = dt.date.today().strftime("%Y%m%d")
    snap = pd.DataFrame({"code": ["000498"], "score": [1.0]})
    dailydb.save_day(cfg, day, snapshot=snap, top=snap, deep=None, meta={}, backtest={})
    loaded = dailydb.load_snapshot(cfg, day)
    assert list(loaded["code"]) == ["000498"]             # 前导零保留
    assert dailydb.load_snapshot(cfg, "20300101").empty    # 不存在返回空表


def test_run_from_db_deep_fill_when_empty(tmp_path, monkeypatch):
    """库快照新鲜但深检为空 → _run_from_db 用 baostock 补深检并重排（print_top_only 分支）。"""
    from ashare_quant import cli
    cfg = _cfg(str(tmp_path))
    day = dt.date.today().strftime("%Y%m%d")
    snap = pd.DataFrame({
        "code": ["600519", "000498"], "name": ["茅台", "路桥"],
        "industry": ["白酒", "基建"], "price": [1500.0, 6.5], "pct": [1.0, 0.5],
        "ret_60": [8.0, 5.0], "roe": [30.0, 15.0], "np_yoy": [15.0, 20.0],
        "gross_margin": [90.0, 12.0], "pe": [30.0, 8.0], "pb": [8.0, 1.1],
        "floatcap": [2e10, 8e8], "turnover": [0.5, 2.0], "score": [3.0, 1.0],
        "score_adj": [3.0, 1.0], "rank": [1, 2], "f_industry": [0.5, 0.0],
    })
    dailydb.save_day(cfg, day, snapshot=snap, top=snap, deep=None,
                     meta={"source": "eastmoney", "universe": "x", "degraded": False},
                     backtest={"ok": False, "days": 0})
    _force_manifest_ts(cfg, day, "10:00:00")
    assert dailydb.is_fresh(cfg, day, now_bj=_now_bj(10, 30)) is True
    # mock 补深检：给出一行
    fake_deep = pd.DataFrame({"code": ["600519"], "name": ["茅台"], "buy": [1480.0],
                              "stop": [1406.0], "ma20": [1495.5], "main_cost": [1470.25],
                              "chip_adj": [0.4], "pattern_adj": [0.3],
                              "rec": ["优选·形态买点✓"], "badges": ["多头排列"]})
    monkeypatch.setattr("ashare_quant.cli.deep_check_from_baostock", lambda c, cfg2: fake_deep)
    out = cli._run_from_db(day, cfg, print_top_only=True)
    assert list(out["code"]) == ["600519", "000498"]       # print_top_only 只打印，不崩


def test_run_repulls_eastmoney_when_not_fresh(monkeypatch):
    """dispatch 但当日东财数据未落库 → 先 fast 重拉东财，成功则按现流程从库渲染。"""
    from ashare_quant import cli
    calls = {}
    monkeypatch.setattr("ashare_quant.cli.dailydb.is_fresh", lambda cfg, day: False)
    monkeypatch.setattr("ashare_quant.cli.dailydb.load_manifest", lambda cfg, day: None)
    monkeypatch.setattr("ashare_quant.cli.pull.pull",
                        lambda cfg, **kw: calls.update(kw) or 0)
    fake_top = pd.DataFrame({"code": ["600519"], "rank": [1]})
    monkeypatch.setattr("ashare_quant.cli._run_from_db",
                        lambda day, cfg, print_top_only: fake_top)
    out = cli._run(print_top_only=False)
    assert calls.get("fast") is True            # 保险重拉必须是 fast 模式（快速判死）
    assert list(out["code"]) == ["600519"]      # 重拉成功 → _run_from_db 渲染


def test_run_repull_failure_falls_to_degraded(monkeypatch):
    """重拉东财失败（rc!=0）→ 不调用 _run_from_db，按现流程走降级路径（新浪）。"""
    from ashare_quant import cli
    calls = {"pull": 0, "db": 0}
    monkeypatch.setattr("ashare_quant.cli.dailydb.is_fresh", lambda cfg, day: False)
    monkeypatch.setattr("ashare_quant.cli.dailydb.load_manifest", lambda cfg, day: None)
    monkeypatch.setattr("ashare_quant.cli.pull.pull",
                        lambda cfg, **kw: calls.update(pull=calls["pull"] + 1) or 2)
    monkeypatch.setattr("ashare_quant.cli._run_from_db",
                        lambda day, cfg, print_top_only: calls.update(db=calls["db"] + 1))
    # 降级路径第一步抓快照——让它抛，run 应直接向上抛而非假成功
    def _boom(*a, **k):
        raise RuntimeError("网络断开")
    monkeypatch.setattr("ashare_quant.cli.fetch_market_snapshot", _boom)
    with pytest.raises(RuntimeError, match="网络断开"):
        cli._run(print_top_only=False)
    assert calls["pull"] == 1                   # 只重拉一次（fast）
    assert calls["db"] == 0                     # 重拉失败绝不走 _run_from_db


def test_run_skips_repull_for_top_command(monkeypatch):
    """top 命令（print_top_only）是轻量调试：不触发东财重拉，直接降级路径。"""
    from ashare_quant import cli
    calls = {"pull": 0}
    monkeypatch.setattr("ashare_quant.cli.dailydb.is_fresh", lambda cfg, day: False)
    monkeypatch.setattr("ashare_quant.cli.dailydb.load_manifest", lambda cfg, day: None)
    monkeypatch.setattr("ashare_quant.cli.pull.pull",
                        lambda cfg, **kw: calls.update(pull=calls["pull"] + 1) or 0)
    monkeypatch.setattr("ashare_quant.cli.fetch_market_snapshot",
                        lambda fs, fields: (pd.DataFrame(), "sina"))
    with pytest.raises(SystemExit) as ei:
        cli._run(print_top_only=True)
    assert ei.value.code == 2                   # 快照空 → 按原逻辑退出
    assert calls["pull"] == 0                   # top 命令不重拉


def test_apply_deep_adj_deep_partial(tmp_path):
    """深检部分失败/熔断时 deep 缺行（如深检 100 只只成功 N 只）：top 全输出、缺行加成归 0、deep_disp 只含深检过的。"""
    cfg = _cfg(str(tmp_path))
    cfg.top_n = 3
    cand = pd.DataFrame({
        "code": ["600519", "000001", "300750"],
        "score": [3.0, 2.0, 1.0],
        "f_industry": [0.5, 0.0, 0.0],
    })
    deep = pd.DataFrame({
        "code": ["600519", "300750"],           # 只深检了 2 只（第 3 只缺 deep 行）
        "fund_bonus": [0.5, 0.0], "chip_adj": [0.4, -0.2], "pattern_adj": [0.3, 0.0],
    })
    top, deep_disp = apply_deep_adj(cand, deep, cfg)
    assert len(top) == 3                        # 榜单宽度 = top_n（3 只全输出）
    assert len(deep_disp) == 2                  # 深检明细只含深检过的 2 只
    assert top.iloc[0]["code"] == "600519"      # score3+行业0.5+基金0.5+筹码0.4+形态0.3=4.7
    assert top.iloc[0]["score_adj"] == pytest.approx(4.7)
    # 000001 未深检：无基金/筹码/形态加成，score_adj = score + 行业加成（0）
    row = top[top["code"] == "000001"].iloc[0]
    assert row["score_adj"] == pytest.approx(2.0)
    assert row["fund_bonus"] == 0.0 and row["chip_adj"] == 0.0
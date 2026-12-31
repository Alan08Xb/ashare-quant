"""P4（2026-12-19）：K 线多源兜底 + 单只 deadline + 缺 K 线剔除 + 深检门禁 + 台账 kline_cov。

背景：东财对家用出口 IP 阵发限封（全镜像 0.1s RST），12-15 覆盖 20%、12-17/18 65%；
旧 fetch_kline 无 deadline（retries=4×10 镜像=40 次尝试），单只死票可卡十几分钟。
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from ashare_quant import cost  # noqa: F401  (确保包导入顺序稳定)
from ashare_quant import fetch, paper, quality
from ashare_quant.config import Config
from ashare_quant.factors import apply_liquidity_filter


def _today_bj():
    return pd.Timestamp(dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).date())


def _em_frame(n: int = 30, close: float = 10.0) -> pd.DataFrame:
    """东财式 K 线帧（date/close/turnover/amount），最后一天 = 今天（盘中部分成交）。"""
    # 周末跑测试时 bdate_range 的"最后一天"是周五（< 今天）→ 不会触发 amt20 剔当日，
    # 所以显式把今天那根 bar 接在最后。
    dates = list(pd.bdate_range(end=_today_bj() - pd.Timedelta(days=1), periods=n - 1)) + [_today_bj()]
    return pd.DataFrame({
        "date": dates,
        "close": np.linspace(close, close * 1.2, n),
        "turnover": np.full(n, 2.0),
        "amount": np.full(n, 1e8),
    })


def test_rec_stats_turnover_and_amt20_excludes_today():
    """_rec_stats：turnover20=近20日均值；amt20 剔除当日 bar（盘中部分成交会低估）。"""
    k = _em_frame(30)
    k.loc[k.index[-1], "amount"] = 1e13          # 今天的异常值必须被剔除
    idx = pd.to_datetime(k["date"])
    rec = fetch._rec_stats(pd.Series(k["close"].values, index=idx),
                           pd.Series(k["turnover"].values, index=idx),
                           pd.Series(k["amount"].values, index=idx), 20)
    assert rec is not None
    assert rec["turnover20"] == pytest.approx(2.0)
    assert rec["turnover5"] == pytest.approx(2.0)
    assert rec["amt20"] == pytest.approx(1e8)     # 没被今天的 1e13 污染
    assert rec["absr20"] >= 0
    assert len(rec["close"]) == 30


def test_rec_stats_needs_min_history():
    k = _em_frame(8)
    idx = pd.to_datetime(k["date"])
    rec = fetch._rec_stats(pd.Series(k["close"].values, index=idx),
                           pd.Series(k["turnover"].values, index=idx),
                           pd.Series(k["amount"].values, index=idx), 20)
    assert rec is not None and "turnover20" in rec and "absr20" not in rec


def test_fetch_kline_passes_deadline_and_single_retry(monkeypatch):
    """fetch_kline 必须把 deadline / retries=1 传给 _get_json（旧实现 40 次尝试无上限）。"""
    seen = {}

    def fake_get_json(url, params, **kw):
        seen.update(kw)
        return {"data": {"klines": []}}

    monkeypatch.setattr(fetch, "_get_json", fake_get_json)
    fetch.fetch_kline("600519", "20260101", "20260201", deadline=8.0)
    assert seen.get("deadline") == 8.0
    assert seen.get("retries") == 1
    assert seen.get("alt_urls") == fetch.KLINE_MIRRORS


def test_pool_chain_baostock_when_tencent_and_sina_down(monkeypatch):
    """腾讯/新浪都拿不到 → 落到 baostock 补齐，by_source 记全 4 个源。

    2026-12-28 起源序 tencent → sina → baostock → eastmoney（不再先打 push2）。
    """
    def blocked(*a, **k):
        raise fetch.SourceBlockedError("腾讯 WAF 501")

    def fake_bs(code, beg, end, window=20):
        return {"close": pd.Series([10.0, 11.0], index=pd.bdate_range(end=_today_bj(), periods=2)),
                "turnover20": 1.5, "amt20": 8e7}

    monkeypatch.setattr(fetch, "fetch_tencent_kline_stats", blocked)
    monkeypatch.setattr(fetch, "fetch_sina_kline_stats", lambda *a, **k: None)
    monkeypatch.setattr(fetch, "fetch_bs_kline_stats", fake_bs)
    info: dict = {}
    out = fetch.fetch_pool_kline_stats(["600519", "000001"], "20260101", "20260201",
                                       concurrency=2, deadline=20, bs_budget=5,
                                       use_fallback=True, info=info,
                                       src_order="tencent,sina,baostock")
    assert set(out) == {"600519", "000001"}
    assert info["by_source"] == {"tencent": 0, "sina": 0, "baostock": 2, "eastmoney": 0}
    assert info["covered"] == 2 and info["total"] == 2


def test_pool_chain_tencent_primary_gives_turnover(monkeypatch):
    """腾讯 newfqkline 是主源：一只就覆盖，且 turnover20 靠它拿到（不再只有 close）。"""
    idx = pd.bdate_range(end=_today_bj(), periods=25)

    def fake_tx(code, beg, end, window=20):
        return {"close": pd.Series(np.linspace(9, 10, 25), index=idx),
                "turnover20": 2.2, "turnover5": 2.0, "amt20": 1.2e8}

    monkeypatch.setattr(fetch, "fetch_tencent_kline_stats", fake_tx)
    monkeypatch.setattr(fetch, "fetch_sina_kline_stats",
                        lambda *a, **k: pytest.fail("主源成功不该再打新浪"))
    info: dict = {}
    out = fetch.fetch_pool_kline_stats(["600519"], "20260101", "20260201",
                                       concurrency=1, deadline=20,
                                       info=info, src_order="tencent,sina")
    assert "600519" in out and out["600519"]["turnover20"] == pytest.approx(2.2)
    assert info["by_source"]["tencent"] == 1 and info["by_source"]["sina"] == 0


def test_pool_chain_sina_uses_float_shares(monkeypatch):
    """腾讯挂了退新浪：shares（流通股本）透传给新浪源，换手靠它折算。"""
    seen = {}

    def fake_tx(*a, **k):
        raise fetch.SourceBlockedError("WAF")

    def fake_sina(code, beg, end, window=20, shares=None):
        seen["shares"] = shares
        idx = pd.bdate_range(end=_today_bj(), periods=25)
        return {"close": pd.Series(np.linspace(9, 10, 25), index=idx),
                "turnover20": 1.1, "amt20": 5e7}

    monkeypatch.setattr(fetch, "fetch_tencent_kline_stats", fake_tx)
    monkeypatch.setattr(fetch, "fetch_sina_kline_stats", fake_sina)
    info: dict = {}
    out = fetch.fetch_pool_kline_stats(["600519"], "20260101", "20260201",
                                       concurrency=1, deadline=20, info=info,
                                       shares={"600519": 1.2e9},
                                       src_order="tencent,sina")
    assert seen["shares"] == pytest.approx(1.2e9)
    assert out["600519"]["turnover20"] == pytest.approx(1.1)
    assert info["by_source"] == {"tencent": 0, "sina": 1, "baostock": 0, "eastmoney": 0}


def test_pool_early_abort_on_total_block(monkeypatch):
    """东财整片限封（每只 8s 才判死）：连续失败就退出该源，不再把 60 只白跑满预算。"""
    calls = {"n": 0}

    def dead(code, *a, **k):
        calls["n"] += 1
        import time as _t
        _t.sleep(0.03)          # 模拟真实失败耗时（缩短版），否则线程池早把 60 只全跑完了
        raise fetch.Push2RateLimitError("限流")

    monkeypatch.setattr(fetch, "fetch_eastmoney_kline_stats", dead)
    monkeypatch.setattr(fetch, "fetch_bs_kline_stats",
                        lambda *a, **k: {"close": pd.Series([1.0], index=[_today_bj()]),
                                         "turnover20": 1.0})
    codes = [f"{600000 + i:06d}" for i in range(60)]
    info: dict = {}
    out = fetch.fetch_pool_kline_stats(codes, "20260101", "20260201", concurrency=5,
                                       deadline=60, bs_budget=10, info=info,
                                       src_order="eastmoney,baostock")
    assert calls["n"] < 50                      # 提前退出，没把 60 只全打一遍
    assert info["by_source"]["eastmoney"] == 0
    assert info["covered"] == 60                # baostock 把缺口补齐


def test_tencent_row_order_maps_close(monkeypatch):
    """腾讯 qfqday 行顺序 date, open, close, high, low, volume（实测对得上 baostock）。"""
    class _R:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": {"sh600025": {"qfqday": [
                ["2026-12-17", "11.40", "11.50", "11.60", "11.30", "200000"],
                ["2026-12-18", "11.51", "11.57", "11.74", "11.47", "310847"],
            ]}}}

    monkeypatch.setattr(fetch.requests, "get", lambda *a, **k: _R())
    k = fetch.fetch_tencent_kline("600025", "20261201", "20261219")
    assert len(k) == 2
    assert k["close"].iloc[-1] == pytest.approx(11.57)
    assert k["high"].iloc[-1] == pytest.approx(11.74)


def _liq_df(turnovers) -> pd.DataFrame:
    n = len(turnovers)
    return pd.DataFrame({
        "code": [f"{600000 + i:06d}" for i in range(n)],
        "turnover20": turnovers,
        "amt20": [1e9] * n,
        "absr20": [2.0] * n,
    })


def test_kline_required_drops_missing_when_coverage_ok():
    cfg = Config()
    cfg.kline_required = True
    cfg.kline_required_min_cov = 0.5
    # 8/10 有 K 线（覆盖 80%）→ 缺的 2 只剔掉
    d = _liq_df([2.0] * 8 + [np.nan] * 2)
    out = apply_liquidity_filter(d, cfg)
    assert len(out) == 8 and out["turnover20"].notna().all()


def test_kline_required_skips_when_coverage_low():
    """全源熔断日覆盖 <50%：不剔（否则池子被清空），走报告红条/degraded。"""
    cfg = Config()
    cfg.kline_required = True
    cfg.kline_required_min_cov = 0.5
    d = _liq_df([2.0] * 2 + [np.nan] * 18)
    out = apply_liquidity_filter(d, cfg)
    assert len(out) == 20


def test_deep_gate_defaults():
    cfg = Config()
    assert cfg.deep_min_ratio == pytest.approx(0.8)
    assert cfg.deep_min_cov == pytest.approx(0.5)
    assert cfg.kline_fallback is True
    assert cfg.kline_call_deadline > 0 and cfg.kline_bs_budget > 0


def test_ledger_records_kline_cov(tmp_path):
    cfg = Config()
    cfg.paper_dir = str(tmp_path / "paper")
    cfg.paper_enabled = True
    top = pd.DataFrame([{"code": "600519", "name": "贵州茅台", "rank": 1, "score": 1.0,
                         "score_adj": 1.1, "weight": 0.02, "price": 1400.0, "amt20": 5e9}])
    n = paper.record_day(cfg, "20261219", top, bench_code="csi500", bench_close=1.0,
                         wfp="w", kline_cov=0.655)
    assert n == 1
    led = paper.load_ledger(cfg)
    assert "kline_cov" in led.columns
    assert led.loc[0, "kline_cov"] == pytest.approx(0.655)


def test_quality_record_kline_updates_hist_row(tmp_path):
    cfg = Config()
    cfg.static_dir = str(tmp_path / "static")
    diag = {"verdict": "ok", "warns": [], "metrics": {
        "date": "20261219", "rows": 100, "price_missing": 0.0, "stopped": 0, "pe_le0": 0.1,
        "pct_outlier": 0, "px_chk_fail": 0, "ind_n": 30, "miss": {}, "med": {}}}
    quality.record(cfg, "20261219", diag)
    quality.record_kline(cfg, "20261219", 0.97)
    h = quality.load_hist(cfg)
    assert "kline_cov" in h.columns
    assert float(h.loc[h["date"].astype(str) == "20261219", "kline_cov"].iloc[0]) == pytest.approx(0.97)

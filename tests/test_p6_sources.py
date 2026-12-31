"""P6（2026-12-28）：摆脱 push2 —— 腾讯批量行情/新 K 线 + 东财 datacenter 拼装快照。

实测依据见技能 ashare-quant references/push2-free-sources.md。
"""

from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd
import pytest

from ashare_quant import benchmark, dailydb, fetch, pull
from ashare_quant.config import Config


def _tx_line(code="000001", name="平安银行", price="12.03", prev="12.06", pct="-0.25"):
    """构造一条 88 段腾讯行情串（下标与实测 qt.gtimg.cn 输出一致）。"""
    v = [""] * 88
    v[0] = "51"
    v[1] = name
    v[2] = code
    v[3] = price
    v[4] = prev
    v[30] = "20261228112027"
    v[32] = pct
    v[33] = "12.09"
    v[34] = "11.97"
    v[36] = "478223"
    v[37] = "57550"        # 成交额(万元)
    v[38] = "0.25"         # 换手%
    v[39] = "5.37"         # PE(TTM)
    v[43] = "1.00"         # 振幅%
    v[44] = "2334.50"      # 流通市值(亿)
    v[45] = "2334.53"      # 总市值(亿)
    v[46] = "0.49"         # PB
    v[49] = "0.91"         # 量比
    v[52] = "4.47"         # 市盈(动)
    return f'v_sz{code}="' + "~".join(v) + '";'


def test_parse_tencent_quote_fields_and_units():
    df = fetch.parse_tencent_quote(_tx_line() + "\n" + _tx_line(code="600519", name="贵州茅台"))
    assert len(df) == 2
    r = df.set_index("code").loc["000001"]
    assert r["name"] == "平安银行"
    assert r["price"] == pytest.approx(12.03)
    assert r["prev_close"] == pytest.approx(12.06)
    assert r["pct"] == pytest.approx(-0.25)
    assert r["amount"] == pytest.approx(57550 * 1e4)      # 万元 → 元
    assert r["mktcap"] == pytest.approx(2334.53 * 1e8)    # 亿 → 元
    assert r["floatcap"] == pytest.approx(2334.50 * 1e8)
    assert r["pb"] == pytest.approx(0.49)
    assert r["pe"] == pytest.approx(4.47)                 # 市盈(动) = 东财 f9 口径
    assert r["vol_ratio"] == pytest.approx(0.91)
    assert r["turnover"] == pytest.approx(0.25)
    assert r["amplitude"] == pytest.approx(1.00)


def test_tencent_symbol_prefix():
    assert fetch.tencent_symbol("600519") == "sh600519"
    assert fetch.tencent_symbol("000001") == "sz000001"
    assert fetch.tencent_symbol("300750") == "sz300750"
    assert fetch.tencent_symbol("920001") == "bj920001"    # 北交所新代码段
    assert fetch.tencent_symbol("430047") == "bj430047"
    assert fetch._is_a_code("600519") and fetch._is_a_code("000001")
    assert not fetch._is_a_code("920001")                   # 默认排除北交所
    assert fetch._is_a_code("920001", incl_bj=True)


def test_parse_tencent_newkline_rows_9col_and_6col():
    rows = [
        ["2026-12-24", "11.50", "11.60", "11.70", "11.40", "200000", {}, "0.56", "127058.59", ""],
        ["2026-12-25", "11.60", "11.57", "11.74", "11.47", "310847", {}, "0.74", "169670.29", ""],
        ["2026-12-26", "11.57", "11.50", "11.60", "11.45", "100000"],   # 老式 6 段行
    ]
    k = fetch._parse_tencent_kline_rows(rows, "20261201", "20261231")
    assert len(k) == 3
    assert k["close"].iloc[-1] == pytest.approx(11.50)
    assert k["turnover"].iloc[0] == pytest.approx(0.56)
    assert k["amount"].iloc[0] == pytest.approx(127058.59 * 1e4)   # 万元 → 元
    assert pd.isna(k["turnover"].iloc[-1])                          # 6 段行缺换手
    assert k["pct"].iloc[1] == pytest.approx((11.57 / 11.60 - 1) * 100, abs=1e-6)
    # 时间窗过滤
    k2 = fetch._parse_tencent_kline_rows(rows, "20261225", "20261231")
    assert len(k2) == 2


def test_tencent_kline_waf_blocks_host_and_switches(monkeypatch):
    """第一个域名 501 → 拉黑它、换第二个域名拿到数据；两域名都被拉黑 → SourceBlockedError。"""
    calls = {"n": 0}

    class _R:
        def __init__(self, code, text=None, js=None):
            self.status_code = code
            self.text = text or ""
            self._js = js or {}

        def json(self):
            return self._js

    def fake_get(url, params=None, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _R(501, text="<html>waf.tencent.com/501page</html>")
        return _R(200, js={"data": {"sz000001": {"qfqday": [
            ["2026-12-25", "12.05", "12.06", "12.13", "12.01", "800925.00", {}, "0.41", "96821.23", ""],
        ]}}})

    monkeypatch.setattr(fetch, "_TX_HOST_BLOCKED", {})
    monkeypatch.setattr(fetch.requests, "get", fake_get)
    monkeypatch.setattr(fetch, "_kline_throttle", lambda name: None)
    k = fetch.fetch_kline_tencent_new("000001", "20261201", "20261231")
    assert len(k) == 1 and k["close"].iloc[0] == pytest.approx(12.06)
    assert fetch.TENCENT_NEWKLINE_URLS[0] in fetch._TX_HOST_BLOCKED
    # 两域名都在冷却 → 立刻 SourceBlockedError（不再打网络）
    n0 = calls["n"]
    monkeypatch.setattr(fetch, "_TX_HOST_BLOCKED",
                        {h: 9e18 for h in fetch.TENCENT_NEWKLINE_URLS})
    with pytest.raises(fetch.SourceBlockedError):
        fetch.fetch_kline_tencent_new("000001", "20261201", "20261231")
    assert calls["n"] == n0


def test_sina_kline_stats_turnover_from_float_shares(monkeypatch):
    idx = pd.bdate_range(end="2026-12-25", periods=25)
    k = pd.DataFrame({"date": idx, "close": np.full(25, 10.0),
                      "volume": np.full(25, 8e7)})        # 新浪 volume 单位=股
    monkeypatch.setattr(fetch, "fetch_kline_sina", lambda *a, **k2: k)
    rec = fetch.fetch_sina_kline_stats("000001", "20261101", "20261231",
                                       shares=19.4e9)
    assert rec["turnover20"] == pytest.approx(8e7 / 19.4e9 * 100, rel=1e-6)
    assert rec["amt20"] == pytest.approx(8e8)
    # 没给流通股本 → 换手缺（下游 KLINE_REQUIRED 接管），仍给 close/absr20
    rec2 = fetch.fetch_sina_kline_stats("000001", "20261101", "20261231", shares=None)
    assert "turnover20" not in rec2 and "close" in rec2


def test_snapshot_composite_columns_and_merge(monkeypatch, tmp_path):
    cfg = Config()
    cfg.incl_bj = False
    val = pd.DataFrame({
        "SECURITY_CODE": ["000001", "600519", "920001"],
        "SECURITY_NAME_ABBR": ["平安银行", "贵州茅台", "北交所股"],
        "BOARD_NAME": ["银行Ⅱ", "白酒Ⅱ", "通用设备"],
        "FREE_SHARES_A": [1.94e10, 1.256e9, 1e8],
        "CLOSE_PRICE": [12.06, 1531.49, 10.0],
        "TRADE_DATE": ["2026-12-25 00:00:00"] * 3,
    })
    # 拼装要求 ≥1000 只（防半截表）；补齐到 1003 行，另 1000 只会被腾讯行情 mock 漏掉
    pad = pd.DataFrame({
        "SECURITY_CODE": [f"{300000 + i:06d}" for i in range(1000)],
        "SECURITY_NAME_ABBR": ["x"] * 1000,
        "BOARD_NAME": ["通用设备"] * 1000,
        "FREE_SHARES_A": [1e8] * 1000,
        "CLOSE_PRICE": [10.0] * 1000,
        "TRADE_DATE": ["2026-12-25 00:00:00"] * 1000,
    })
    val = pd.concat([val, pad], ignore_index=True)
    monkeypatch.setattr(fetch, "fetch_emdc_valuation", lambda *a, **k: val)
    q = pd.DataFrame({
        "code": ["000001", "600519"], "name": ["平安银行", "贵州茅台"],
        "price": [12.03, 1526.4], "prev_close": [12.06, 1531.49], "pct": [-0.25, -0.33],
        "amplitude": [1.0, 1.9], "turnover": [0.25, 0.15], "pe": [4.47, 22.1],
        "vol_ratio": [0.91, 1.37], "pb": [0.49, 7.95], "mktcap": [2.34e12, 1.9e12],
        "floatcap": [2.34e12, 1.9e12], "amount": [5.7e8, 2.89e9],
    })
    monkeypatch.setattr(fetch, "fetch_quote_tencent", lambda codes: q)
    monkeypatch.setattr(fetch, "_fundamentals_asof", lambda cfg, day: pd.DataFrame({
        "code": ["000001"], "roe": [8.07], "np_yoy": [2.2], "revenue_yoy": [2.4],
        "gross_margin": [np.nan], "net_profit": [3.9e10], "revenue": [1.03e11],
        "debt": [91.0], "total_assets": [5.7e12],
    }))
    monkeypatch.setattr(fetch, "fetch_emdc_recent_ipos", lambda *a, **k: {"600519": "20010827"})

    snap = fetch.fetch_snapshot_composite(cfg, "20261228")
    assert set(snap["code"]) == {"000001", "600519"}            # 920001 被 excl_bj 滤掉
    for c in ("price", "pct", "amount", "amplitude", "turnover", "pe", "vol_ratio", "pb",
              "mktcap", "floatcap", "prev_close", "industry", "roe", "np_yoy",
              "revenue_yoy", "gross_margin", "net_profit", "revenue", "debt",
              "total_assets", "ret_60", "ret_ytd", "ipo_date", "name", "float_shares"):
        assert c in snap.columns, c
    r = snap.set_index("code").loc["000001"]
    assert r["industry"] == "银行Ⅱ"
    assert r["roe"] == pytest.approx(8.07)
    assert r["debt"] == pytest.approx(91.0)
    assert r["ipo_date"] is None or pd.isna(r["ipo_date"])      # 老股无 ipo_date
    r2 = snap.set_index("code").loc["600519"]
    assert r2["ipo_date"] == "20010827"
    assert pd.isna(r2["roe"])                                   # 无财务 → NaN，不报错
    assert r2["ret_60"] is None or pd.isna(r2["ret_60"])        # pull 侧用 K 线补


def test_fundamentals_asof_takes_latest_report_le_day(tmp_path):
    from ashare_quant import pit
    cfg = Config()
    cfg.static_dir = str(tmp_path)
    df = pd.DataFrame({
        "code": ["600519", "600519", "000001"],
        "report_date": ["2025-12-31", "2026-09-30", "2026-09-30"],
        "notice_date": ["2026-04-02", "2026-10-24", "2026-10-24"],
        "roe": [30.0, 27.5, 8.07], "np_yoy": [10.0, 11.0, 2.2],
        "revenue_yoy": [8.0, 9.0, 2.4], "gross_margin": [91.0, 91.5, np.nan],
        "net_profit": [9.0e10, 7.0e10, 3.9e10], "revenue": [1.7e11, 1.2e11, 1.03e11],
        "debt": [20.0, 19.0, 91.0], "total_assets": [2.8e11, 2.9e11, 5.7e12],
        "bps": [190.0, 200.0, 24.5], "eps": [60.0, 50.0, 1.9],
        "as_of": ["2026-12-27"] * 3,
    })
    df.to_csv(pit.fin_path(cfg), index=False)
    f = fetch._fundamentals_asof(cfg, "20261228")
    assert len(f) == 2
    r = f.set_index("code").loc["600519"]
    assert r["roe"] == pytest.approx(27.5)                     # 取最新一期
    assert fetch._fundamentals_asof(cfg, "20250601").empty     # 报告期晚于 as-of → 不取


def test_ret60_from_closes():
    s = pd.Series(np.arange(1, 66, dtype=float))               # 65 个点，末值 65
    m = pull._ret60_from_closes({"600519": s, "000001": pd.Series([1.0, 2.0])})
    assert m["600519"] == pytest.approx((65 / 5 - 1) * 100)     # -61 元素 = 5
    assert "000001" not in m                                    # 不够 61 根 → 不给


def test_is_fresh_accepts_eastmoney_mix(tmp_path):
    cfg = Config()
    cfg.dailydb_dir = str(tmp_path)
    cfg.fresh_window_hours = 1
    cfg.fresh_after_bj = "09:45"
    now = dt.datetime(2026, 12, 28, 10, 30, tzinfo=dt.timezone(dt.timedelta(hours=8)))
    day = "20261228"

    def _write(src):
        p = dailydb.manifest_path(cfg, day)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"date": day, "status": "success", "source": src,
                       "updated_at": "2026-12-28T10:05:00+08:00", "universe": "x"}, f)

    assert dailydb.is_full_source("eastmoney_mix")
    _write("eastmoney_mix")
    assert dailydb.is_fresh(cfg, day, now_bj=now) is True
    _write("sina")
    assert dailydb.is_fresh(cfg, day, now_bj=now) is False


def test_snapshot_with_fallback_prefers_composite(monkeypatch):
    cfg = Config()
    df = pd.DataFrame({"code": ["000001"], "price": [10.0]})
    monkeypatch.setattr(pull.pit, "refresh", lambda cfg: pd.DataFrame())
    monkeypatch.setattr(pull, "fetch_snapshot_composite", lambda cfg, day, **k: df)
    monkeypatch.setattr(pull, "_eastmoney_snapshot",
                        lambda *a, **k: pytest.fail("拼装源成功不该再打 clist"))
    monkeypatch.delenv("SNAPSHOT_SRC", raising=False)
    snap, source, info = pull._snapshot_with_fallback(cfg, "20261228")
    assert source == "eastmoney_mix" and len(snap) == 1
    assert info["src"] == "tencent+emdc"

    # 拼装失败 → 回退 clist
    def boom(*a, **k):
        raise fetch.SourceBlockedError("tencent down")

    monkeypatch.setattr(pull, "fetch_snapshot_composite", boom)
    monkeypatch.setattr(pull, "_eastmoney_snapshot", lambda *a, **k: df)
    snap2, source2, info2 = pull._snapshot_with_fallback(cfg, "20261228")
    assert source2 == "eastmoney" and info2["src"] == "eastmoney clist"

    # SNAPSHOT_SRC=eastmoney 强制旧路
    monkeypatch.setenv("SNAPSHOT_SRC", "eastmoney")
    _, source3, _ = pull._snapshot_with_fallback(cfg, "20261228")
    assert source3 == "eastmoney"
    monkeypatch.delenv("SNAPSHOT_SRC", raising=False)


def test_index_close_uses_tencent_first(monkeypatch):
    idx = pd.bdate_range(end="2026-12-25", periods=5)
    k = pd.DataFrame({"date": idx, "close": [6380.0, 6390.0, 6400.0, 6410.0, 6403.93]})
    monkeypatch.setattr(benchmark, "fetch_kline_tencent_new", lambda *a, **k2: k)
    s = benchmark.fetch_index_close("000905", "20261201", "20261226")
    assert len(s) == 5 and float(s.iloc[-1]) == pytest.approx(6403.93)


def test_benchmark_refresh_drops_today_partial_row(monkeypatch, tmp_path):
    """盘中 10:00 刷新的当日 bar 不能落库（否则拉取失败日会永久留下盘中假收盘）。"""
    cfg = Config()
    cfg.static_dir = str(tmp_path)
    cfg.benchmark_cache_hours = 0
    today_bj = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).date()
    idx = pd.to_datetime([today_bj - dt.timedelta(days=3), today_bj - dt.timedelta(days=1),
                          today_bj])
    monkeypatch.setattr(benchmark, "fetch_index_close",
                        lambda code, beg, end: pd.Series([6380.0, 6400.0, 9999.0], index=idx))
    benchmark.refresh(cfg, days=10, force=True)
    out = pd.read_csv(benchmark.index_path(cfg), dtype={"date": str})
    assert today_bj.strftime("%Y%m%d") not in set(out["date"].astype(str))
    one = out[out["code"].astype(str).str.zfill(6) == "000905"]
    assert len(one) == 2 and float(one["close"].max()) < 9999.0

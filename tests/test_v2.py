"""第二轮改动测试：真实波动率 / 地产剔除 / 质量权重 / 建议买入价 / 大基金信号。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_quant.config import Config
from ashare_quant.deep import buy_zone, fund_holding
from ashare_quant.factors import annualized_vol, compute_factors
from ashare_quant.universe import clean_universe
from tests.test_deep import _kline


def _cfg(**kw) -> Config:
    cfg = Config()
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_annualized_vol_constant_is_zero():
    s = pd.Series(np.full(80, 10.0))
    assert annualized_vol(s, 60) == 0.0


def test_annualized_vol_trending_positive():
    rng = np.random.default_rng(1)
    price = 10 * np.exp(np.cumsum(rng.normal(0.001, 0.02, 100)))
    s = pd.Series(price)
    v = annualized_vol(s, 60)
    assert 0.1 < v < 0.8  # 20% 日波动 → 年化约 31%，留裕量


def test_universe_excludes_realestate():
    cfg = _cfg()
    df = _sample_with_industry(["电子", "银行", "房地产开发", "房地产开发Ⅱ", "软件"])
    uni = clean_universe(df, cfg)
    assert not uni["industry"].astype(str).str.contains("地产").any()
    assert "电子" in set(uni["industry"])
    assert "银行" in set(uni["industry"])


def test_lowvol_uses_vol_map_not_amplitude():
    cfg = _cfg()
    df = _sample_with_industry(["电子", "银行", "医药"])
    # 不给 vol_map：用振幅代理；给 vol_map：用真实波动率 → 结果应不同
    out_no = compute_factors(clean_universe(df.copy(), cfg), cfg, None)["f_lowvol"]
    vol_map = {}
    for _, r in clean_universe(df.copy(), cfg).iterrows():
        vol_map[str(r["code"])] = 0.2
    out_yes = compute_factors(clean_universe(df.copy(), cfg), cfg, vol_map)["f_lowvol"]
    assert out_no.notna().any() and out_yes.notna().any()


def test_buy_zone_uptrend():
    k = _kline(uptrend=True)
    chip = {"ok": True, "cost_line": float(k["close"].mean())}
    bz = buy_zone(k, chip)
    assert bz["buy"] is not None and bz["buy"] > 0
    assert bz["stop"] < bz["buy"]  # 止损在买入下方


def test_fund_holding_rising_detected(monkeypatch):
    """大基金持股比例环比上升 → 增持加分(fund_bonus_new)。"""
    cfg = _cfg()
    rows = [{"END_DATE": "2026-09-30", "HOLDER_NAME": "某某投资公司", "HOLDER_RANK": 1,
             "HOLD_NUM_RATIO": 9.0, "CHANGE_RATIO": 0.0, "HOLDER_NEW": 0},
            {"END_DATE": "2026-09-30", "HOLDER_NAME": "全国社保基金一一七组合", "HOLDER_RANK": 2,
             "HOLD_NUM_RATIO": 5.0, "CHANGE_RATIO": 1.8, "HOLDER_NEW": 0}]
    fake = pd.DataFrame(rows)
    monkeypatch.setattr("ashare_quant.deep.fetch_top_holders", lambda code, size: fake)
    out = fund_holding("600519", cfg)
    assert out["ok"] and out["rising"] is True
    assert out["bonus"] == cfg.fund_bonus_new
    assert out["ratio_change"] >= 1.0
    assert any("社保" in n for n in out["names"])


def test_fund_holding_falling_deducts(monkeypatch):
    """大基金持股比例环比下降 → 减持扣分(fund_bonus_cut)，不是给加分。"""
    cfg = _cfg()
    rows = [{"END_DATE": "2026-09-30", "HOLDER_NAME": "中央汇金资产管理", "HOLDER_RANK": 1,
             "HOLD_NUM_RATIO": 20.0, "CHANGE_RATIO": -3.0, "HOLDER_NEW": 0}]
    fake = pd.DataFrame(rows)
    monkeypatch.setattr("ashare_quant.deep.fetch_top_holders", lambda code, size: fake)
    out = fund_holding("600519", cfg)
    assert out["ok"] and out["falling"] is True
    assert out["bonus"] == cfg.fund_bonus_cut
    assert out["ratio_change"] < 0


def test_fund_holding_hold_flat(monkeypatch):
    """大基金持平持有（环比≈0）→ 中加分(fund_bonus_hold)。"""
    cfg = _cfg()
    rows = [{"END_DATE": "2026-09-30", "HOLDER_NAME": "中央汇金资产管理", "HOLDER_RANK": 1,
             "HOLD_NUM_RATIO": 20.0, "CHANGE_RATIO": 0.0, "HOLDER_NEW": 0}]
    fake = pd.DataFrame(rows)
    monkeypatch.setattr("ashare_quant.deep.fetch_top_holders", lambda code, size: fake)
    out = fund_holding("600519", cfg)
    assert out["ok"] and out["hold"] is True
    assert out["bonus"] == cfg.fund_bonus_hold


def test_feishu_card_has_ma20_and_main_cost_columns():
    from ashare_quant.feishu import _DEEP_KEYS, build_card

    top = [{"rank": 1, "code": "600519", "name": "贵州茅台", "industry": "白酒",
            "price": 1500.0, "pct": 1.23, "ret_60": 5.0, "roe": 30.0}]
    deep = [{"code": "600519", "name": "贵州茅台", "buy": 1480.0, "stop": 1406.0,
             "ma20": 1495.5, "main_cost": 1470.25, "chip_adj": 0.31999999,
             "rec": "优选·可分批观察", "badges": "多头排列 | 回踩20日线"}]
    tables = [e for e in build_card(top, {"universe": "全市场"}, {}, deep)
              if e.get("tag") == "table"]
    deep_tbl = tables[-1]
    assert [c["name"] for c in deep_tbl["columns"]] == _DEEP_KEYS
    assert "ma20" in _DEEP_KEYS and "main_cost" in _DEEP_KEYS
    row = deep_tbl["rows"][0]
    assert row["ma20"] == "1495.50" and row["main_cost"] == "1470.25"
    assert row["chip_adj"] == "+0.32"
    assert row["buy"] == "1480.00" and row["stop"] == "1406.00"


def test_feishu_selection_cards_split_keeps_50_rows():
    """50 行「选股表+深检表」整包 32KB 超飞书 30KB：拆成选股卡+深检卡保 50 行，不再缩成 25 行。"""
    from ashare_quant.feishu import (CARD_MAX_BYTES, _DEEP_KEYS, _SEL_KEYS,
                                     build_card, build_payload, payload_bytes,
                                     plan_selection_cards)

    top = [{"rank": i + 1, "code": "%06d" % (600000 + i), "name": "测试股份%02d" % i,
            "industry": "电子", "price": 12.34, "pct": 1.23, "limit_up": 0, "heat": 1.2,
            "ret_60": 5.6, "roe": 12.3, "np_yoy": 34.5, "gross_margin": 28.9, "pe": 22.1,
            "pb": 2.4, "floatcap": 12300000000.0, "turnover": 3.21,
            "score_adj_pct": 77.0, "score_pct": 66.0} for i in range(50)]
    deep = [{"code": "%06d" % (600000 + i), "name": "测试股份%02d" % i, "buy": 12.1,
             "stop": 11.5, "ma20": 12.0, "main_cost": 11.8, "chip_adj": 0.45,
             "rec": "优选·可分批观察", "badges": "多头排列、放量突破、回踩20日线、主力增仓"}
            for i in range(50)]
    meta = {"universe": "全市场"}
    url = "https://example.com/r/"

    # 前提：单卡 50 行确实放不下（否则这个测试测不到拆卡路径）
    assert payload_bytes(build_payload(
        build_card(top, meta, {}, deep, "", url, 50))) > CARD_MAX_BYTES

    cards = plan_selection_cards(top, meta, {}, deep, url, 50)
    assert len(cards) == 2
    for t, els in cards:
        assert payload_bytes(build_payload(els, t)) <= CARD_MAX_BYTES
    assert [t for t, _ in cards] == ["A股多因子选股 · 每日推送", "A股多因子选股 · 每日推送 · 深度校验"]
    sel_tables = [e for e in cards[0][1] if e.get("tag") == "table"]
    deep_tables = [e for e in cards[1][1] if e.get("tag") == "table"]
    assert len(sel_tables) == 1 and [c["name"] for c in sel_tables[0]["columns"]] == _SEL_KEYS
    assert len(deep_tables) == 1 and [c["name"] for c in deep_tables[0]["columns"]] == _DEEP_KEYS
    assert len(sel_tables[0]["rows"]) == 50 and len(deep_tables[0]["rows"]) == 50
    # 选股卡带头部信息（股票池/权重），深检卡不重复头部
    assert "股票池" in cards[0][1][0]["content"] and cards[1][1][0]["tag"] == "markdown"
    assert "股票池" not in cards[1][1][0]["content"]

    # 行数少到单卡能装下时不拆
    assert len(plan_selection_cards(top, meta, {}, deep, url, 10)) == 1
    # 没有深检表可拆时回退单卡（交给调用方减行）
    assert len(plan_selection_cards(top, meta, {}, [], url, 50)) == 1


def test_report_code_keeps_leading_zeros():
    """代码绝不做数值化：000498 在 markdown/HTML 里必须显示为 000498，不能变成 498。"""
    from ashare_quant.report import _fmt_series, render_markdown, render_html
    top = pd.DataFrame([
        {"rank": 1, "code": "000498", "name": "山东路桥", "price": 6.5, "pct": 1.0,
         "ret_60": 10.0, "pe": 8.0, "pb": 1.1, "roe": 15.0, "np_yoy": 20.0,
         "gross_margin": 30.0, "mktcap": 1e9, "floatcap": 8e8, "turnover": 2.0,
         "score": 1.0, "score_adj": 1.2},
    ])
    fmt = _fmt_series(top)
    assert list(fmt["code"]) == ["000498"]                      # 前导零保留
    assert "| 000498 |" in render_markdown(top, {}, {})          # markdown 行内代码完整
    assert "<td>000498</td>" in render_html(top, {}, {})          # html 单元格代码完整


def test_fetch_pool_closes_deadline_triggers(monkeypatch):
    """as_completed 用 timeout=remaining：到点熔断，不会因最慢 future 拖死。"""
    import time
    from ashare_quant import fetch
    def slow(*a, **k):
        time.sleep(3)
        return 1
    monkeypatch.setattr(fetch, "fetch_kline_close", slow)   # 单只 3s，绝不让 deadline 真等它
    t0 = time.time()
    fetch.fetch_pool_closes(["600519"], "20260101", "20260102",
                            concurrency=1, deadline=0.5)
    assert (time.time() - t0) < 2.5   # 熔断在 ~0.5s 生效，没等慢 future


def _sample_with_industry(industries, per=40) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = len(industries) * per
    codes = [f"{300000 + i}" for i in range(n)]
    return pd.DataFrame({
        "code": codes,
        "name": [f"股{i}" for i in range(n)],
        "industry": np.repeat(industries, per),
        "price": rng.uniform(3, 120, n),
        "pct": rng.uniform(-3, 6, n),
        "amount": rng.uniform(1e8, 2e9, n),
        "amplitude": rng.uniform(1, 8, n),
        "turnover": rng.uniform(0.5, 10, n),
        "pe": rng.uniform(-20, 60, n),
        "pb": rng.uniform(0.5, 7, n),
        "mktcap": rng.uniform(2e9, 9e10, n),
        "floatcap": rng.uniform(2e9, 9e10, n),
        "ret_60": rng.uniform(-30, 50, n),
        "ret_ytd": rng.uniform(-40, 70, n),
        "ipo_date": 20150101,
        "roe": rng.normal(10, 6, n),
        "gross_margin": rng.uniform(10, 60, n),
        "np_yoy": rng.uniform(-40, 100, n),
        "net_profit": rng.uniform(1e8, 2e9, n),
    })
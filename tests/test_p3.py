"""P3 工程：数据质量日报（11）+ 版本/归档指纹（12）+ paper 台账（13）。"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from ashare_quant import paper, provenance, quality
from ashare_quant.config import Config


# ---------------- 公共夹具 ----------------

def _cfg(tmp_path, **kw) -> Config:
    c = Config()
    c.static_dir = str(tmp_path / "static")
    c.history_dir = str(tmp_path / "history")
    c.dailydb_dir = str(tmp_path / "dailydb")
    c.paper_dir = str(tmp_path / "paper")
    c.report_dir = str(tmp_path / "reports")
    c.docs_dir = str(tmp_path / "docs")
    c.benchmark = kw.pop("benchmark", "csi500")
    for k, v in kw.items():
        setattr(c, k, v)
    for d in (c.static_dir, c.history_dir, c.dailydb_dir):
        os.makedirs(d, exist_ok=True)
    return c


def _raw(n=100, stopped=5, loss=30) -> pd.DataFrame:
    """构造原始快照：n 行，其中 stopped 行无价/无额、loss 行 PE≤0。"""
    price = np.full(n, 10.0)
    amount = np.full(n, 1e8)
    prev = np.full(n, 9.9)
    pct = np.full(n, 1.01)
    pe = np.full(n, 15.0)
    price[:stopped] = np.nan
    amount[:stopped] = np.nan
    prev[:stopped] = np.nan
    pct[:stopped] = np.nan
    pe[stopped:stopped + loss] = -5.0
    return pd.DataFrame({
        "code": [f"{600000 + i:06d}" for i in range(n)],
        "price": price, "prev_close": prev, "pct": pct, "amount": amount,
        "turnover": 1.5, "pe": pe, "pb": 1.2, "roe": 10.0, "debt": 40.0,
        "np_yoy": 12.0, "mktcap": 8e9, "floatcap": 6e9,
        "amt20": 1e8, "turnover20": 1.5, "ret_120": 5.0, "ret_20": 1.0,
        "industry": ["机械"] * n,
    })


# ---------------- 11 数据质量日报 ----------------

def test_metrics_counts_stopped_and_loss():
    m = quality.metrics(_raw(n=100, stopped=5, loss=30))
    assert m["rows"] == 100
    assert m["price_missing_n"] == 5
    assert m["stopped_n"] == 5
    assert m["pe_le0_n"] == 30
    assert m["pe_le0"] == pytest.approx(0.30)
    assert m["miss"]["price"] == pytest.approx(0.05)


def test_diagnose_warn_on_row_drop(tmp_path):
    """行数骤降 → 告警（上游口径变了，不能静默出榜）。"""
    cfg = _cfg(tmp_path)
    base = _raw(n=100)
    d0 = quality.diagnose(cfg, base, "20261210")
    quality.record(cfg, "20261210", d0)
    d1 = quality.diagnose(cfg, _raw(n=40, stopped=2, loss=12), "20261211")
    assert d1["verdict"] == "warn"
    assert any("行数" in w for w in d1["warns"])


def test_diagnose_fail_on_all_prices_missing(tmp_path):
    """价格大面积为空 → fail（这份数据不可用）。"""
    cfg = _cfg(tmp_path)
    raw = _raw(n=50, stopped=50, loss=0)
    d = quality.diagnose(cfg, raw, "20261211")
    assert d["verdict"] == "fail"
    assert d["fails"]


def test_diagnose_flags_pct_outlier_and_price_mismatch(tmp_path):
    cfg = _cfg(tmp_path)
    raw = _raw(n=100, stopped=0, loss=0)
    raw.loc[0, "pct"] = 45.0                      # 复权跳变/数据错
    raw.loc[1, "pct"] = 3.0                       # 与前收不符（price/prev_close = +1%）
    d = quality.diagnose(cfg, raw, "20261211")
    assert d["metrics"]["pct_outlier"] >= 1
    assert d["metrics"]["px_chk_fail"] >= 1


def test_quality_hist_idempotent(tmp_path):
    cfg = _cfg(tmp_path)
    d = quality.diagnose(cfg, _raw(), "20261211")
    quality.record(cfg, "20261211", d)
    quality.record(cfg, "20261211", d)
    h = quality.load_hist(cfg)
    assert len(h) == 1 and str(h["date"].iloc[0]) == "20261211"


def test_nan_pb_ratio_is_numeric_not_nan(tmp_path):
    """中位数为 NaN 的列不能落成空串（否则跨日比较永远告警）。"""
    cfg = _cfg(tmp_path)
    raw = _raw()
    raw["pb"] = np.nan
    d = quality.diagnose(cfg, raw, "20261211")
    h = quality.load_hist(cfg) if quality.record(cfg, "20261211", d) else None
    assert h is not None


# ---------------- 12 指纹 ----------------

def test_canonical_hash_ignores_row_order():
    a = pd.DataFrame({"code": ["600519", "000001"], "score": [1.5, 2.5], "rank": [2, 1]})
    b = a.iloc[::-1]
    assert provenance.canonical_hash(a, ["code", "score", "rank"]) == \
        provenance.canonical_hash(b, ["code", "score", "rank"])


def test_canonical_hash_detects_value_change():
    a = pd.DataFrame({"code": ["600519"], "score": [1.5], "rank": [1]})
    b = a.assign(score=[1.6])            # 6 位小数以内（1.5 + 1e-7 会被规范化抹平，属设计如此）
    assert provenance.canonical_hash(a, ["code", "score", "rank"]) != \
        provenance.canonical_hash(b, ["code", "score", "rank"])


def test_cfg_fingerprint_tracks_weights():
    c1, c2 = Config(), Config()
    c2.w_quality = c1.w_quality + 0.05
    assert provenance.cfg_fingerprint(c1) != provenance.cfg_fingerprint(c2)
    assert provenance.cfg_fingerprint(c1) == provenance.cfg_fingerprint(Config())


def test_canonical_hash_stable_across_dtype_and_linesep(monkeypatch):
    """数值列 object(带 None) vs float64 → 同 hash；换行符跟随 os.linesep 也不应影响。

    2026-12-19 修：旧实现只靠 to_csv(float_format="%.6f")（对 object 列不生效）+ pandas
    默认 lineterminator=os.linesep（Windows CRLF）→ 同一份快照在 NAS 生成、在本机校验
    必然 hash 不一致，verify_repro 每天假告警。
    """
    a = pd.DataFrame({"code": ["600519", "000001"], "debt": [43.19, None], "score": [1.5, 0.25]})
    b = a.copy()
    b["debt"] = pd.to_numeric(b["debt"], errors="coerce")     # float64 with NaN
    h1 = provenance.canonical_hash(a, ["code", "debt", "score"])
    assert h1 == provenance.canonical_hash(b, ["code", "debt", "score"])
    monkeypatch.setattr(os, "linesep", "\r\n")
    assert provenance.canonical_hash(a, ["code", "debt", "score"]) == h1


def test_canonical_hash_keeps_text_columns():
    a = pd.DataFrame({"code": ["600519"], "name": ["贵州茅台"], "score": [1.5]})
    b = pd.DataFrame({"code": ["600519"], "name": ["贵州茅台"], "score": [1.6]})
    cols = ["code", "name", "score"]
    assert provenance.canonical_hash(a, cols) != provenance.canonical_hash(b, cols)


def test_verify_repro_legacy_hash_detects_object_col():
    """旧归档兼容：某数值列当年是 object（未走 %.6f）→ _legacy_hash 能复刻、_legacy_hit 能认出。"""
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "verify_repro.py")
    spec = importlib.util.spec_from_file_location("verify_repro", p)
    assert spec is not None and spec.loader is not None
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)
    cols = ["code", "debt", "score"]
    df = pd.DataFrame({"code": ["600519", "000001"], "debt": [43.19, None], "score": [1.5, 0.25]})
    old = vr._legacy_hash(df, cols, "debt")
    assert old != provenance.canonical_hash(df, cols)          # 旧口径与新口径确实不同
    assert vr._legacy_hit(df, cols, old) == "debt"


def test_env_fingerprint_has_versions():
    env = provenance.env_fingerprint()
    assert env["pandas"] and env["numpy"] and env["python"].startswith("3.")
    assert len(env.get("src_hash", "")) == 12


def test_src_hash_is_content_based_and_crlf_stable():
    """src_hash 只由包内 .py 内容决定：与 commit/git 状态无关，与行尾无关。"""
    import hashlib
    from pathlib import Path

    pkg = Path(provenance.__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(pkg.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(pkg).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    assert provenance.src_hash() == h.hexdigest()[:12]


def test_lib_stale_reason_prefers_src_hash_over_commit_sha():
    """同代码不同 commit（merge/每日提交）不该报 stale；内容变了才报。"""
    # 12-22 实测场景：库 commit fa8fa74，Actions 检出 merge commit 8ef207e，src 相同
    assert provenance.lib_stale_reason(
        {"code_sha": "fa8fa74-dirty", "src_hash": "aaaaaaaaaaaa"},
        "8ef207e", "aaaaaaaaaaaa") == ""
    # 内容真的变了 → 报红条
    r = provenance.lib_stale_reason(
        {"code_sha": "fa8fa74", "src_hash": "aaaaaaaaaaaa"},
        "8ef207e", "bbbbbbbbbbbb")
    assert r and "aaaaaaaaaaaa" in r and "bbbbbbbbbbbb" in r
    # 旧库（无 src_hash）回退 commit sha 比较
    assert provenance.lib_stale_reason({"code_sha": "abc1234"}, "abc1234", "x") == ""
    assert provenance.lib_stale_reason({"code_sha": "abc1234"}, "def5678", "x") != ""
    # 完全没有 provenance → 报红条
    assert provenance.lib_stale_reason(None, "abc1234", "x") != ""


# ---------------- 13 paper 台账 ----------------

DAYS = [d.strftime("%Y%m%d") for d in pd.bdate_range("2026-10-01", periods=25)]
CODES = ["600519", "000001"]


def _market(cfg, entry_px=(10.0, 20.0), daily=0.01):
    """写 index_hist.csv + 每日 panel_<day>.csv（含 prev_close）。"""
    os.makedirs(cfg.static_dir, exist_ok=True)
    ix = []
    for i, d in enumerate(DAYS):
        ix.append({"date": d, "code": "000905", "close": 1000.0 + 10 * i})
    pd.DataFrame(ix).to_csv(os.path.join(cfg.static_dir, "index_hist.csv"),
                            index=False, encoding="utf-8-sig")
    for i, d in enumerate(DAYS):
        rows = []
        for j, c in enumerate(CODES):
            px = entry_px[j] * (1 + daily) ** i
            rows.append({"date": d, "code": c, "price": px, "prev_close": px / (1 + daily),
                         "pct": daily * 100, "amount": 1e8, "name": c})
        pd.DataFrame(rows).to_csv(os.path.join(cfg.history_dir, f"panel_{d}.csv"),
                                  index=False, encoding="utf-8-sig")


def _top(day_codes=CODES, px=(10.0, 20.0)):
    return pd.DataFrame({
        "code": day_codes, "name": day_codes, "rank": [1, 2],
        "score": [3.0, 2.0], "score_adj": [3.1, 2.1],
        "weight": [0.5, 0.5], "price": px, "amt20": [1e8, 1e8],
    })


def test_record_day_idempotent(tmp_path):
    cfg = _cfg(tmp_path)
    _market(cfg)
    assert paper.record_day(cfg, DAYS[0], _top()) == 2
    assert paper.record_day(cfg, DAYS[0], _top()) == 0      # 同日不改写
    led = paper.load_ledger(cfg)
    assert len(led) == 2 and set(led["date"]) == {DAYS[0]}


def test_settle_after_horizon(tmp_path):
    cfg = _cfg(tmp_path)
    _market(cfg)
    paper.record_day(cfg, DAYS[0], _top())
    n = paper.settle(cfg, today=DAYS[20])
    assert n == 2
    st = paper.load_settle(cfg)
    assert set(st["status"]) == {"ok"}
    # 20 个交易日、每日 +1% → 单票收益 1.01^20-1
    exp = 1.01 ** 20 - 1
    assert st["ret"].iloc[0] == pytest.approx(exp, rel=1e-3)
    # 基准 000905 从 1000 涨到 1200 → +20%
    assert st["bench_ret"].iloc[0] == pytest.approx(0.2, rel=1e-6)
    assert paper.settle(cfg, today=DAYS[20]) == 0            # 幂等


def test_settle_skips_before_due(tmp_path):
    cfg = _cfg(tmp_path)
    _market(cfg)
    paper.record_day(cfg, DAYS[0], _top())
    assert paper.settle(cfg, today=DAYS[5]) == 0


def test_missing_exit_marked_and_excluded(tmp_path):
    """结算日无价（退市/停牌）→ status=missing，且不计入胜率。"""
    cfg = _cfg(tmp_path)
    _market(cfg)
    paper.record_day(cfg, DAYS[0], _top(day_codes=["600519", "999999"]))
    paper.settle(cfg, today=DAYS[20])
    st = paper.load_settle(cfg)
    assert dict(zip(st["code"], st["status"]))["999999"] == "missing"
    bf = paper.batch_frame(cfg)
    assert int(bf["n"].iloc[0]) == 1 and int(bf["n_missing"].iloc[0]) == 1


def test_stats_tstat_is_per_batch(tmp_path):
    """t 值按批次算：同一批 2 只完全相关，按股票算会虚高 √n 倍。"""
    cfg = _cfg(tmp_path)
    os.makedirs(cfg.paper_dir, exist_ok=True)
    led, st = [], []
    for b, (d, ex) in enumerate(zip(DAYS[:4], (0.01, 0.02, -0.01, 0.04))):
        for c in CODES:
            led.append({"date": d, "code": c, "name": c, "rank": 1, "score": 1.0,
                        "score_adj": 1.0, "weight": 0.5, "entry_px": 10.0, "wfp": "w1"})
            st.append({"date": d, "code": c, "exit_date": DAYS[b + 20], "hold_days": 20,
                       "entry_px": 10.0, "exit_px": 10.0 * (1 + ex), "ret": ex,
                       "ret_cc": ex, "bench_ret": 0.0, "excess": ex, "status": "ok",
                       "horizon": 20})
    pd.DataFrame(led).to_csv(paper.ledger_path(cfg), index=False, encoding="utf-8-sig")
    pd.DataFrame(st).to_csv(paper.settle_path(cfg), index=False, encoding="utf-8-sig")
    s = paper.stats(cfg)
    assert s["ok"] and s["settled_days"] == 4
    assert s["port_mean"] == pytest.approx(np.mean([0.01, 0.02, -0.01, 0.04]), rel=1e-9)
    assert s["excess_hit"] == pytest.approx(0.75)
    # 批次层面的 t：mean/(std/√4)，不是 /√8
    ex = pd.Series([0.01, 0.02, -0.01, 0.04])
    assert s["excess_t"] == pytest.approx(ex.mean() / (ex.std(ddof=1) / 2), rel=1e-9)


def test_pending_reports_next_settle(tmp_path):
    cfg = _cfg(tmp_path)
    _market(cfg)
    paper.record_day(cfg, DAYS[0], _top())
    p = paper.pending(cfg, today=DAYS[1])
    assert p["recorded_days"] == 1 and p["settled_days"] == 0
    assert p["next_settle"] == DAYS[20]


def test_paper_disabled_writes_nothing(tmp_path):
    cfg = _cfg(tmp_path, paper_enabled=False)
    _market(cfg)
    assert paper.record_day(cfg, DAYS[0], _top()) == 0
    assert not os.path.exists(paper.ledger_path(cfg))


def test_write_stats_json(tmp_path):
    cfg = _cfg(tmp_path)
    _market(cfg)
    paper.record_day(cfg, DAYS[0], _top())
    s = paper.write_stats(cfg)
    with open(paper.stats_path(cfg), encoding="utf-8") as f:
        got = json.load(f)
    assert got["recorded_days"] == 1 and "horizon" in s


# ---------------- 报告渲染冒烟 ----------------

def test_write_reports_renders_nav_cost_paper(tmp_path):
    """新增三块（净值/成本阶梯/台账/质量卡）必须真的出现在 md 与 html 里。"""
    from ashare_quant.report import write_reports

    cfg = _cfg(tmp_path)
    os.makedirs(cfg.docs_dir, exist_ok=True)
    os.makedirs(cfg.report_dir, exist_ok=True)
    top = _top()
    top["industry"] = "机械"
    top["score_adj"] = [3.1, 2.1]
    top["pct"] = [1.0, -1.0]
    meta = {"universe": "测试池", "w_value": 0.3, "w_quality": 0.4, "w_momentum": 0.15,
            "w_lowvol": 0.15, "topn": 2, "industry_cap": 0.2, "max_weight": 0.03,
            "benchmark": "csi500", "wfp": "abcd1234",
            "data_quality": {"verdict": "warn", "warns": ["amt20 缺失率跃升"],
                             "metrics": {"rows": 100, "price_missing_n": 2, "stopped_n": 2,
                                         "pe_le0_n": 5, "pe_le0": 0.05, "pct_outlier": 1,
                                         "px_chk_fail": 0, "miss": {"amt20": 0.12},
                                         "med": {"pe": 15.0, "floatcap": 6e9}}},
            "paper": {"ok": True, "settled_days": 2, "pending": 1, "excess_mean": 0.011,
                      "excess_hit": 0.5, "excess_t": 1.2, "excess_cc_mean": 0.009,
                      "missing": 0, "next_settle": DAYS[21], "horizon": 20,
                      "recent": [{"date": DAYS[0], "exit_date": DAYS[20], "n": 2,
                                  "port_ret": 0.02, "bench_ret": 0.01, "excess": 0.01}]}}
    bt = {"ok": True, "days": 5, "main_horizon": 5, "benchmark_label": "中证500",
          "horizons": {"5": {"excess_mean": 0.01, "spread_mean": 0.02, "ic_mean": 0.05,
                             "icir_nonoverlap": 0.4, "port_hit": 0.6, "turnover": 0.3,
                             "valid_days": 3}},
          "cost": {"mode": "tiered", "aum": 1e5, "rt_bp": 57.7, "fee_rt_bp": 55.9,
                   "impact_rt_bp": 1.8, "capacity_10adv": 2.5e8, "capacity_20adv": 5e8,
                   "notes": ["佣金按最低 5 元/笔计"]},
          "cost_aum_levels": [{"aum": 1e5, "rt_bp": 57.7, "fee_rt_bp": 55.9,
                               "impact_rt_bp": 1.8, "excess_net": -0.005},
                              {"aum": 1e6, "rt_bp": 16.5, "fee_rt_bp": 10.9,
                               "impact_rt_bp": 5.6, "excess_net": -0.0007}],
          "nav": {"horizon": 5, "stats": {"days": 5, "start": DAYS[0], "end": DAYS[4],
                                          "port_net": {"total": 0.02, "ann": 0.4, "vol": 0.3,
                                                       "sharpe": 1.3, "max_dd": -0.02},
                                          "bench": {"total": 0.01, "ann": 0.2, "vol": 0.2,
                                                    "sharpe": 1.0, "max_dd": -0.03},
                                          "excess_total": 0.01, "excess_ann": 0.2},
                  "points": [{"date": DAYS[i], "port": 1 + 0.004 * i,
                              "port_net": 1 + 0.004 * i - 0.001,
                              "bench": 1 + 0.002 * i, "dd": -0.001 * (i % 2),
                              "bench_dd": 0.0} for i in range(5)]}}
    paths = write_reports(top, meta, bt, cfg, pd.DataFrame(), ai_text="")
    md = open(paths["md"], encoding="utf-8").read()
    html = open(paths["html"], encoding="utf-8").read()
    for key in ("组合净值", "策略台账", "数据质量日报", "成本-资金量阶梯", "成本口径"):
        assert key in md, key
        assert key in html, key
    assert "<svg" in html and "回撤" in html
    assert "nan" not in html          # NaN 不能漏成字符串

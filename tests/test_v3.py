"""2026-12 因子体系重构测试：五因子/秩正态化/行业中性化/量比过滤/新鲜度/归一化。"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from ashare_quant.config import Config
from ashare_quant import dailydb
from ashare_quant.factors import (compute_factors, industry_neutralize, rank_zscore,
                                  _raw_liquidity, winsorize)
from ashare_quant.report import _cell, norm_score
from ashare_quant.universe import clean_universe


def _cfg(**kw) -> Config:
    cfg = Config()
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _sample_df(n=300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    codes = [f"{600000 + i}" for i in range(n)]
    ipo_old = 20150101
    ipo_recent = int((dt.date.today() - dt.timedelta(days=30)).strftime("%Y%m%d"))
    return pd.DataFrame({
        "code": codes,
        "name": [f"股票{i}" for i in range(n)],
        "industry": rng.choice(["电子", "医药", "机械", "银行"], n),
        "price": rng.uniform(3, 120, n),
        "pct": rng.uniform(-4, 8, n),
        "amount": rng.uniform(2e7, 2e9, n),
        "amplitude": rng.uniform(1, 9, n),
        "turnover": rng.uniform(0.3, 12, n),
        "vol_ratio": rng.uniform(0.5, 4, n),
        "pe": rng.uniform(-20, 60, n),
        "pb": rng.uniform(0.5, 8, n),
        "mktcap": rng.uniform(1e9, 8e10, n),
        "floatcap": rng.uniform(1e9, 8e10, n),
        "ret_60": rng.uniform(-30, 60, n),
        "ret_ytd": rng.uniform(-40, 80, n),
        "ipo_date": np.where(rng.random(n) < 0.9, ipo_old, ipo_recent),
        "roe": rng.normal(8, 6, n),
        "gross_margin": rng.uniform(5, 70, n),
        "np_yoy": rng.uniform(-60, 120, n),
        "revenue_yoy": rng.uniform(-40, 90, n),
        "debt": rng.uniform(20, 70, n),
        "net_profit": rng.uniform(1e7, 3e9, n),
    })


# ---------- 因子处理 ----------

def test_rank_zscore_is_near_normal():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.exponential(3, 500))          # 强偏态分布
    s.iloc[0] = 500.0                                # 极端离群值
    z = rank_zscore(s)
    assert abs(z.mean()) < 1e-9
    assert abs(z.kurt()) < 0.3                        # 秩变换后近似正态
    assert z.max() < 4.0 and z.min() > -4.0           # 极值被压回 ~±3.5


def test_liquidity_factor_is_negative_direction():
    cfg = _cfg(rank_normalize=False, industry_neutral=False, size_neutral=False)
    df = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(60)],
        "turnover": list(range(1, 61)),               # 换手率递增
        "mktcap": 1e9,
        "industry": "电子",
        "pb": 1.0, "net_profit": 1e8,
        "roe": 10.0, "gross_margin": 30.0, "np_yoy": 10.0,
        "ret_60": 10.0, "amplitude": 2.0,
    })
    out = compute_factors(df, cfg)
    # 换手最高的股票流动性因子应最低（负向），最低的应最高
    assert out.loc[out["turnover"].idxmax(), "f_liquidity"] < \
        out.loc[out["turnover"].idxmin(), "f_liquidity"]


def test_quality_factor_debt_negative():
    cfg = _cfg(rank_normalize=False, industry_neutral=False, size_neutral=False)
    df = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(40)],
        "roe": [10.0] * 40,
        "gross_margin": [30.0] * 40,
        "np_yoy": [10.0] * 40,
        "debt": list(range(10, 50)),                  # 负债率递增，其余全同
        "mktcap": 1e9, "industry": "电子", "pb": 1.0, "net_profit": 1e8,
        "ret_60": 10.0, "amplitude": 2.0,
    })
    out = compute_factors(df, cfg)
    assert out.loc[out["debt"].idxmax(), "f_quality"] < \
        out.loc[out["debt"].idxmin(), "f_quality"]


def test_roe_clamp_rejects_absurd_values():
    cfg = _cfg(rank_normalize=False, industry_neutral=False, size_neutral=False)
    df = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(40)],
        "roe": [115.0] + [10.0] * 39,                 # 第 0 只 ROE=115（-U 假值）
        "gross_margin": [30.0] * 40,
        "np_yoy": [10.0] * 40,
        "debt": [40.0] * 40,
        "mktcap": 1e9, "industry": "电子", "pb": 1.0, "net_profit": 1e8,
        "ret_60": 10.0, "amplitude": 2.0,
    })
    out = compute_factors(df, cfg)
    # ROE=115 超出 [−50,100] 钳制为 NaN → 假 ROE 不再进质量因子
    assert pd.isna(out.loc[out["code"] == "600000", "roe"]).iloc[0]
    assert out.loc[out["code"] == "600000", "f_quality"].notna().all()


def test_industry_neutralize_within_industry():
    cfg = _cfg(industry_neutral=True)
    n = 30  # 每行业 30 只（>50 阈值）
    df = pd.DataFrame({
        "code": [f"{600000 + i}" for i in range(2 * n)],
        "industry": ["银行"] * n + ["电子"] * n,
        "mktcap": 1e9,
        "f_value": list(range(2 * n)),               # 因子值与行业无关地递增
    })
    f = pd.Series(list(range(2 * n)), index=df.index)
    out = industry_neutralize(df, f, cfg)
    # 行业中性化后：每个行业内均值为 0
    assert abs(out[df["industry"] == "银行"].mean()) < 1e-9
    assert abs(out[df["industry"] == "电子"].mean()) < 1e-9


def test_vol_ratio_hot_filter():
    cfg = _cfg(vol_ratio_filter=True, vol_ratio_exclude=3.0, vol_ratio_exclude_pct=5.0)
    df = _sample_df(50)
    df.loc[0, "vol_ratio"] = 5.0
    df.loc[0, "pct"] = 6.0                            # 量比 5 且涨 6% → 过热剔除
    df.loc[1, "vol_ratio"] = 2.0
    df.loc[1, "pct"] = 6.0                            # 量比 2 且涨 6% → 不剔除
    clean = clean_universe(df, cfg)
    assert df.loc[0, "code"] not in clean["code"].tolist()
    assert df.loc[1, "code"] in clean["code"].tolist()


# ---------- 展示层 ----------

def test_norm_score_0_to_100():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    n = norm_score(s)
    assert abs(n.min() - 0.0) < 1e-9 and abs(n.max() - 100.0) < 1e-9
    assert n.is_monotonic_increasing


def test_cell_renders_nan_as_dash():
    assert _cell(float("nan")) == "—"
    assert _cell(None) == "—"
    assert _cell(3.14) == "3.14"
    assert _cell("abc") == "abc"


# ---------- 数据仓库新鲜度（1h + 北京 09:45 后） ----------

def _write_manifest(cfg, day, updated_at, source="eastmoney", status="success"):
    d = dailydb.day_dir(cfg, day)
    import os
    os.makedirs(d, exist_ok=True)
    with open(dailydb.manifest_path(cfg, day), "w", encoding="utf-8") as f:
        json.dump({"date": day, "status": status, "source": source,
                   "updated_at": updated_at}, f, ensure_ascii=False)


def test_is_fresh_window_and_time(tmp_path):
    cfg = _cfg(dailydb_dir=str(tmp_path), fresh_window_hours=1.0, fresh_after_bj="09:45")
    day = "20261207"
    # 10:00 落库（北京，带时区）
    _write_manifest(cfg, day, "2026-12-07T10:00:00+08:00")
    t10 = dt.datetime(2026, 12, 7, 10, 30, tzinfo=dt.timezone(dt.timedelta(hours=8)))
    assert dailydb.is_fresh(cfg, day, now_bj=t10) is True          # 1h 内且 09:45 后
    # 超过 1h（11:05 检查）
    t11 = dt.datetime(2026, 12, 7, 11, 5, tzinfo=dt.timezone(dt.timedelta(hours=8)))
    assert dailydb.is_fresh(cfg, day, now_bj=t11) is False
    # 09:45 之前落库不算当日新鲜（09:40 落库，09:50 检查）
    _write_manifest(cfg, day, "2026-12-07T09:40:00+08:00")
    t0950 = dt.datetime(2026, 12, 7, 9, 50, tzinfo=dt.timezone(dt.timedelta(hours=8)))
    assert dailydb.is_fresh(cfg, day, now_bj=t0950) is False
    # 降级源不算新鲜
    _write_manifest(cfg, day, "2026-12-07T10:00:00+08:00", source="sina")
    assert dailydb.is_fresh(cfg, day, now_bj=t10) is False
    # 失败状态不算新鲜
    _write_manifest(cfg, day, "2026-12-07T10:00:00+08:00", status="failed")
    assert dailydb.is_fresh(cfg, day, now_bj=t10) is False
    # 旧格式（naive 北京时间，无时区）兼容
    _write_manifest(cfg, day, "2026-12-07T10:00:00")
    assert dailydb.is_fresh(cfg, day, now_bj=t10) is True


def test_field_map_has_new_columns():
    from ashare_quant.fetch import FIELD_MAP
    from ashare_quant.config import Config
    assert FIELD_MAP.get("f41") == "revenue_yoy"
    assert FIELD_MAP.get("f57") == "debt"
    assert "f41" in Config().snapshot_fields() and "f57" in Config().snapshot_fields()

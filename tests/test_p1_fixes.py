"""P1 复盘落地项测试：成本换手摊销 / 低基数利润 / 版本与输入指纹 / 池子三层 / 影子权重。"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ashare_quant.backtest import run_backtest
from ashare_quant.config import Config
from ashare_quant.factors import (compute_factors, flag_oneoff_profit, orth_residual,
                                  shadow_block)
from ashare_quant.provenance import provenance_block
from ashare_quant.universe import industry_stats


def _snap_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    codes = [f"{600000 + i:06d}" for i in range(n)]
    return pd.DataFrame({
        "code": codes,
        "price": rng.uniform(5, 50, n),
        "mktcap": rng.uniform(3e9, 5e10, n),
        "floatcap": rng.uniform(2e9, 4e10, n),
        "pb": rng.uniform(0.5, 6, n),
        "pe": rng.uniform(5, 40, n),
        "roe": rng.uniform(2, 25, n),
        "np_yoy": rng.uniform(-30, 60, n),
        "revenue_yoy": rng.uniform(-10, 30, n),
        "debt": rng.uniform(10, 70, n),
        "gross_margin": rng.uniform(10, 60, n),
        "net_profit": rng.uniform(1e7, 5e9, n),
        "revenue": rng.uniform(2e8, 1e10, n),
        "ret_60": rng.uniform(-20, 30, n),
        "ret_120": rng.uniform(-30, 40, n),
        "ret_20": rng.uniform(-10, 15, n),
        "turnover20": rng.uniform(1, 8, n),
        "turnover5": rng.uniform(1, 8, n),
        "turnover": rng.uniform(1, 8, n),
        "amount": rng.uniform(1e8, 2e9, n),
        "amt20": rng.uniform(1e8, 2e9, n),
        "absr20": rng.uniform(1, 6, n),
        "amplitude": rng.uniform(1, 8, n),
        "industry": [f"行业{i % 12}" for i in range(n)],
    })


def test_low_base_profit_flagged():
    """np_yoy 爆表但 ROE 极低 = 低基数/非主营，进一次性损益；高 ROE 的真成长不误伤。"""
    cfg = Config()
    d = _snap_df(40)
    d["np_yoy"] = 10.0
    d["roe"] = 15.0
    d["revenue_yoy"] = 8.0
    d["net_profit"] = 1e8
    d["revenue"] = 1e9
    d.loc[0, "np_yoy"], d.loc[0, "roe"] = 7146.0, 0.98     # 歌华有线型
    d.loc[1, "np_yoy"], d.loc[1, "roe"] = 300.0, 22.0      # 真高增长
    d.loc[2, "np_yoy"], d.loc[2, "roe"] = 210.0, 2.0
    f = flag_oneoff_profit(d, cfg)
    assert bool(f.iloc[0]) is True
    assert bool(f.iloc[1]) is False
    assert bool(f.iloc[2]) is True
    # 阈值可关：把上限放到 -1 后旧的两条判据不再命中这几行
    cfg2 = Config(); cfg2.oneoff_npy_growth = 1e9; cfg2.oneoff_roe_max = -1e9
    assert int(flag_oneoff_profit(d, cfg2).sum()) == 0


def test_low_base_profit_blanked_in_factors():
    """命中后 roe/np_yoy 置 NaN：质量因子不再吃这枚假利润。"""
    cfg = Config()
    d = _snap_df(60)
    d["np_yoy"] = 10.0
    d.loc[0, "np_yoy"], d.loc[0, "roe"] = 5000.0, 1.0
    f = compute_factors(d, cfg, None)
    assert bool(f.loc[0, "oneoff_profit"]) is True
    assert pd.isna(f.loc[0, "np_yoy"]) and pd.isna(f.loc[0, "roe"])


def test_orth_residual_removes_correlation():
    """影子低波：对基准因子回归后，相关从 ~0.97 降到 ~0。"""
    rng = np.random.default_rng(0)
    n = 400
    x = pd.Series(rng.normal(size=n))
    y = 2.0 * x + rng.normal(scale=0.4, size=n)
    res = orth_residual(y, pd.DataFrame({"f_value": x}), min_rows=30)
    assert abs(x.corr(res, method="spearman")) < 0.1
    assert abs(x.corr(y, method="spearman")) > 0.9
    # 样本不足返回全 NaN（下游按中性处理，不炸）
    small = orth_residual(y.head(5), pd.DataFrame({"f_value": x.head(5)}), min_rows=30)
    assert small.isna().all()


def test_shadow_score_present_but_not_used():
    """影子分：f_lowvol 有数据时产出 score_shadow，且生产 score/rank 不依赖它。"""
    cfg = Config()
    d = _snap_df(120)
    vol = {c: float(abs(v)) + 0.5 for c, v in zip(d["code"], d["absr20"])}
    f = compute_factors(d, cfg, vol)
    assert "f_lowvol_orth" in f.columns and "score_shadow" in f.columns
    sh = shadow_block(f, cfg, top_n=20)
    assert sh["enabled"] and 0 <= sh["overlap_top"] <= 20
    # 关掉影子 → 不产出 score_shadow
    cfg2 = Config(); cfg2.shadow_orth_lowvol = False
    f2 = compute_factors(d, cfg2, vol)
    assert "score_shadow" not in f2.columns


def _bt_cfg(tmp_path, **kw) -> Config:
    cfg = Config()
    cfg.history_dir = str(tmp_path / "history")
    cfg.report_dir = str(tmp_path / "reports")
    cfg.docs_dir = str(tmp_path / "docs")
    os.makedirs(cfg.history_dir, exist_ok=True)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _write_history(cfg: Config, days: int = 6, codes: int = 60) -> None:
    """合成历史：分数每天带扰动（名单会换），价格随分数上行。"""
    rng = np.random.default_rng(3)
    code_list = [f"{600000 + i:06d}" for i in range(codes)]
    prev = np.full(codes, 10.0)
    for i in range(days):
        d = f"2025-01-{i + 1:02d}"
        base = rng.normal(size=codes)
        rows = []
        for j, c in enumerate(code_list):
            prev[j] *= 1.0 + 0.01 * (base[j] + 0.5)
            rows.append({"date": d, "code": c, "price": prev[j],
                         "score": float(base[j]) + 0.3 * i,
                         "mktcap": 1e10, "floatcap": 1e10, "pb": 1.5 + j % 5,
                         "roe": 5 + j % 15, "np_yoy": 10, "revenue_yoy": 8,
                         "debt": 40, "gross_margin": 30, "net_profit": 1e8,
                         "revenue": 1e9, "ret_60": 10, "ret_120": 15, "ret_20": 2,
                         "turnover20": 3, "turnover5": 3, "turnover": 3,
                         "amount": 5e8, "amt20": 5e8, "absr20": 3, "amplitude": 3,
                         "industry": f"行业{j % 10}"})
        pd.DataFrame(rows).to_csv(os.path.join(cfg.history_dir, d.replace("-", "") + ".csv"),
                                 index=False)


def test_cost_turnover_adj_fields(tmp_path):
    """净超额按换手摊销：开关关掉时与全扣口径完全一致，打开时不会比全扣更差。"""
    cfg = _bt_cfg(tmp_path)
    _write_history(cfg)
    bt = run_backtest(cfg)
    assert bt.get("ok")
    h = bt["horizons"][str(bt["main_horizon"])]
    assert "cost_adj_mult" in h and "excess_net_full" in h
    assert h["excess_net"] >= h["excess_net_full"] - 1e-12
    assert bt["cost_adj_mult"] == h["cost_adj_mult"]

    cfg2 = _bt_cfg(tmp_path / "off", bt_cost_turnover_adj=False)
    _write_history(cfg2)
    bt2 = run_backtest(cfg2)
    h2 = bt2["horizons"][str(bt2["main_horizon"])]
    assert h2["cost_adj_mult"] == 1.0
    assert abs(h2["excess_net"] - h2["excess_net_full"]) < 1e-12


def test_universe_three_tier_label():
    d = _snap_df(30)
    d.attrs["n_before"] = 5000
    d.attrs["n_after"] = 3000
    s = industry_stats(d, scored=2500)
    assert "5000" in s and "3000" in s and "2500" in s and "可交易" in s
    # 三层相同（清洗后没被再剔）只写两层，避免 "3000 → 清洗 3000"
    assert "清洗 3000 只" in industry_stats(d, scored=3000)
    # 不传 scored 保持旧行为
    assert "→ 3000 只" in industry_stats(d)


def test_provenance_input_hash_from_snapshot():
    """归档指纹：传了快照就必须有 input_hash（64 hex）与行数，证明榜单来自哪份输入。"""
    cfg = Config()
    d = _snap_df(50)
    d["score"] = np.linspace(1, 2, 50)
    top = d.head(5)[["code", "score", "rank"]] if "rank" in d.columns else d.head(5)[["code", "score"]].assign(rank=range(1, 6))
    prov = provenance_block(cfg, d, top)
    assert len(prov.get("input_hash", "")) == 64
    assert prov["input_rows"] == 50
    assert len(prov.get("output_hash", "")) == 64

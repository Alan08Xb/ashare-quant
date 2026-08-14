"""因子计算：去极值 + 标准化 + 市值中性化。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def annualized_vol(close: pd.Series, days: int = 60, annualize: float = 252.0) -> float:
    """历史 N 日真实波动率（年化）：对数收益率的日标准差 × sqrt(年化)。"""
    r = np.log(close / close.shift(1)).dropna()
    if len(r) < 5:
        return float("nan")
    r = r.tail(days)
    return float(r.std(ddof=0) * np.sqrt(annualize))


def winsorize(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    """分位数去极值（缩尾）。"""
    s = s.astype(float)
    ql, qh = s.quantile(lo), s.quantile(hi)
    return s.clip(ql, qh)


def zscore(s: pd.Series) -> pd.Series:
    """截面标准化。"""
    s = s.astype(float)
    m, sd = s.mean(), s.std(ddof=0)
    if sd == 0 or pd.isna(sd):
        return s.mul(0.0)
    return (s - m) / sd


def _raw_value(df: pd.DataFrame) -> pd.Series:
    """价值因子：账面市值比 + 盈利收益率，二者取可用者的平均。"""
    idx = df.index
    btob = np.where(df["pb"] > 0, 1.0 / df["pb"], np.nan)
    # 盈利收益率 = net_profit(f45, 东财 TTM 口径)/总市值。
    # net_profit<=0 时视为无盈利收益(=0, 而非 NaN)：避免"低PB但亏损"的价值陷阱票
    # 退化成只看 1/PB 而排进前排——亏损股不该因 PB 低就被当"便宜"。
    etop = np.where(df["mktcap"] > 0,
                    np.where(df["net_profit"] > 0, df["net_profit"] / df["mktcap"], 0.0),
                    np.nan)
    zv = pd.Series(btob, index=idx)
    ze = pd.Series(etop, index=idx)
    zv = zscore(winsorize(zv)).replace([np.inf, -np.inf], np.nan)
    ze = zscore(winsorize(ze)).replace([np.inf, -np.inf], np.nan)
    val = pd.concat([zv, ze], axis=1).mean(axis=1, skipna=True)
    return val.fillna(0.0)


def _raw_quality(df: pd.DataFrame) -> pd.Series:
    """质量因子：ROE + 毛利率 + 净利同比，可用者平均。"""
    parts = []
    for c in ["roe", "gross_margin", "np_yoy"]:
        if c in df.columns:
            z = zscore(winsorize(df[c].astype(float)))
            parts.append(z)
    if not parts:
        return pd.Series(0.0, index=df.index)
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True).fillna(0.0)


def _raw_momentum(df: pd.DataFrame, cfg: Config | None = None) -> pd.Series:
    """动量因子：优先"中期动量剔近月反转"（12-1 式），缺失时回退单期 ret_60。

    单期 60 日动量在 A股夹在短期反转与中长期动量之间、有效性偏弱。当 cli 已补算
    ret_120（中长期窗口涨幅）与 ret_20（近月涨幅）两列时，取 mid = ret_120 − w·ret_20，
    把近月强反转剔除。缺任一列/全空时回退 ret_60，再缺则归 0。
    """
    if cfg is not None and "ret_120" in df.columns and "ret_20" in df.columns:
        r120 = df["ret_120"].astype(float)
        r20 = df["ret_20"].astype(float)
        if r120.notna().any():
            mid = r120 - cfg.momentum_reverse_weight * r20
            return zscore(winsorize(mid)).fillna(0.0)
    if "ret_60" not in df.columns or df["ret_60"].isna().all():
        return pd.Series(0.0, index=df.index)
    return zscore(winsorize(df["ret_60"].astype(float))).fillna(0.0)


def _raw_lowvol(df: pd.DataFrame, vol_map: dict | None = None) -> pd.Series:
    """低波动：优先用历史真实波动率（年化）。

    行为约定（与 config.vol_kline_deadline 注释一致）：
    - vol_map 非空且有值：覆盖的用波动率 z-score，未覆盖的归 0（中性）。
      不引入单日振幅噪声——振幅代理噪声大，部分覆盖时中性比噪声更稳。
    - vol_map 为空/None：回退到当日振幅代理（此时所有股票同等缺历史，用振幅
      保持因子还有区分度）。
    """
    if vol_map:
        vols = df["code"].astype(str).map(
            lambda c: (vol_map.get(c) if c in (vol_map or {}) else None))
        if vols.notna().any():
            v = pd.to_numeric(vols, errors="coerce")
            return -zscore(winsorize(v)).fillna(0.0)
    if "amplitude" not in df.columns:
        return pd.Series(0.0, index=df.index)
    return -zscore(winsorize(df["amplitude"].astype(float)))


def size_neutralize(df: pd.DataFrame, factor: pd.Series, cfg: Config) -> pd.Series:
    """市值中性化：按市值分位桶内去均值，消除大小盘对因子的污染。

    不做中性化的因子可能只是因为“偏小市值”而显得有效。
    """
    if not cfg.size_neutral or factor.isna().all():
        return factor
    buckets = pd.qcut(df["mktcap"].rank(method="first"), cfg.size_buckets, labels=False)
    out = factor.groupby(buckets).transform(lambda x: x - x.mean())
    return out


def factor_corr(df: pd.DataFrame) -> pd.DataFrame:
    """四因子两两相关矩阵（去相关诊断）：价值/质量/动量/低波高度相关意味着隐性重复计分。

    本函数只输出诊断，不改因子——完整正交化会破坏回测口径。用户可据此调权重或
    对强相关因子对做残差化。缺失的因子列自动跳过。
    """
    cols = [c for c in ("f_value", "f_quality", "f_momentum", "f_lowvol") if c in df.columns]
    if len(cols) < 2:
        return pd.DataFrame()
    return df[cols].corr()


def industry_policy_bonus(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """行业/产业政策因子：命中政策扶持行业关键词 → +1（再乘配置加成），否则 0。

    作为独立因子列保留，综合分里以加法并入（可微调权重）。
    """
    ind = df["industry"].astype(str)
    hit = pd.Series(0.0, index=df.index)
    for kw in cfg.industry_bonus_kw:
        hit = hit.where(~ind.str.contains(kw, na=False, case=False), cfg.industry_bonus)
    return hit


def compute_factors(df: pd.DataFrame, cfg: Config, vol_map: dict | None = None) -> pd.DataFrame:
    """输入清洗后的股票池，输出带各因子原始分与综合分的 DataFrame。vol_map: {code: close_Series}。"""
    d = df.copy()

    d["f_value"] = _raw_value(d)
    d["f_quality"] = _raw_quality(d)
    d["f_momentum"] = _raw_momentum(d, cfg)
    d["f_lowvol"] = _raw_lowvol(d, vol_map)
    d["f_industry"] = industry_policy_bonus(d, cfg)

    # 市值中性化（可选）
    for c in ["f_value", "f_quality", "f_momentum", "f_lowvol"]:
        d[c] = size_neutralize(d, d[c], cfg)
    # 行业政策因子不中性化（本身是离散政策性加分）

    # 综合分 = 纯四因子分（价值/质量/动量/低波动）。行业政策加成 f_industry 是
    # 离散政策性加分，与 z-score 因子不同量纲，不混进纯因子分——在精调层(见 cli 的
    # score_adj)单独并入，避免污染因子回测的归因口径。
    d["score"] = (
        cfg.w_value * d["f_value"]
        + cfg.w_quality * d["f_quality"]
        + cfg.w_momentum * d["f_momentum"]
        + cfg.w_lowvol * d["f_lowvol"]
    )
    d["rank"] = d["score"].rank(ascending=False, method="first")
    return d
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


def winsorize(s: pd.Series, sigma: float | None = 2.5,
              lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    """去极值：默认 2.5σ 截断（聚宽 CNE5 口径），sigma<=0 时回退分位缩尾。

    σ 截断按分布形状压极值：1%/99% 分位缩尾对 320% 这种极端涨幅仍留肥尾
    （z 后峰度 3.7+，让动量因子单票拿到 +4.3σ），σ 截断把超 2.5σ 的值压回边界。
    """
    s = s.astype(float)
    if sigma is not None and sigma > 0:
        m, sd = s.mean(), s.std(ddof=0)
        if not pd.isna(sd) and sd > 0:
            return s.clip(m - sigma * sd, m + sigma * sd)
    ql, qh = s.quantile(lo), s.quantile(hi)
    return s.clip(ql, qh)


def zscore(s: pd.Series) -> pd.Series:
    """截面标准化。"""
    s = s.astype(float)
    m, sd = s.mean(), s.std(ddof=0)
    if sd == 0 or pd.isna(sd):
        return s.mul(0.0)
    return (s - m) / sd


def rank_zscore(s: pd.Series) -> pd.Series:
    """秩正态化（inverse normal transform）：横截面分位 → 正态反函数。

    抗肥尾：z-score 对 320% 极端涨幅会给 +4.3σ（峰度 3.7），秩变换把分布拉回
    近似正态（峰度≈0），动量方差贡献实测 30.4%→20%、质量 28.7%→42.3%——
    权重是标称值，分布形状才是实际影响力；秩变换让标称权重恢复真实含义。
    """
    from scipy.stats import norm
    s = s.astype(float)
    r = s.rank(method="average")
    n = int(r.notna().sum())
    if n < 10:
        return s.mul(0.0)
    u = (r - 0.5) / n
    return pd.Series(norm.ppf(u), index=s.index)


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


def _raw_quality(df: pd.DataFrame, cfg: Config | None = None) -> pd.Series:
    """质量因子：ROE + 毛利率 + 净利同比 + 营收同比 + 资产负债率(负)，可用者加权。

    子因子权重来自 cfg.quality_w（默认 1:1:1:0.5:0.5），对存在的列归一化后
    加权平均。负债率方向为负（低负债质地好）。列缺失自动跳过——东财快照
    新加 f41(营收同比)/f57(资产负债率) 后五子因子齐，旧快照/新浪源缺列时
    自动退化为三子因子，不崩。
    """
    cfg = cfg or Config()
    parts: list[pd.Series] = []
    weights: list[float] = []
    for c, w in cfg.quality_w.items():
        if c not in df.columns:
            continue
        col = df[c].astype(float)
        if col.notna().sum() < 20:
            continue
        z = zscore(winsorize(col, cfg.winsor_sigma))
        if c == "debt":
            z = -z                      # 负债率负向：低负债质地好
        parts.append(z)
        weights.append(w)
    if not parts:
        return pd.Series(0.0, index=df.index)
    wsum = sum(weights)
    # 按位置相乘：pd.concat 的列名是各子因子名（roe/debt…），不能与整数 index 的
    # 权重 Series 做 pandas 对齐（会并集错位全 NaN）。转 numpy 按位置加权。
    arr = pd.concat(parts, axis=1).to_numpy(dtype=float)
    arr = np.where(np.isnan(arr), 0.0, arr)          # NaN 子因子贡献 0（与 skipna 等价）
    return pd.Series(arr @ (np.array(weights) / wsum), index=df.index).fillna(0.0)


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


def _raw_liquidity(df: pd.DataFrame) -> pd.Series:
    """流动性因子：20日换手率均值，负向（A股低换手溢价，实证稳定）。

    换手率高 = 投机度/游资换手活跃 → 未来收益低；低换手 = 筹码沉淀 → 溢价。
    优先 turnover20（东财 K 线 f61 均值，pull 抓取），缺失回退当日换手
    （新浪快照 turnover），再缺归 0（中性）。与低波因子同模式：部分覆盖
    时缺失归 0，不引入单日噪声。
    """
    for c in ("turnover20", "turnover"):
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any():
            v = pd.to_numeric(df[c], errors="coerce")
            return -zscore(winsorize(v)).fillna(0.0)
    return pd.Series(0.0, index=df.index)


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
    """五因子两两相关矩阵（去相关诊断）：价值/质量/动量/低波/流动性高度相关
    意味着隐性重复计分。只输出诊断不改因子。缺失的因子列自动跳过。"""
    cols = [c for c in ("f_value", "f_quality", "f_momentum", "f_lowvol", "f_liquidity")
            if c in df.columns]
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


def industry_neutralize(df: pd.DataFrame, factor: pd.Series, cfg: Config) -> pd.Series:
    """行业中性化：因子在行业内去均值（银行和银行比）。

    负债率/换手率/估值天然带行业结构——银行负债率 90%+ 但并非质地差，
    全市场横截面比较会系统性误杀。行业内去均值后，比较基准是同行业。
    行业缺失（NaN/''）的股票不做中性化（保持原值，不误杀）。
    """
    if not cfg.industry_neutral or "industry" not in df.columns:
        return factor
    ind = df["industry"].astype(str).fillna("")
    has_ind = (ind != "") & (ind != "nan")
    if has_ind.sum() < 50:
        return factor
    # 显式 float：factor 可能是 int64（测试合成），.loc 赋 float 值会 LossySetitemError
    out = factor.copy().astype(float)
    out.loc[has_ind] = (factor[has_ind].groupby(ind[has_ind]).transform(
        lambda x: x - x.mean()))
    return out


def add_momentum_columns(df: pd.DataFrame, closes: dict,
                         cfg: Config) -> pd.DataFrame:
    """用已抓 K 线收盘补算 P1 中期动量列（ret_120 / ret_20）。

    主链路（pull）与降级路径（cli）共用，保证两处口径一致：
    动量 = ret_120 − w·ret_20（12-1 式，剔近月反转；A股 ≤1 月强反转）。
    缺失 code 的列置 NaN → _raw_momentum 自动回退单期 ret_60，再缺归 0。
    单只护栏：收盘为 0/NaN/不足窗口 → NaN，只丢这一只不毁整批。
    """
    def _ret_n(s, n):
        if s is None or len(s) <= n:
            return float("nan")
        base = s.iloc[-1 - n]
        if not base or base != base or base <= 0:
            return float("nan")
        return float((s.iloc[-1] / base - 1) * 100)

    out = df.copy()
    out["ret_120"] = out["code"].astype(str).map(
        lambda c: _ret_n(closes.get(str(c).zfill(6)), cfg.momentum_window))
    out["ret_20"] = out["code"].astype(str).map(
        lambda c: _ret_n(closes.get(str(c).zfill(6)), cfg.momentum_reverse_win))
    return out


def compute_factors(df: pd.DataFrame, cfg: Config, vol_map: dict | None = None) -> pd.DataFrame:
    """输入清洗后的股票池，输出带各因子原始分与综合分的 DataFrame。vol_map: {code: close_Series}。"""
    d = df.copy()

    # ROE 口径保护（P1-2）：f37 异常值（亏损/未盈利公司的 +115% 等，与 F10 ROEJQ
    # 打架）超出 [clamp_min, clamp_max] → NaN，质量因子只对剩余子因子归一化。
    if "roe" in d.columns:
        r = pd.to_numeric(d["roe"], errors="coerce")
        d["roe"] = r.where(r.between(cfg.roe_clamp_min, cfg.roe_clamp_max))

    # 统一标准化：raw → 2.5σ 去极值 → (秩正态化 | z-score) → 市值/行业双重中性化
    def _std(col: pd.Series) -> pd.Series:
        s = winsorize(col, cfg.winsor_sigma)
        z = rank_zscore(s) if cfg.rank_normalize else zscore(s)
        return size_neutralize(d, industry_neutralize(d, z, cfg), cfg)

    d["f_value"] = _raw_value(d)          # 内部已含 z 化+缩尾+中性化
    d["f_quality"] = _raw_quality(d, cfg)
    d["f_momentum"] = _raw_momentum(d, cfg)
    d["f_lowvol"] = _raw_lowvol(d, vol_map)
    d["f_liquidity"] = _raw_liquidity(d)
    d["f_industry"] = industry_policy_bonus(d, cfg)   # 离散政策加分，不中性化

    # 标准化 + 中性化（价值已在 _raw_value 内部做过；这里统一再做一遍等价处理）
    for c in ["f_value", "f_quality", "f_momentum", "f_lowvol", "f_liquidity"]:
        d[c] = _std(d[c])
    # 行业政策因子不中性化（本身是离散政策性加分）

    # 综合分 = 纯五因子分（价值/质量/动量/低波动/流动性）。行业政策加成 f_industry
    # 是离散政策性加分，与 z-score 因子不同量纲，不混进纯因子分——在精调层
    # (score_adj) 单独并入，避免污染因子回测的归因口径。
    d["score"] = (
        cfg.w_value * d["f_value"]
        + cfg.w_quality * d["f_quality"]
        + cfg.w_momentum * d["f_momentum"]
        + cfg.w_lowvol * d["f_lowvol"]
        + cfg.w_liquidity * d["f_liquidity"]
    )
    d["rank"] = d["score"].rank(ascending=False, method="first")
    return d
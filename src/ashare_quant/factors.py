"""因子计算：去极值 → 中性化（回归残差）→ 秩正态化 → 加权合成。

处理顺序（2026-12 修正）：
    winsorize(2.5σ) → neutralize(OLS 残差: 1 + log 流通市值 + 行业哑变量)
    → rank_zscore（秩正态化，输出按构造为单位 sd）→ score = Σ sqrt(target_i)·f_i

为什么是这个顺序：
- 旧顺序 winsorize → rank_z → 行业/市值桶去均值：秩变换的"均匀分位"被后面的
  groupby demean 破坏（尾部又被拉回长尾），且中性化后各因子 sd 掉到 0.69~0.87
  不齐 —— 实测权重 0.40 的质量因子吃掉综合分 63% 的方差，动量只占 10%，
  名义五因子实际是"质量单因子"。
- 现在先把中性化做干净（连续市值回归残差，替代 5 分位桶内去均值），再秩正态化，
  输出天然单位 sd，于是"权重 = 目标方差占比"的语义成立（exposure = sqrt(target)）。
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .config import Config

# 可加权因子列（merge_lowrisk=False 时低波/低换手各自成一个槽位）
# f_margin（融资余额变化）/ f_holder（股东户数环比）2026-12 起进因子表但默认 0
# 权重：先攒单因子 IC 再给权，避免拍脑袋加权污染现有四因子体系。
FACTOR_COLS = ("f_value", "f_quality", "f_momentum", "f_lowvol", "f_liquidity",
               "f_margin", "f_holder")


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
    近似正态（峰度≈0），输出按构造为单位 sd——这是"权重=方差占比"成立的前提。
    """
    from scipy.stats import norm
    s = s.astype(float)
    r = s.rank(method="average")
    n = int(r.notna().sum())
    if n < 10:
        return s.mul(0.0)
    u = (r - 0.5) / n
    return pd.Series(norm.ppf(u), index=s.index)


def _num_col(df: pd.DataFrame, name: str) -> pd.Series:
    """取数值列；缺列返回全 NaN Series（不抛错）。"""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


# ---------------- 中性化（回归残差） ----------------

def _size_series(df: pd.DataFrame) -> pd.Series | None:
    """规模代理：优先流通市值（总市值受限售股扭曲），缺失再回退总市值。"""
    for c in ("floatcap", "mktcap"):
        s = _num_col(df, c)
        if (s > 0).sum() >= 30:
            return s
    return None


def _industry_series(df: pd.DataFrame) -> pd.Series | None:
    """行业列 → 清洗后的 Series（空串/nan 视为缺失）。"""
    if "industry" not in df.columns:
        return None
    ind = df["industry"].astype(str).str.strip()
    return ind.where(~ind.isin(["", "nan", "None", "<NA>"]))


def _design_matrix(df: pd.DataFrame, cfg: Config) -> np.ndarray | None:
    """中性化设计矩阵：[1, log(流通市值), 行业哑变量…]；无可用列返回 None。"""
    n = len(df)
    cols: list[np.ndarray] = []
    if cfg.size_neutral:
        sz = _size_series(df)
        if sz is not None:
            lc = np.log(sz.where(sz > 0))
            med = lc.median()
            if pd.notna(med):
                lc = lc.fillna(med)
                sd = lc.std(ddof=0)
                if pd.notna(sd) and sd > 0:
                    cols.append(((lc - lc.mean()) / sd).to_numpy(dtype=float))
    if cfg.industry_neutral:
        ind = _industry_series(df)
        if ind is not None:
            vc = ind.value_counts()
            keep = [k for k, v in vc.items() if v >= max(2, cfg.industry_min_n)]
            for k in keep[1:]:            # 留一个行业做基准，避免与截距完全共线
                cols.append((ind == k).to_numpy(dtype=float))
    if not cols:
        return None
    return np.column_stack([np.ones(n)] + cols)


def _neutralize(df: pd.DataFrame, factor: pd.Series, cfg: Config) -> pd.Series:
    """OLS 残差中性化：factor ~ 1 + log(流通市值) + 行业哑变量。

    连续市值控制替代旧的分位桶内去均值（桶内仍有市值倾斜）。样本太少
    （<30 或 <列数+5）时不做，返回原值（不误杀小样本）。
    """
    if not (cfg.size_neutral or cfg.industry_neutral):
        return factor
    X = _design_matrix(df, cfg)
    if X is None:
        return factor
    y = pd.to_numeric(factor, errors="coerce").to_numpy(dtype=float)
    m = ~np.isnan(y)
    if m.sum() < max(30, X.shape[1] + 5):
        return factor
    beta, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    resid = y - X @ beta
    out = pd.Series(resid, index=factor.index, dtype=float)
    out[~m] = np.nan
    return out


def standardize(df: pd.DataFrame, s: pd.Series, cfg: Config) -> pd.Series:
    """统一标准化：去极值 → 中性化 → (秩正态化 | z) → 缺失归 0（中性）。

    缺失归 0 的口径：中性 = 该因子不参与加分/减分。低波/换手在 K 线熔断时会部分
    覆盖，缺失股票保持中性比塞单日噪声更稳（沿用旧契约）。
    """
    v = winsorize(pd.to_numeric(s, errors="coerce"), cfg.winsor_sigma)
    v = _neutralize(df, v, cfg)
    z = rank_zscore(v) if cfg.rank_normalize else zscore(v)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def orth_residual(target: pd.Series, base: pd.DataFrame,
                  min_rows: int = 30) -> pd.Series:
    """横截面 OLS 残差：target 对 base 的若干因子回归后取残差（影子权重用）。

    为什么：A 股低 PB 往往也是低波，价值×低波 ρ=0.56（2026-12-11 实测），等权合成
    等于同一批票被计两次分。取残差后 f_lowvol_orth 只保留"与价值/质量/动量无关的
    那部分低波"。只用于 score_shadow 诊断，生产分仍用 f_lowvol（样本不足前不改）。
    样本不足或缺列返回全 NaN（下游中性处理）。
    """
    y = pd.to_numeric(target, errors="coerce")
    cols = list(base.columns)
    if not cols or y.notna().sum() < min_rows:
        return pd.Series(np.nan, index=target.index, dtype=float)
    X = base[cols].apply(pd.to_numeric, errors="coerce")
    ok = y.notna() & X.notna().all(axis=1)
    if int(ok.sum()) < min_rows:
        return pd.Series(np.nan, index=target.index, dtype=float)
    Xm = np.column_stack([np.ones(int(ok.sum())), X[ok].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(Xm, y[ok].to_numpy(dtype=float), rcond=None)
    out = pd.Series(np.nan, index=target.index, dtype=float)
    out.loc[ok] = y[ok].to_numpy(dtype=float) - Xm @ beta
    return out


def industry_neutralize(df: pd.DataFrame, factor: pd.Series, cfg: Config) -> pd.Series:
    """行业中性化（业内去均值）：保留给诊断/单测用。

    打分主链路用 _neutralize 的回归残差口径（业内 + 连续市值）。行业缺失的股票
    不做中性化（保持原值，不误杀）。
    """
    if not cfg.industry_neutral:
        return factor
    ind = _industry_series(df)
    if ind is None:
        return factor
    has_ind = ind.notna()
    if has_ind.sum() < 50:
        return factor
    # 显式 float：factor 可能是 int64（测试合成），.loc 赋 float 值会 LossySetitemError
    out = factor.copy().astype(float)
    out.loc[has_ind] = (factor[has_ind].groupby(ind[has_ind]).transform(
        lambda x: x - x.mean()))
    return out


def size_neutralize(df: pd.DataFrame, factor: pd.Series, cfg: Config) -> pd.Series:
    """[兼容旧接口] 市值分位桶内去均值。新链路请用 _neutralize（连续市值回归残差）。"""
    if not cfg.size_neutral or factor.isna().all():
        return factor
    cap = _size_series(df)
    if cap is None:
        return factor
    buckets = pd.qcut(cap.rank(method="first"), getattr(cfg, "size_buckets", 5), labels=False)
    return factor.groupby(buckets).transform(lambda x: x - x.mean())


# ---------------- 权重（目标方差占比 → exposure） ----------------

def factor_targets(cfg: Config | None = None) -> dict[str, float]:
    """各因子的目标方差占比（归一化，和为 1）。

    merge_lowrisk=True 时低波与低换手合并为 f_lowrisk 一个槽位，两者占比相加
    （ρ=0.60，分开给权重等于重复计分）；False 时各自独立（便于 A/B 回测）。
    """
    cfg = cfg or Config()
    t = {"f_value": float(cfg.w_value), "f_quality": float(cfg.w_quality),
         "f_momentum": float(cfg.w_momentum)}
    # 资金面/筹码面（默认 0）：只在给了非零权重后才进目标占比，不影响现有标定
    t["f_margin"] = float(getattr(cfg, "w_margin", 0.0))
    t["f_holder"] = float(getattr(cfg, "w_holder", 0.0))
    if getattr(cfg, "merge_lowrisk", True):
        t["f_lowrisk"] = float(cfg.w_lowvol) + float(cfg.w_liquidity)
    else:
        t["f_lowvol"] = float(cfg.w_lowvol)
        t["f_liquidity"] = float(cfg.w_liquidity)
    t = {k: max(v, 0.0) for k, v in t.items()}
    s = sum(t.values())
    if s <= 0:
        return {k: 0.0 for k in t}
    return {k: v / s for k, v in t.items()}


def score_exposure(cfg: Config | None = None) -> dict[str, float]:
    """综合分里各因子的 exposure = sqrt(目标方差占比)。

    因子经"去极值→中性化→秩正态化"后近似单位 sd，Σ exposure_i·f_i 的方差占比
    才等于 target（相关性会带来少量偏差，用 variance_attribution 实测校验）。
    """
    return {k: float(np.sqrt(v)) for k, v in factor_targets(cfg or Config()).items()}


def weight_fingerprint(cfg: Config | None = None) -> str:
    """权重指纹：写进快照存档，权重变更后回测样本可分段（不同体系的 score 不混算）。

    只对「传统五因子槽位」取指纹（含 0 权重槽位），新加的 f_margin/f_holder 在
    0 权重时不参与——否则新增零权重因子会让历史产物的 wfp 全部失配，版本守卫误报。
    """
    parts = [f"{k}={v:.4f}" for k, v in sorted(factor_targets(cfg or Config()).items())
             if k not in ("f_margin", "f_holder") or v > 0]
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:8]


def variance_attribution(df: pd.DataFrame, cfg: Config | None = None) -> dict[str, float]:
    """实测方差归因：w_i·cov(f_i, score)/var(score)，和恰为 1（精确分解）。

    因子间相关 ≠ 0 时 cov(f_i,score)/var 本身不求为 1，必须乘 exposure w_i：
    var(score)=Σ_i w_i·cov(f_i,score)。share_i ≈ t_i + Σ_{j≠i}√(t_i·t_j)·ρ_ij，
    所以"目标占比"与实际占比的差就是因子相关带来的交叉项——用它校验标定。
    """
    cfg = cfg or Config()
    if "score" not in df.columns:
        return {}
    score = pd.to_numeric(df["score"], errors="coerce")
    var = score.var(ddof=0)
    if not pd.notna(var) or var <= 0:
        return {}
    out: dict[str, float] = {}
    for c, w in score_exposure(cfg).items():
        if c in df.columns and w > 0:
            out[c] = float(w * pd.to_numeric(df[c], errors="coerce").cov(score, ddof=0) / var)
    return out


# ---------------- 各因子原始值 ----------------

def _raw_value(df: pd.DataFrame) -> pd.Series:
    """价值因子：账面市值比 + 盈利收益率，取可用者的平均（内部 z 化后合并）。"""
    pb = _num_col(df, "pb")
    mkt = _num_col(df, "mktcap")
    npf = _num_col(df, "net_profit")
    btob = np.where((pb > 0).to_numpy(), (1.0 / pb.where(pb > 0)).to_numpy(), np.nan)
    # 盈利收益率 = net_profit(东财 TTM)/总市值。
    # 亏损（<=0）→ 0：避免"低 PB 但亏损"的价值陷阱票退化成只看 1/PB 进前排。
    # 缺数据（NaN）→ NaN：不能当 0！否则价值因子只剩 1/PB 一半离散度
    # （实测 sd 0.69→0.50，方差 -47%），降级日与东财日的 score 混不可比。
    etop = np.where(
        (mkt > 0).to_numpy(),
        np.where(npf.notna().to_numpy(),
                 np.where((npf > 0).to_numpy(), (npf / mkt).fillna(0.0).to_numpy(), 0.0),
                 np.nan),
        np.nan,
    )
    zv = zscore(winsorize(pd.Series(btob, index=df.index)))
    ze = zscore(winsorize(pd.Series(etop, index=df.index)))
    return pd.concat([zv, ze], axis=1).mean(axis=1, skipna=True)


def _raw_quality(df: pd.DataFrame, cfg: Config | None = None) -> pd.Series:
    """质量因子：ROE（水平）+ 净利同比（成长）+ 资产负债率（负向杠杆），可用者加权。

    2026-12 降维：毛利/营收同比与 ROE/净利同比高度共线（综合分与三者秩相关
    0.50/0.40/0.36），默认权重 0（仍作为诊断列与 AI 喂料保留）。列缺失自动跳过。
    一次性损益票（oneoff_profit=True）的 roe/np_yoy 已在 compute_factors 置 NaN：
    净利>营收 或 净利暴增但营收负增长 → 两个子因子都失真，中性处理（贡献 0）。
    """
    cfg = cfg or Config()
    parts: list[pd.Series] = []
    weights: list[float] = []
    for c, w in cfg.quality_w.items():
        if w == 0 or c not in df.columns:
            continue
        col = pd.to_numeric(df[c], errors="coerce")
        if col.notna().sum() < 20:
            continue
        z = zscore(winsorize(col, cfg.winsor_sigma))
        if c == "debt":
            z = -z                      # 负债率负向：低负债质地好
        parts.append(z)
        weights.append(w)
    if not parts:
        return pd.Series(np.nan, index=df.index, dtype=float)
    wsum = sum(weights)
    # 按位置相乘：pd.concat 的列名是各子因子名（roe/debt…），不能与整数 index 的
    # 权重 Series 做 pandas 对齐（会并集错位全 NaN）。转 numpy 按位置加权。
    arr = pd.concat(parts, axis=1).to_numpy(dtype=float)
    arr = np.where(np.isnan(arr), 0.0, arr)          # NaN 子因子贡献 0（与 skipna 等价）
    return pd.Series(arr @ (np.array(weights) / wsum), index=df.index)


def _raw_momentum(df: pd.DataFrame, cfg: Config | None = None) -> pd.Series:
    """动量因子：12-1 式中期动量（ret_120 − w·ret_20），逐只回退单期 ret_60。

    A股 ≤1 月强反转、3-12 月动量有效，单期 60 日动量夹在两者之间。ret_120/ret_20
    由 add_momentum_columns 用 K 线补算；某只票算不出 ret_120（停牌/次新/K线熔断）
    时**逐只**回退 ret_60（旧实现只在整列全空时回退，部分缺失静默归 0）。
    """
    ret60 = _num_col(df, "ret_60")
    if cfg is not None and "ret_120" in df.columns and "ret_20" in df.columns:
        r120 = _num_col(df, "ret_120")
        r20 = _num_col(df, "ret_20")
        mid = (r120 - cfg.momentum_reverse_weight * r20).fillna(ret60)
        if mid.notna().any():
            return mid
    if ret60.notna().any():
        return ret60
    return pd.Series(0.0, index=df.index, dtype=float)


def _raw_lowvol(df: pd.DataFrame, vol_map: dict | None = None) -> pd.Series:
    """低波动原始值（取负，越高越好）：优先历史年化波动率，缺失回退当日振幅。

    vol_map: {code: 年化波动率 float}。部分覆盖时未覆盖的置 NaN（由 standardize
    归一后填 0 = 中性，不引入单日振幅噪声）；vol_map 全空才用当日振幅代理。
    """
    if vol_map:
        vols = df["code"].astype(str).str.zfill(6).map(vol_map)
        v = pd.to_numeric(vols, errors="coerce")
        if v.notna().any():
            return -v
    return -_num_col(df, "amplitude")


def _raw_liquidity(df: pd.DataFrame) -> pd.Series:
    """流动性原始值（取负，越高越好）：20 日换手均值优先，缺失回退当日换手。

    2026-12 起仅作诊断/存档用：换手率退出 alpha 打分（w_liquidity=0），低换手
    溢价在 A 股 2017 后衰减、与低波 ρ=0.60 重复计分、实盘容量差。换手率现在
    只做可交易性硬约束（apply_liquidity_filter）与热度抬升信号（heat_signal）。
    """
    for c in ("turnover20", "turnover"):
        v = _num_col(df, c)
        if v.notna().any():
            return -v
    return pd.Series(np.nan, index=df.index, dtype=float)


def _raw_margin(df: pd.DataFrame) -> pd.Series:
    """融资余额变化原始值（正 = 杠杆资金流入）：margin_chg20 已是 20 日变化率。

    两融仅覆盖标的证券（~4300 只），非标的不参与（NaN → 中性）。冷启动前 20 个
    交易日 margin_hist 不足 → 整列为空 → 归 0 中性，不虚增分数。
    """
    return _num_col(df, "margin_chg20")


def _raw_holder(df: pd.DataFrame) -> pd.Series:
    """股东户数环比原始值（取负，越高越好）：户数减少 = 筹码集中 = 加分。

    东财 HOLDER_NUM_RATIO 为较上期变动（%），季频慢变；缺失归 0 中性。
    """
    return -_num_col(df, "holder_chg")


def apply_liquidity_filter(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """可交易性硬约束（打分前剔除，2026-12 用户确认方案）。

    换手率不再是收益方向因子，只回答"能不能上车/下车"：
      - 20 日均换手 < min_turnover20 → 僵尸股（买不满/卖不掉，回测收益拿不到）
      - 20 日均换手 > max_turnover20 → 游资投机/拥挤（次日反转、滑点大）
      - 20 日日均|日收益| ≥ vol_cap → 暴涨暴跌票（InStock 低ATR成长同口径，
        日均巨震的题材炒作股给不出稳定排序，剔除）
    数据缺失（降级路径）一律保留——"没有数据"不等于"不合格"，下游因子归 0 中性。
    2026-12-09 修：**只认 turnover20，绝不回退当日换手**。旧实现列缺失时回退
    turnover，而 turnover 是盘中累计口径（早盘天然 <0.5%），把卫星化学这类
    大盘低换手票系统性误杀（实测 10:33 快照 0.37% 被剔、同日 14:05 全日 0.6%
    通过）。turnover20 由 K 线算、盘中几乎不漂移，缺它说明数据源没给 → 保留。
    """
    d = df.copy()
    n0 = len(d)
    t20 = _num_col(d, "turnover20")
    keep = pd.Series(True, index=d.index)
    if cfg.min_turnover20 > 0:
        keep &= t20.isna() | (t20 >= cfg.min_turnover20)
    if cfg.max_turnover20 > 0:
        keep &= t20.isna() | (t20 <= cfg.max_turnover20)
    # 成交额权威门槛：20 日均额（结构化流动性，与钟表无关）。用日均而不是
    # 当日额，是因为单日额受一次性因素（大宗、指数调仓、涨停放量）污染，
    # 明天又换一个口径 → 门槛天天跳。amt20 缺失（新股历史<5根）保留。
    a20 = _num_col(d, "amt20")
    if cfg.min_amount > 0 and a20.notna().any():
        keep &= a20.isna() | (a20 >= cfg.min_amount)
    d = d[keep]
    if cfg.exclude_volatile and "absr20" in d.columns:
        a = pd.to_numeric(d["absr20"], errors="coerce")
        d = d[a.isna() | (a < cfg.vol_cap)]
    if len(d) < n0:
        print(f"      流动性硬约束剔除 {n0 - len(d)} 只"
              f"（换手区间[{cfg.min_turnover20}%,{cfg.max_turnover20}%]"
              f"{'/暴涨暴跌' if cfg.exclude_volatile else ''}），剩 {len(d)} 只")
    elif "turnover20" not in d.columns:
        print("      流动性硬约束跳过：快照无 turnover20 列（旧库/降级源），"
              "不按盘中换手误杀，全部保留")
    # K 线缺失剔除（2026-12-19）：缺 turnover20 的票既躲过换手/成交额/波动过滤，低波因子
    # 又只能记 0 中性 → 等于未验证就进打分池（12-18 有 43% 的打分池、14/50 只在榜）。
    # 仅当整体覆盖 ≥ kline_required_min_cov 时启用，防全源熔断日把池子清空。
    if getattr(cfg, "kline_required", False) and "turnover20" in d.columns and len(t20):
        cov = float(t20.notna().mean())
        if cov >= float(getattr(cfg, "kline_required_min_cov", 0.5)):
            miss = _num_col(d, "turnover20").isna()
            n_miss = int(miss.sum())
            if n_miss:
                d = d[~miss]
                print(f"      K线缺失剔除 {n_miss} 只（K线覆盖 {cov:.0%}，"
                      f"KLINE_REQUIRED），剩 {len(d)} 只")
        else:
            print(f"      K线覆盖 {cov:.0%} < {float(getattr(cfg, 'kline_required_min_cov', 0.5)):.0%}，"
                  f"跳过 K线缺失剔除（避免把池子清空）")
    return d


def heat_signal(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """热度/关注度抬升信号（替代旧的"低换手 = 好"打分，2026-12）。

    5 日均换手 / 20 日均换手 ≥ heat_ratio 且当日量比 ≥ heat_vol_ratio → 资金关注度
    正在抬升（与 InStock「放量上涨」同源，量比条件缺列时只要求换手比）。
    只奖励"相对自身放量"，不做水平方向打分；产出 σ 单位小额加分（heat_bonus）。
    """
    out = pd.Series(0.0, index=df.index, dtype=float)
    if not {"turnover5", "turnover20"}.issubset(df.columns):
        return out
    t5 = pd.to_numeric(df["turnover5"], errors="coerce")
    t20 = pd.to_numeric(df["turnover20"], errors="coerce")
    cond = (t20 > 0) & (t5 / t20 >= cfg.heat_ratio)
    if "vol_ratio" in df.columns:
        vr = pd.to_numeric(df["vol_ratio"], errors="coerce")
        cond = cond & (vr >= cfg.heat_vol_ratio)
    return cond.fillna(False).astype(float) * float(cfg.heat_bonus)


def factor_corr(df: pd.DataFrame) -> pd.DataFrame:
    """因子两两相关矩阵（去相关诊断）：高度相关意味着隐性重复计分。只诊断不改因子。"""
    cols = [c for c in ("f_value", "f_quality", "f_momentum", "f_lowvol",
                        "f_liquidity", "f_lowrisk") if c in df.columns]
    if len(cols) < 2:
        return pd.DataFrame()
    return df[cols].corr()


def industry_policy_bonus(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """行业/产业政策因子：命中政策扶持行业关键词 → +1（再乘配置加成），否则 0。"""
    if "industry" not in df.columns:
        return pd.Series(0.0, index=df.index)
    ind = df["industry"].astype(str)
    hit = pd.Series(0.0, index=df.index)
    for kw in cfg.industry_bonus_kw:
        hit = hit.where(~ind.str.contains(kw, na=False, case=False), cfg.industry_bonus)
    return hit


def add_momentum_columns(df: pd.DataFrame, closes: dict,
                         cfg: Config) -> pd.DataFrame:
    """用已抓 K 线收盘补算 P1 中期动量列（ret_120 / ret_20）。

    主链路（pull）与降级路径（cli）共用，保证两处口径一致：
    动量 = ret_120 − w·ret_20（12-1 式，剔近月反转；A股 ≤1 月强反转）。
    单只护栏：收盘为 0/NaN/不足窗口 → NaN，只丢这一只不毁整批；下游逐只回退 ret_60。
    """
    def _ret_n(s, n):
        if s is None or len(s) <= n:
            return float("nan")
        base = s.iloc[-1 - n]
        if not base or base != base or base <= 0:
            return float("nan")
        return float((s.iloc[-1] / base - 1) * 100)

    out = df.copy()
    keys = out["code"].astype(str).str.zfill(6)
    out["ret_120"] = keys.map(lambda c: _ret_n(closes.get(c), cfg.momentum_window))
    out["ret_20"] = keys.map(lambda c: _ret_n(closes.get(c), cfg.momentum_reverse_win))
    return out


def flag_oneoff_profit(df: pd.DataFrame, cfg: Config | None = None) -> pd.Series:
    """识别一次性损益票（质量因子防失真，2026-12-09；低基数判据 2026-12-11 补）。

    判据（任一命中即标 True）：
      1) 净利 > 营收（营收>0 时）——营业外收益/出售资产等非经常性损益主导利润，
         最典型：好想你 2026Q3 净利 11.7 亿 > 营收 10.3 亿、np_yoy +24939%；
      2) 净利同比 >200% 且 营收同比 <0 ——利润与营收严重背离，增长不可持续；
      3) 净利同比 >200% 且 ROE <5% ——低基数型：去年利润接近 0 时同比爆表，利润不是
         主营能力（实测 2026-12-11：歌华有线 np_yoy +7146% / ROE 0.98% 排到榜二，
         投资净收益占归母 119%）。旧判据要求"营收负增长"，营收还在增长时漏检；
         实测全市场命中 84 只、其中 3 只进 Top50，剔除后只换 3 个名次，代价小。
    命中后 compute_factors 会把 roe/np_yoy 置 NaN：ROE 与净利同比由同一笔
    一次性收益/低基数推高，双双失真，质量因子中性化比"当真"更稳。
    """
    npf = _num_col(df, "net_profit")
    rev = _num_col(df, "revenue")
    npy = _num_col(df, "np_yoy")
    revy = _num_col(df, "revenue_yoy")
    roe = _num_col(df, "roe")
    cfg = cfg or Config()
    flag = pd.Series(False, index=df.index, dtype=bool)
    if npf.notna().any() and rev.notna().any():
        flag |= (npf > rev) & (rev > 0)
    if npy.notna().any() and revy.notna().any():
        flag |= (npy > 200) & (revy < 0)
    g = float(getattr(cfg, "oneoff_npy_growth", 200.0))
    rmax = float(getattr(cfg, "oneoff_roe_max", 5.0))
    if npy.notna().any() and roe.notna().any():
        flag |= (npy > g) & (roe < rmax)
    return flag.fillna(False)


def compute_factors(df: pd.DataFrame, cfg: Config, vol_map: dict | None = None) -> pd.DataFrame:
    """输入清洗后的股票池，输出带各因子分与综合分的 DataFrame。

    vol_map: {code: 年化波动率 float}（fetch_pool_kline_stats 的产物）。
    """
    d = df.copy()

    # 一次性损益票：净利>营收 或 净利暴增但营收负增长 → roe/np_yoy 置 NaN（质量中性）。
    # 必须在 ROE 口径保护与打分之前做，否则失真值会先进 winsorize/中性化。
    d["oneoff_profit"] = flag_oneoff_profit(d, cfg)
    if d["oneoff_profit"].any():
        d.loc[d["oneoff_profit"], ["roe", "np_yoy"]] = np.nan

    # ROE 口径保护（P1-2）：f37 异常值（亏损/未盈利公司的 +115% 等，与 F10 ROEJQ
    # 打架）超出 [clamp_min, clamp_max] → NaN，质量因子只对剩余子因子归一化。
    if "roe" in d.columns:
        r = pd.to_numeric(d["roe"], errors="coerce")
        d["roe"] = r.where(r.between(cfg.roe_clamp_min, cfg.roe_clamp_max))

    # 可交易性硬约束（2026-12）：换手区间 + 暴涨暴跌，必须在打分/标准化之前剔除，
    # 避免污染因子分布（缺失值保留，下游归 0 中性）。
    d = apply_liquidity_filter(d, cfg)

    d["f_value"] = standardize(d, _raw_value(d), cfg)
    d["f_quality"] = standardize(d, _raw_quality(d, cfg), cfg)
    d["f_momentum"] = standardize(d, _raw_momentum(d, cfg), cfg)
    d["f_lowvol"] = standardize(d, _raw_lowvol(d, vol_map), cfg)
    # 影子权重（P1-7）：低波对价值/质量/动量取残差，剥离"低 PB 也是低波"的重复计分。
    # 产物只进 score_shadow 与 meta 诊断（榜单重叠度），不参与 select_top。
    if getattr(cfg, "shadow_orth_lowvol", True):
        d["f_lowvol_orth"] = standardize(
            d, orth_residual(d["f_lowvol"],
                             d[["f_value", "f_quality", "f_momentum"]]), cfg)
    d["f_liquidity"] = standardize(d, _raw_liquidity(d), cfg)
    # 资金面/筹码面因子（默认权重 0）：照常计算存档，供 per_factor_ic 攒 IC 验证
    d["f_margin"] = standardize(d, _raw_margin(d), cfg)
    d["f_holder"] = standardize(d, _raw_holder(d), cfg)
    # 低波+低换手合并为"低关注度"槽位（仅当 merge_lowrisk=True 的旧口径 A/B 时启用；
    # 2026-12 起默认关闭，换手率退出打分）。各自已单位化，等权合并后再单位化。
    if getattr(cfg, "merge_lowrisk", False):
        d["f_lowrisk"] = standardize(d, 0.5 * d["f_lowvol"] + 0.5 * d["f_liquidity"], cfg)
    d["f_industry"] = industry_policy_bonus(d, cfg)   # 离散政策加分，不中性化
    # 热度/关注度抬升信号（换手率 5/20 比 + 量比）：σ 单位小额加分，精调层并入。
    d["heat_adj"] = heat_signal(d, cfg)

    # 综合分 = Σ exposure_i·f_i（exposure=sqrt(目标方差占比)），然后整体 z 化：
    # ① 不能把 exposure 归一化到和为 1——那会把方差占比从 (w)² 变回 (w/Σw)²，
    #    "权重=目标方差占比"的语义失效（实测归因变成 134%/110%/…）；
    # ② 合成后 z 化让 score sd 恰为 1，深检/雷区的离散加减分直接可读为 σ 单位。
    # 行业政策加成 f_industry 是离散政策性加分、不同量纲，不混进纯因子分——
    # 在精调层 score_adj 单独并入。
    exp = score_exposure(cfg)
    raw = pd.Series(0.0, index=d.index, dtype=float)
    for c, w in exp.items():
        if c in d.columns and w > 0:
            raw = raw + w * d[c].astype(float)
    d["score"] = zscore(raw)
    if "f_lowvol_orth" in d.columns:
        raw_s = pd.Series(0.0, index=d.index, dtype=float)
        for c, w in exp.items():
            if w <= 0:
                continue
            col = "f_lowvol_orth" if c == "f_lowvol" else c
            if col in d.columns:
                raw_s = raw_s + w * d[col].astype(float)
        d["score_shadow"] = zscore(raw_s)
    d["rank"] = d["score"].rank(ascending=False, method="first")
    return d


def shadow_block(df: pd.DataFrame, cfg: Config | None = None,
                 top_n: int | None = None) -> dict:
    """影子权重诊断块（P1-7）：生产分榜 vs 正交低波分榜的差异，写 meta.json 供观察。

    只回答一个问题：把"低波×价值"的重复计分剥掉后，前 N 名会变多少人。生产分与
    榜单仍用 score（不改权重），样本 <40 个已结算批次前只看不动。
    """
    cfg = cfg or Config()
    n = int(top_n or cfg.top_n)
    if "score_shadow" not in df.columns:
        return {"enabled": False}
    a = pd.to_numeric(df["score"], errors="coerce")
    b = pd.to_numeric(df["score_shadow"], errors="coerce")
    ok = a.notna() & b.notna()
    if int(ok.sum()) < 30:
        return {"enabled": False, "rows": int(ok.sum())}
    try:
        corr = float(a[ok].corr(b[ok], method="spearman"))
    except Exception:
        corr = float("nan")
    top_a = set(df.loc[a.nlargest(n).index, "code"].astype(str))
    top_b = set(df.loc[b.nlargest(n).index, "code"].astype(str))
    return {
        "enabled": True,
        "corr": round(corr, 4),
        "overlap_top": int(len(top_a & top_b)),
        "top_n": n,
        "rows": int(ok.sum()),
        "lowvol_corr_value": round(float(pd.to_numeric(df["f_lowvol"], errors="coerce")
                                        .corr(pd.to_numeric(df["f_value"], errors="coerce"),
                                              method="spearman")), 3),
        "lowvol_corr_value_orth": round(float(pd.to_numeric(df["f_lowvol_orth"], errors="coerce")
                                              .corr(pd.to_numeric(df["f_value"], errors="coerce"),
                                                    method="spearman")), 3),
    }


def attribution_block(df: pd.DataFrame, cfg: Config | None = None) -> dict:
    """标定纪律数据块（写进 meta.json / backtest.json）：

    var_attr   = 实测方差占比（w·cov(f,score)/var）
    target     = 目标方差占比
    factor_corr= 因子两两 Spearman 相关（识别隐性重复计分）
    var_attr_warn = 实测/目标 超出 [0.5, 1.5] 的因子（偏离标定）
    """
    cfg = cfg or Config()
    tgt = factor_targets(cfg)
    va = variance_attribution(df, cfg)
    fc = factor_corr(df)
    warn = [k for k, v in va.items()
            if tgt.get(k, 0) > 0 and (v > 1.5 * tgt[k] or v < 0.5 * tgt[k])]
    pairs: dict[str, float] = {}
    if not fc.empty:
        cols = list(fc.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = fc.iloc[i, j]
                if pd.notna(v):
                    pairs[f"{cols[i]}|{cols[j]}"] = round(float(v), 3)
    return {"var_attr": {k: round(float(v), 4) for k, v in va.items() if pd.notna(v)},
            "target": {k: round(float(v), 4) for k, v in tgt.items()},
            "factor_corr": pairs,
            "var_attr_warn": warn}

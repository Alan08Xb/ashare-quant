"""股票池清洗：剔除无法真实买入 / 质量存疑 / 流动性不足的标的。"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import Config


def _norm_ipo(x):
    """IPO 日期统一为可解析字符串：float 整数(20261128.0)→去 .0；NaN/None→None。
    东财快照的 f26 是数字(20261128 读 CSV 后可能是 float)，baostock 是 '2001-08-27'。"""
    if x is None or (isinstance(x, float) and x != x):
        return None
    s = str(x).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def listing_days(ipo: pd.Series) -> pd.Series:
    """上市自然日数：兼容东财数字格式(20261128)与 baostock 横线格式(2001-08-27)。
    无法解析的返回 NaN（次新过滤时 NaN 不拦截，避免误杀缺数据的票）。"""
    raw = ipo.map(_norm_ipo)
    listed = pd.to_datetime(raw, format="%Y%m%d", errors="coerce")
    listed = listed.fillna(pd.to_datetime(raw, errors="coerce"))
    return (pd.Timestamp(dt.date.today()) - listed).dt.days


def clean_universe(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """对快照做清洗，返回“可买入股票池”。"""
    d = df.copy()

    # 数值化
    for c in ["price", "pct", "amount", "amplitude", "turnover", "pe", "pb",
              "mktcap", "floatcap", "ret_60", "ret_ytd", "roe", "np_yoy",
              "gross_margin", "net_profit"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")

    n_before = len(d)

    # 1) 基本可交易性 + 去重
    d = d.dropna(subset=["code", "price"])
    d = d.drop_duplicates(subset=["code"])
    d = d[d["price"] > 0]
    d = d[d["amount"] > 0]                       # 排除停牌（成交额为 0 或缺失）

    # 2) 排除 ST / *ST / 退市
    if cfg.exclude_st:
        mask = ~d["name"].astype(str).str.contains("ST|退", na=False, case=False)
        d = d[mask]

    # 3) 排除次新（上市不足 N 天）。IPO 日期是 YYYYMMDD 日历串，必须换算成真实自然日差，
    #    不能拿两个日期整数字面值相减——跨月/跨年会虚增（如 20261201-20261128=73 天），
    #    导致次新过滤几乎全年失效。listing_days 兼容东财数字/baostock 横线两种格式。
    days_listed = listing_days(d["ipo_date"])
    d["days_listed"] = days_listed
    d = d[(days_listed.isna()) | (days_listed >= cfg.min_listing_days)]

    # 3a) 剔除亏损股（2026-12 用户确认）：ROE<0 或净利润<0 → 直接出局。
    # 质量因子 40% 权重下，低质量票仍会被价值/动量顶进榜单（实测 Top15 曾现
    # ROE -7.75% 的造纸股），亏损股必须硬剔除。数据缺失（NaN）不剔除。
    if cfg.exclude_loss:
        if "roe" in d.columns:
            r = pd.to_numeric(d["roe"], errors="coerce")
            d = d[r.isna() | (r >= 0)]
        if "net_profit" in d.columns:
            np_ = pd.to_numeric(d["net_profit"], errors="coerce")
            d = d[np_.isna() | (np_ >= 0)]

    # 4) 流动性门槛：成交额 / 流通市值
    d = d[d["amount"] >= cfg.min_amount]
    if cfg.min_float_cap > 0:
        d = d[d["floatcap"] >= cfg.min_float_cap]

    # 5) 排除当日涨停（涨跌幅贴着对应板块涨跌停价，无法真实成交）
    if cfg.exclude_limit_up:
        d["limit_up"] = _is_limit_up(d)
        d = d[~d["limit_up"]]

    # 5a) 量比过热剔除（2026-12）：量比≥3 且当日涨幅≥5% → 当日放量拉升过热，
    # 追高风险大（今天这类票 12 只，Top50 平均 60 日涨幅 22.5%→2.7%）。
    # 量比是单日情绪不参与加权，只做排除过热；温和放量(1.2~2.5)由深检层加分。
    if cfg.vol_ratio_filter and "vol_ratio" in d.columns and "pct" in d.columns:
        vr = pd.to_numeric(d["vol_ratio"], errors="coerce")
        pc = pd.to_numeric(d["pct"], errors="coerce")
        hot = (vr >= cfg.vol_ratio_exclude) & (pc >= cfg.vol_ratio_exclude_pct)
        d = d[~hot.fillna(False)]

    # 5b) 按行业关键词剔除整块板块（默认剔除地产）
    if cfg.exclude_industry_kw:
        m = d["industry"].astype(str).str
        drop = pd.Series(False, index=d.index)
        for kw in cfg.exclude_industry_kw:
            drop = drop | m.contains(kw, na=False)
        d = d[~drop]

    # 6) 市值必须为正
    d = d[d["mktcap"] > 0]

    # 7) 净资产为负（pb<=0，资不抵债）：其 ROE/PE/账面指标无意义，默认排除
    if cfg.exclude_negative_equity:
        d = d[d["pb"] > 0]

    d = d.drop(columns=["days_listed"], errors="ignore")
    d = d.drop(columns=["limit_up"], errors="ignore")
    d.attrs["n_before"] = n_before
    d.attrs["n_after"] = len(d)
    return d


def _is_limit_up(d: pd.DataFrame) -> pd.Series:
    """按板块判断是否涨停。深主板/沪主板 10%，创业板/科创板 20%，北交所 30%。"""
    pct = d["pct"].clip(lower=0)
    code = d["code"].astype(str)
    is_gem_star = code.str.startswith(("300", "301", "688", "689"))
    is_bj = code.str.match(r"^(43|83|87|92)\d{4}$")
    lim = np.where(is_gem_star, 19.5, np.where(is_bj, 29.5, 9.8))
    # 留 0.5% 容差：实际离涨停价差在 0.3% 以内视为涨停附近
    return (lim - pct) <= 0.3


def industry_stats(d: pd.DataFrame) -> str:
    return (f"{d.attrs.get('n_before', '?')} → {d.attrs.get('n_after', '?')} 只 | "
            f"行业数 {d['industry'].nunique()} | "
            f"市值中位数 {d['floatcap'].median()/1e8:.0f} 亿")
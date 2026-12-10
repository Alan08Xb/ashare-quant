"""静态基本面数据库：东财可用日全市场落盘，东财故障日回填慢变因子。

设计动机：东财经常屏蔽 GitHub Actions 机房 IP（返回 502）。而 行业/ROE/毛利率/
净利同比/上市日 这类因子是"慢变数据"（季度级披露），不必每日重抓。因此：

  - 东财快照成功日：把全市场这些慢变列落盘为静态库，随仓库提交跨运行存活。
  - 东财快照失败日（新浪源）：读回这份静态库，回填行业与基本面，让 quality 因子
    与 industry_bonus 在降级路径照样生效，避免退化成"低 PB 银行/高速刷屏"。

列约定与东财快照对齐（见 fetch.FIELD_MAP）：industry/roe/gross_margin/np_yoy/
net_profit/total_assets/revenue/ipo_date。新浪源缺这些列，东财通时补上。
"""

from __future__ import annotations

import datetime as dt
import os

import pandas as pd

# 慢变列：东财快照有、新浪缺、且不随每日行情大变的字段
# 2026-12 扩展：f41(营收同比) / f57(资产负债率) 是质量因子子因子，季度级慢变，
# 东财通日随快照落盘，东财挂日回填，让五子因子质量在降级路径照样生效。
SLOW_COLS = [
    "industry", "roe", "gross_margin", "np_yoy", "net_profit",
    "total_assets", "revenue", "ipo_date", "revenue_yoy", "debt",
]


def static_path(cfg) -> str:
    """静态库 CSV 路径。"""
    return os.path.join(cfg.static_dir, "fundamentals.csv")


def report_dates_path(cfg) -> str:
    return os.path.join(cfg.static_dir, "report_dates.csv")


def holders_path(cfg) -> str:
    return os.path.join(cfg.static_dir, "holders.csv")


def margin_hist_path(cfg) -> str:
    return os.path.join(cfg.static_dir, "margin_hist.csv")


# 辅助慢变列（资金面/筹码面）：快照 merge 后进 history 存档，供因子与点对点校验
AUX_COLS = ["report_date", "notice_date", "holder_num", "holder_chg", "margin_chg20"]


def save_static(snap: pd.DataFrame, cfg) -> bool:
    """把东财快照的慢变列落盘为静态库（全市场）。返回是否写成功。

    仅取当前快照里真实存在的慢变列；至少要有 code + 任意一列才写。
    """
    cols = [c for c in SLOW_COLS if c in snap.columns]
    if not cols:
        return False
    sub = snap[["code"] + cols].copy()
    sub["code"] = sub["code"].astype(str).str.zfill(6)
    sub["as_of"] = dt.date.today().isoformat()
    path = static_path(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sub.to_csv(path, index=False)
    return True


def load_static(cfg) -> dict:
    """读静态库 → {code: {col: value}}。文件不存在/损坏/为空返回 {}（不报错）。"""
    path = static_path(cfg)
    try:
        df = pd.read_csv(path, dtype={"code": str})
    except Exception:
        return {}
    if df.empty or "code" not in df.columns:
        return {}
    df["code"] = df["code"].str.zfill(6)
    cols = [c for c in df.columns if c not in ("code", "as_of")]
    return {r["code"]: {c: (None if pd.isna(r[c]) else r[c]) for c in cols}
            for _, r in df.iterrows()}


def merge_static(snap: pd.DataFrame, static: dict,
                 cols: list[str] | None = None) -> pd.DataFrame:
    """把静态库慢变列回填到快照（只补 NaN/缺列，不覆盖新浪已有值）。返回新 DataFrame。

    - 已有列：仅填充 NaN（新浪可能个别有值）。
    - 缺失列：整体从静态库回填。
    代码在静态库里没有的，该列保持 NaN（下游自动归 0 / 跳过，不抛错）。
    """
    if not static:
        return snap
    cols = cols or SLOW_COLS
    out = snap.copy()
    codes = pd.Series(out["code"]).astype(str).str.zfill(6)
    static_df = pd.DataFrame.from_dict(static, orient="index")
    static_cols = set(static_df.columns)
    for c in cols:
        if c not in static_cols:
            continue
        st_ser = codes.map(static_df[c])          # 静态库该列按 code 对齐，缺 code→NaN
        if c in out.columns:
            out[c] = out[c].where(pd.notna(out[c]), st_ser)  # 只填 NaN 空位
        else:
            out[c] = st_ser                       # 缺列：整体回填
    return out


def save_aux(cfg, report_dates: dict | None, holders: dict | None) -> None:
    """落盘财报报告期与股东户数（各自 CSV，含 as_of 供缓存时效判断）。"""
    os.makedirs(cfg.static_dir, exist_ok=True)
    as_of = dt.date.today().isoformat()
    if report_dates:
        pd.DataFrame([
            {"code": c, "report_date": v.get("report_date"),
             "notice_date": v.get("notice_date")}
            for c, v in report_dates.items()]).to_csv(
            report_dates_path(cfg), index=False, encoding="utf-8-sig")
    if holders:
        pd.DataFrame([
            {"code": c, "holder_num": v.get("holder_num"),
             "holder_chg": v.get("holder_chg")}
            for c, v in holders.items()]).to_csv(
            holders_path(cfg), index=False, encoding="utf-8-sig")
    # 标记刷新时间（供 cache 判断）
    with open(os.path.join(cfg.static_dir, "aux_as_of.txt"), "w", encoding="utf-8") as f:
        f.write(as_of)


def load_aux(cfg) -> tuple[dict, dict]:
    """读回 (report_dates, holders)。文件缺失返回 ({}, {})。"""
    def _read(p, cols):
        try:
            df = pd.read_csv(p, dtype={"code": str})
        except Exception:
            return {}
        if df.empty or "code" not in df.columns:
            return {}
        df["code"] = df["code"].astype(str).str.zfill(6)
        return {r["code"]: {c: (None if pd.isna(r[c]) else r[c]) for c in cols
                            if c in df.columns} for _, r in df.iterrows()}

    return (_read(report_dates_path(cfg), ["report_date", "notice_date"]),
            _read(holders_path(cfg), ["holder_num", "holder_chg"]))


def save_margin_day(cfg, df: pd.DataFrame, keep_days: int = 40) -> bool:
    """两融余额按日追加（同日覆盖），只保留最近 keep_days 个交易日。"""
    if df is None or df.empty or not {"date", "code", "bal"}.issubset(df.columns):
        return False
    os.makedirs(cfg.static_dir, exist_ok=True)
    p = margin_hist_path(cfg)
    try:
        old = pd.read_csv(p, dtype={"code": str, "date": str})
    except Exception:
        old = pd.DataFrame(columns=["date", "code", "bal"])
    new = df[["date", "code", "bal"]].copy()
    new["code"] = new["code"].astype(str).str.zfill(6)
    new["date"] = new["date"].astype(str)
    merged = pd.concat([old, new], ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "code"], keep="last")
    dates = sorted(merged["date"].unique())[-keep_days:]
    merged = merged[merged["date"].isin(dates)]
    merged.to_csv(p, index=False, encoding="utf-8-sig")
    return True


def load_margin_hist(cfg) -> pd.DataFrame:
    """读回两融余额历史（date, code, bal）。缺失返回空表。"""
    try:
        df = pd.read_csv(margin_hist_path(cfg), dtype={"code": str, "date": str})
    except Exception:
        return pd.DataFrame()
    if df.empty or not {"date", "code", "bal"}.issubset(df.columns):
        return pd.DataFrame()
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def merge_aux(snap: pd.DataFrame, aux: dict | None) -> pd.DataFrame:
    """把报告期/股东户数/两融变化回填到快照。aux 为空 → 原样返回。"""
    if not aux or snap is None or snap.empty:
        return snap
    out = snap.copy()
    codes = pd.Series(out["code"]).astype(str).str.zfill(6)
    blocks = [(aux.get("report_dates") or {}, ["report_date", "notice_date"]),
              (aux.get("holders") or {}, ["holder_num", "holder_chg"])]
    for mapping, cols in blocks:
        if not mapping:
            continue
        dfmap = pd.DataFrame.from_dict(mapping, orient="index")
        for c in cols:
            if c not in dfmap.columns:
                continue
            ser = codes.map(dfmap[c])
            if c in out.columns:
                out[c] = out[c].where(pd.notna(out[c]), ser)
            else:
                out[c] = ser
    mchg = aux.get("margin_chg20") or {}
    if "margin_chg20" in aux:
        # 即使为空也建列：快照 schema 稳定，SNAPSHOT_COLS 白名单才留得住该字段
        out["margin_chg20"] = codes.map(pd.Series(mchg, dtype=float))
    return out
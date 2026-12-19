"""数据质量日报（P3-11，2026-12）：缺失率 / 亏损股 / 停牌 / 复权跳变 / 字段突变。

为什么必须挂在"清洗前"的原始快照上：
  clean_universe 会把 ST、亏损、低成交额、停牌、次新整行剔掉；存档的 snapshot.csv
  是清洗后的池子，PE≤0 与停牌天然恒为 0 条（2026-12-11 实测：snapshot 2537 行、
  停牌 0；同日清洗前的 panel 5567 行、无价 341 行 = 6.1%）。质量日报若读存档
  快照，就永远全绿——等于没有。

两类检查，各有用处：
  绝对阈值  → 今天这份数据本身就不可用（价格大面积为空 → 出榜要停）；
  相对基线  → 与近 N 日比，某列缺失率跃升 / 行数突变 / 中位数漂移 = 上游口径变了。

结果写两处：
  data/dailydb/<day>/quality.json   当日明细（归档、页面展示）
  data/static/quality_hist.csv      逐日一行指标（跨日基线，随仓库提交）
"""

from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd

# 关键输入列：缺失 → 因子要么失效要么按中性处理，必须盯
KEY_COLS = ("price", "prev_close", "amount", "turnover", "pe", "pb",
            "roe", "debt", "np_yoy", "mktcap", "floatcap",
            "amt20", "turnover20", "ret_120", "ret_20")

MEDIAN_COLS = ("pe", "pb", "roe", "mktcap", "floatcap", "amount", "amt20")

# 涨跌停幅度 + 容差：超过即认为是复权跳变 / 数据错 / 新股无涨跌幅限制
_PCT_OUTLIER = 21.0

HIST_COLS = ["date", "rows", "price_missing", "stopped", "pe_le0", "pct_outlier",
             "px_chk_fail", "ind_n", "med_pe", "med_pb", "med_roe", "med_mktcap",
             "med_amount", "miss_amt20", "miss_turnover20", "kline_cov", "verdict", "warns"]


def hist_path(cfg) -> str:
    return os.path.join(cfg.static_dir, "quality_hist.csv")


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def metrics(raw: pd.DataFrame) -> dict:
    """原始快照 → 质量指标字典（纯本地，零网络）。空表返回空字典。"""
    if raw is None or len(raw) == 0:
        return {}
    price = _num(raw, "price")
    prev = _num(raw, "prev_close")
    amount = _num(raw, "amount")
    pct = _num(raw, "pct")
    pe = _num(raw, "pe")
    n = int(len(raw))
    price_missing = int(price.isna().sum() + (price <= 0).sum())
    # 停牌：无价 or 成交额为 0/空（东财停牌股 f6 为空或 0）
    stopped = int((price.isna() | (amount.isna() | (amount <= 0))).sum())
    pct_outlier = int((pct.abs() > _PCT_OUTLIER).sum())
    # price/prev_close 与 pct 的一致性：不一致 = 复权口径混用或字段错位
    px_chk = ((price / prev - 1.0) * 100.0 - pct).abs()
    px_chk_fail = int((px_chk > 0.5).sum())
    miss = {c: float(_num(raw, c).isna().mean()) for c in KEY_COLS if c in raw.columns}
    out = {
        "date": "",
        "rows": n,
        "price_missing": round(price_missing / n, 4),
        "price_missing_n": price_missing,
        "stopped": round(stopped / n, 4),
        "stopped_n": stopped,
        "pe_le0": round(float((pe <= 0).sum()) / n, 4),
        "pe_le0_n": int((pe <= 0).sum()),
        "pct_outlier": pct_outlier,
        "px_chk_fail": px_chk_fail,
        "ind_n": int(raw["industry"].nunique()) if "industry" in raw.columns else 0,
        "miss": {k: round(v, 4) for k, v in miss.items()},
        "med": {c: (float(_num(raw, c).median()) if _num(raw, c).notna().any() else np.nan)
                for c in MEDIAN_COLS if c in raw.columns},
    }
    return out


def load_hist(cfg) -> pd.DataFrame:
    p = hist_path(cfg)
    if not os.path.exists(p):
        return pd.DataFrame(columns=HIST_COLS)
    try:
        d = pd.read_csv(p, dtype={"date": str})
        return d
    except Exception:
        return pd.DataFrame(columns=HIST_COLS)


def baseline(cfg, day: str, rows: int | None = None) -> dict:
    """近 N 日基线（不含当日）：返回 {rows_med, miss_med{col}, med_med{col}, n}。"""
    h = load_hist(cfg)
    if h.empty:
        return {"n": 0}
    h = h[h["date"].astype(str) < str(day)].tail(int(getattr(cfg, "quality_hist_rows", 5)))
    if h.empty:
        return {"n": 0}
    out = {"n": int(len(h))}
    if "rows" in h.columns:
        r = pd.to_numeric(h["rows"], errors="coerce").dropna()
        out["rows_med"] = float(r.median()) if len(r) else np.nan
    out["miss_med"], out["med_med"] = {}, {}
    for c in KEY_COLS:
        col = f"miss_{c}"
        if col in h.columns:
            s = pd.to_numeric(h[col], errors="coerce").dropna()
            if len(s):
                out["miss_med"][c] = float(s.median())
    for c in MEDIAN_COLS:
        col = f"med_{c}"
        if col in h.columns:
            s = pd.to_numeric(h[col], errors="coerce").dropna()
            if len(s):
                out["med_med"][c] = float(s.median())
    return out


def diagnose(cfg, raw: pd.DataFrame, day: str, extra: dict | None = None) -> dict:
    """体检 → {verdict, warns, metrics, baseline_n}。

    verdict: ok（无异常）/ warn（有偏离，出榜仍可用）/ fail（数据本身不可用）
    告警文案直接给中文，写报告红条与日志都用它，避免两套措辞。
    """
    m = metrics(raw)
    if not m:
        return {"verdict": "fail", "warns": ["快照为空：未取到任何行"],
                "metrics": {}, "baseline_n": 0}
    m["date"] = str(day)
    base = baseline(cfg, day, m["rows"])
    warns: list[str] = []
    fails: list[str] = []

    # 1) 绝对阈值：这份数据本身能不能用
    if m["price_missing"] > float(getattr(cfg, "quality_price_missing_max", 0.005)):
        msg = (f"无价/零价 {m['price_missing_n']} 只（{m['price_missing']:.1%}）"
               f"> {float(cfg.quality_price_missing_max):.1%} 上限")
        fails.append(msg)
    if m["pe_le0"] > float(getattr(cfg, "quality_pe_le0_max", 0.30)):
        warns.append(f"亏损股(PE≤0) {m['pe_le0_n']} 只占 {m['pe_le0']:.1%}，"
                     f"超过 {float(cfg.quality_pe_le0_max):.0%}：价值因子横截面可能变形")
    if m["pct_outlier"] > max(5, int(0.005 * m["rows"])):
        warns.append(f"{m['pct_outlier']} 只涨跌幅 >{_PCT_OUTLIER:.0f}%"
                     f"（复权跳变/新股/数据错），需人工抽查")
    if m["px_chk_fail"] > max(3, int(0.002 * m["rows"])):
        warns.append(f"{m['px_chk_fail']} 只 price/prev_close 与 pct 不一致 >0.5pp"
                     f"（字段错位或复权口径混用）")

    # 2) 相对基线：上游口径有没有变
    if base.get("n"):
        bm = base.get("rows_med")
        if bm and bm > 0:
            dev = m["rows"] / bm - 1.0
            if abs(dev) > float(getattr(cfg, "quality_row_tol", 0.15)):
                warns.append(f"行数 {m['rows']}，较近 {base['n']} 日中位 {bm:.0f} "
                             f"变化 {dev:+.0%}（>±{float(cfg.quality_row_tol):.0%}）："
                             f"股票池范围可能变了")
        jump = float(getattr(cfg, "quality_miss_jump_pp", 5.0)) / 100.0
        for c, v in m["miss"].items():
            b = (base.get("miss_med") or {}).get(c)
            if b is None:
                continue
            if v - b > jump and v > 0.02:
                warns.append(f"{c} 缺失率 {v:.1%}（近 {base['n']} 日中位 {b:.1%}，"
                             f"+{(v - b) * 100:.0f}pp）")
        mtol = float(getattr(cfg, "quality_median_jump", 0.30))
        for c, v in m["med"].items():
            b = (base.get("med_med") or {}).get(c)
            if not b or b != b or v != v or b == 0:
                continue
            if abs(v / b - 1.0) > mtol:
                warns.append(f"{c} 中位数 {v:,.3f} vs 基线 {b:,.3f}"
                             f"（{v / b - 1:+.0%}）：疑似单位/口径突变")
    if extra:
        for k, msg in extra.items():
            if msg:
                warns.append(str(msg))

    verdict = "fail" if fails else ("warn" if warns else "ok")
    return {"verdict": verdict, "warns": fails + warns, "fails": fails,
            "metrics": m, "baseline_n": int(base.get("n") or 0)}


def record(cfg, day: str, diag: dict) -> str:
    """把当日指标追加到 data/static/quality_hist.csv（同日重复运行覆盖该日行）。"""
    m = (diag or {}).get("metrics") or {}
    if not m:
        return ""
    p = hist_path(cfg)
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    row = {
        "date": str(day),
        "rows": m.get("rows"),
        "price_missing": m.get("price_missing"),
        "stopped": m.get("stopped"),
        "pe_le0": m.get("pe_le0"),
        "pct_outlier": m.get("pct_outlier"),
        "px_chk_fail": m.get("px_chk_fail"),
        "ind_n": m.get("ind_n"),
        "verdict": diag.get("verdict", ""),
        "warns": " | ".join(diag.get("warns") or []),
    }
    for c in KEY_COLS:
        row[f"miss_{c}"] = (m.get("miss") or {}).get(c)
    for c in MEDIAN_COLS:
        row[f"med_{c}"] = (m.get("med") or {}).get(c)
    df = load_hist(cfg)
    new = pd.DataFrame([row])
    if not df.empty:
        df = df[df["date"].astype(str) != str(day)]
        new = pd.concat([df, new], ignore_index=True)
    cols = [c for c in HIST_COLS if c in new.columns] + \
           [c for c in new.columns if c not in HIST_COLS]
    new.sort_values("date").to_csv(p, index=False, columns=cols, encoding="utf-8-sig")
    return p


def record_kline(cfg, day: str, cov: float) -> str:
    """把当日 K 线覆盖率并入 quality_hist.csv 当天那一行（跨日追踪覆盖趋势）。

    K 线抓取发生在质量日报之后，所以是"补写同一行"而不是 record() 时一起写。
    12-15/17/18 覆盖 20%/65%/65% 掉下来时，因为没有跨日记录，没人发现——补上这列。
    """
    try:
        p = hist_path(cfg)
        if not os.path.exists(p):
            return ""
        df = load_hist(cfg)
        if df.empty or str(day) not in set(df["date"].astype(str)):
            return ""
        if "kline_cov" not in df.columns:
            df["kline_cov"] = np.nan
        idx = df.index[df["date"].astype(str) == str(day)]
        df.loc[idx, "kline_cov"] = round(float(cov), 3)
        df["kline_cov"] = pd.to_numeric(df["kline_cov"], errors="coerce")
        cols = [c for c in HIST_COLS if c in df.columns] + \
               [c for c in df.columns if c not in HIST_COLS]
        df.sort_values("date").to_csv(p, index=False, columns=cols, encoding="utf-8-sig")
        return p
    except Exception:
        return ""


def save_day(cfg, day: str, diag: dict) -> str:
    """当日明细落 dailydb/<day>/quality.json（与 meta/backtest 同级）。"""
    p = os.path.join(cfg.dailydb_dir, str(day), "quality.json")
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"day": str(day), "generated": dt.datetime.now().isoformat(timespec="seconds"),
                       "verdict": diag.get("verdict"), "warns": diag.get("warns") or [],
                       "metrics": diag.get("metrics") or {}}, f,
                      ensure_ascii=False, indent=2, default=str)
    except Exception:
        return ""
    return p


def summary_line(diag: dict) -> str:
    """日志一行汇总（stdout 给人看）。"""
    m = (diag or {}).get("metrics") or {}
    if not m:
        return "数据质量：空快照"
    return (f"数据质量[{diag.get('verdict')}] 行数 {m.get('rows')} · "
            f"无价 {m.get('price_missing_n')} · 停牌 {m.get('stopped_n')} · "
            f"亏损 {m.get('pe_le0_n')} · 跳变 {m.get('pct_outlier')} · "
            f"价格不符 {m.get('px_chk_fail')} · 告警 {len(diag.get('warns') or [])} 条")

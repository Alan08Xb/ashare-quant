"""Point-in-time（as-of）财务面板：让回测只用「当时已披露」的财报。

问题：快照里的 roe/np_yoy/debt/毛利率/net_profit 是东财 clist 的**当前值**，而
history 存档把这些值原样保留。回测在 11 月某天用 11 月才披露的三季报打分，等于
偷看未来。原实现只用 backtest._lookahead 统计「notice_date > 快照日」的占比，
只告警不纠正。

本模块的做法：
  1. 按报告期批量拉东财业绩报表（RPT_LICO_FN_CPD，全市场一次一期）拿
     roe/净利同比/营收同比/毛利率/BPS/净利/营收 + NOTICE_DATE；
  2. 资产负债表（RPT_DMSK_FN_BALANCE，全市场一次一期）拿债务资产比 DEBT_ASSET_RATIO；
  3. 落盘 data/static/fin_hist.csv（code, report_date, notice_date, 指标…）；
  4. apply_asof：历史每行按「披露日 ≤ 快照日」backward 匹配最近一期，晚于快照日
     的自动回溯上一期；匹配不到 → NaN（宁缺勿错，不用未来值兜底）；
  5. 用 as-of 的 pb=price/BPS、net_profit、roe/np_yoy/debt/毛利率 重算 f_value /
     f_quality，再按当前权重合成 score_pit。

口径说明：
  - NOTICE_DATE 缺失时用法定披露截止日（Q1 4/30、中报 8/31、三季报 10/31、
    年报次年 4/30）兜底——宁可晚用，不可早用。
  - 市值仍用快照当日总市值（缺少历史股本数据），这是剩余的一处轻微近似。
  - 仅覆盖财务类因子；动量/低波/两融/户数是价格与资金数据，不受财报披露时点影响。
"""

from __future__ import annotations

import datetime as dt
import os
import sys
import time

import numpy as np
import pandas as pd

from .config import Config
from .flows import EM_DC, _d2s, _dc_pages

FIN_FILE = "fin_hist.csv"

CPD_COLS = ("SECURITY_CODE,REPORTDATE,NOTICE_DATE,WEIGHTAVG_ROE,YSTZ,SJLTZ,"
            "XSMLL,BPS,BASIC_EPS,PARENT_NETPROFIT,TOTAL_OPERATE_INCOME")
BAL_COLS = "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,DEBT_ASSET_RATIO,TOTAL_ASSETS"

FIN_COLS = ["roe", "np_yoy", "revenue_yoy", "debt", "gross_margin",
            "net_profit", "revenue", "bps", "eps", "total_assets"]


def fin_path(cfg) -> str:
    return os.path.join(cfg.static_dir, FIN_FILE)


def quarter_ends(n: int, today: dt.date | None = None) -> list[str]:
    """最近 n 个已结束的报告期（YYYY-MM-DD，最新在前）。"""
    d = today or dt.date.today()
    q = (d.month - 1) // 3 + 1
    y = d.year
    ends: list[str] = []
    for _ in range(max(1, n)):
        if q == 1:
            y, q = y - 1, 4
        else:
            q -= 1
        ends.append({1: f"{y}-03-31", 2: f"{y}-06-30",
                     3: f"{y}-09-30", 4: f"{y}-12-31"}[q])
    return ends


def legal_deadline(report_date) -> pd.Timestamp:
    """年报/季报法定披露截止日（NOTICE_DATE 缺失时的保守兜底）。"""
    rd = pd.Timestamp(report_date)
    q = (rd.month - 1) // 3 + 1
    if q == 1:
        return pd.Timestamp(rd.year, 4, 30)
    if q == 2:
        return pd.Timestamp(rd.year, 8, 31)
    if q == 3:
        return pd.Timestamp(rd.year, 10, 31)
    return pd.Timestamp(rd.year + 1, 4, 30)


def _num(v) -> float:
    x = pd.to_numeric(v, errors="coerce")
    return float(x) if pd.notna(x) else float("nan")


def _period_frame(period: str, deadline: float) -> pd.DataFrame:
    """拉一个报告期的全市场财务指标（业绩报表 + 资产负债表债务比合并）。"""
    t0 = time.time()
    rows = _dc_pages("RPT_LICO_FN_CPD", CPD_COLS,
                     f"(REPORTDATE='{period}')",
                     deadline=max(20.0, min(90.0, deadline)))
    if not rows:
        return pd.DataFrame()
    recs: dict[str, dict] = {}
    for r in rows:
        code = str(r.get("SECURITY_CODE") or "").strip()
        # 只留沪深 A 股（0/3/6）。东财业绩报表也含 B 股(2/9)与新三板(4/8)，
        # 它们不在默认股票池里，全收进来会把面板撑大 3 倍、拖慢 merge_asof。
        # 开 INCL_BJ 时北交所股票的 PIT 覆盖会偏低（回测里会显示 coverage 告警）。
        if not (code.isdigit() and len(code) == 6 and code[0] in "036"):
            continue
        rd = _d2s(r.get("REPORTDATE")) or period
        recs[code] = {
            "code": code, "report_date": rd,
            "notice_date": _d2s(r.get("NOTICE_DATE")),
            "roe": _num(r.get("WEIGHTAVG_ROE")),
            "np_yoy": _num(r.get("SJLTZ")),
            "revenue_yoy": _num(r.get("YSTZ")),
            "gross_margin": _num(r.get("XSMLL")),
            "net_profit": _num(r.get("PARENT_NETPROFIT")),
            "revenue": _num(r.get("TOTAL_OPERATE_INCOME")),
            "bps": _num(r.get("BPS")),
            "eps": _num(r.get("BASIC_EPS")),
        }
    if not recs:
        return pd.DataFrame()

    # 债务资产比单独一张报表（业绩报表里没有 ZCFZL 字段）
    remain = deadline - (time.time() - t0)
    if remain > 10:
        bal = _dc_pages("RPT_DMSK_FN_BALANCE", BAL_COLS,
                        f"(REPORT_DATE='{period}')",
                        deadline=max(15.0, min(90.0, remain)))
        for r in bal:
            code = str(r.get("SECURITY_CODE") or "").strip()
            if code not in recs:
                continue
            debt = _num(r.get("DEBT_ASSET_RATIO"))
            if pd.notna(debt):
                recs[code]["debt"] = debt
            ta = _num(r.get("TOTAL_ASSETS"))
            if pd.notna(ta):
                recs[code]["total_assets"] = ta
            if not recs[code].get("notice_date"):
                recs[code]["notice_date"] = _d2s(r.get("NOTICE_DATE"))
    for v in recs.values():
        v.setdefault("debt", float("nan"))
        v.setdefault("total_assets", float("nan"))
    return pd.DataFrame(list(recs.values()))


def merge_and_save(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """把新拉的财务面板并入静态库（同日历报告期覆盖旧值），返回合并后全量。"""
    if df is None or df.empty:
        return load_fin_hist(cfg)
    new = df.copy()
    new["code"] = new["code"].astype(str).str.zfill(6)
    # 同一 code 同一报告期可能有多次更正公告：保留最新披露的一次
    order = ["code", "report_date", "notice_date"]
    new = new.sort_values([c for c in order if c in new.columns]).drop_duplicates(
        subset=["code", "report_date"], keep="last")
    old = load_fin_hist(cfg)
    if old is not None and not old.empty:
        old = old.copy()
        old["code"] = old["code"].astype(str).str.zfill(6)
        new = pd.concat([old, new], ignore_index=True)
        new = new.sort_values(["code", "report_date", "notice_date"]).drop_duplicates(
            subset=["code", "report_date"], keep="last")
    new["as_of"] = dt.date.today().isoformat()
    os.makedirs(cfg.static_dir, exist_ok=True)
    new[[c for c in ["code", "report_date", "notice_date", *FIN_COLS, "as_of"]
         if c in new.columns]].to_csv(fin_path(cfg), index=False,
                                      encoding="utf-8-sig", float_format="%.6g")
    return new


def load_fin_hist(cfg) -> pd.DataFrame:
    """读回 PIT 财务面板；不存在/损坏返回空表（回测自动退回旧口径并告警）。"""
    try:
        df = pd.read_csv(fin_path(cfg), dtype={"code": str})
    except Exception:
        return pd.DataFrame()
    if df.empty or "code" not in df.columns:
        return pd.DataFrame()
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def refresh(cfg: Config, periods: int | None = None,
            deadline: float = 420.0, force: bool = False) -> pd.DataFrame:
    """NAS 拉取任务用：刷新 PIT 财务面板（带缓存，失败静默保留旧库）。

    缓存口径：fin_hist.csv 修改时间 < pit_cache_hours（默认 20h）→ 跳过。
    单期拉不全（<500 只）视为失败，不写盘，避免半期数据污染 as-of 回溯。
    """
    p = fin_path(cfg)
    try:
        if (not force and os.path.exists(p)
                and (time.time() - os.path.getmtime(p)) < cfg.pit_cache_hours * 3600):
            df = load_fin_hist(cfg)
            print(f"      PIT 财务面板缓存有效（{len(df)} 行，"
                  f"{df['report_date'].nunique() if not df.empty else 0} 期），跳过刷新",
                  file=sys.stderr)
            return df
    except Exception:
        pass
    n = int(periods or cfg.pit_periods)
    t0 = time.time()
    frames: list[pd.DataFrame] = []
    for period in quarter_ends(n):
        remain = deadline - (time.time() - t0)
        if remain < 20:
            print(f"      !! PIT 面板刷新达 {deadline:.0f}s 预算，已拿 {len(frames)} 期",
                  file=sys.stderr)
            break
        try:
            df = _period_frame(period, min(120.0, remain))
        except Exception as e:
            print(f"      !! PIT {period} 失败（{type(e).__name__}: {e}）", file=sys.stderr)
            continue
        if len(df) >= 500:
            frames.append(df)
        else:
            print(f"      !! PIT {period} 仅 {len(df)} 只（疑似未披露/接口残缺），跳过",
                  file=sys.stderr)
    if not frames:
        print("      !! PIT 面板刷新失败，沿用旧库（回测将退回旧口径）", file=sys.stderr)
        return load_fin_hist(cfg)
    out = merge_and_save(cfg, pd.concat(frames, ignore_index=True))
    print(f"      PIT 财务面板：{len(out)} 行 / {out['report_date'].nunique()} 期 / "
          f"{out['code'].nunique()} 只（{time.time()-t0:.0f}s）")
    return out


def _score_day(d: pd.DataFrame, cfg: Config) -> tuple[pd.Series, pd.Series, pd.Series]:
    """单日横截面：用 as-of 的原始字段重算价值/质量因子并合成 score。"""
    from .factors import (_raw_quality, _raw_value, score_exposure, standardize,
                          zscore)
    fv = standardize(d, _raw_value(d), cfg)
    fq = standardize(d, _raw_quality(d, cfg), cfg)
    raw = pd.Series(0.0, index=d.index, dtype=float)
    for c, w in score_exposure(cfg).items():
        if w <= 0:
            continue
        if c == "f_value":
            s = fv
        elif c == "f_quality":
            s = fq
        elif c in d.columns:
            s = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        else:
            s = pd.Series(0.0, index=d.index, dtype=float)
        raw = raw + w * s.astype(float)
    return fv, fq, zscore(raw)


def apply_asof(h: pd.DataFrame, cfg: Config | None = None,
               fin: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """把历史快照的财务字段改成 point-in-time 值，并重算 f_value/f_quality/score_pit。

    返回 (新表, 统计)。统计字段：
      coverage   有 as-of 财报的行占比（其余行财务字段置 NaN = 质量中性）
      backfilled 用的是「后来被更新一期取代」的旧报告的行占比（正常回溯，不是前视）
      changed    roe 与存档原值差 >0.01pp 的行占比（口径修正的实际影响面）
      lag_days   披露日 → 快照日 的中位天数
      lookahead  as-of 后仍 notice_date > 快照日 的行占比（应 ≈0）
    """
    cfg = cfg or Config()
    stats: dict = {"enabled": False}
    if h is None or h.empty:
        return h, stats
    if not getattr(cfg, "pit_enabled", True):
        stats["reason"] = "PIT_ENABLED=0"
        return h, stats
    fin = load_fin_hist(cfg) if fin is None else fin
    if fin is None or fin.empty:
        stats["reason"] = "无 fin_hist.csv（NAS 未刷新财报历史）"
        return h, stats

    out = h.copy()
    attrs = dict(getattr(h, "attrs", {}) or {})
    from .history import _parse_date_col
    # 8 位日期串（'20261210'）必须显式 %Y%m%d：plain to_datetime 会当纳秒纪元 → 1970 年
    out["date"] = _parse_date_col(out["date"]).astype("datetime64[ns]")
    out["code"] = out["code"].astype(str).str.zfill(6)
    out = out[out["date"].notna()].sort_values(["date", "code"]).reset_index(drop=True)
    if out.empty:
        return h, stats

    f = fin.copy()
    f["code"] = f["code"].astype(str).str.zfill(6)
    f["report_date"] = pd.to_datetime(f["report_date"], errors="coerce").astype("datetime64[ns]")
    f["notice_date"] = pd.to_datetime(f["notice_date"], errors="coerce").astype("datetime64[ns]")
    f["pub"] = f["notice_date"].where(
        f["notice_date"].notna(),
        f["report_date"].map(lambda x: legal_deadline(x) if pd.notna(x) else pd.NaT))
    f["pub"] = pd.to_datetime(f["pub"], errors="coerce").astype("datetime64[ns]")
    f = f.dropna(subset=["pub", "report_date"])
    if f.empty:
        stats["reason"] = "fin_hist 无可用披露日"
        return h, stats
    f = f.sort_values(["pub", "report_date"]).drop_duplicates(
        subset=["code", "pub"], keep="last")

    keep = ["code", "pub", "report_date", "notice_date"] + [c for c in FIN_COLS
                                                            if c in f.columns]
    right = f[keep].rename(columns={c: f"_pit_{c}" for c in FIN_COLS if c in f.columns})
    m = pd.merge_asof(out[["date", "code"]], right,
                      left_on="date", right_on="pub", by="code",
                      direction="backward", allow_exact_matches=True)

    ok = m["report_date"].notna()
    stats.update({"enabled": True, "rows": int(len(out)),
                  "coverage": round(float(ok.mean()), 4)})

    # 存档原值（用于量化影响面）；之后一律以 as-of 值覆盖，缺失置 NaN。
    roe_old = pd.to_numeric(out.get("roe"), errors="coerce")
    npy_old = pd.to_numeric(out.get("np_yoy"), errors="coerce")
    for c in FIN_COLS:
        col = f"_pit_{c}"
        if col in m.columns:
            v = pd.to_numeric(m[col], errors="coerce")
        else:
            v = pd.Series(np.nan, index=out.index, dtype=float)
        out[c] = v

    # 价值因子：PB 用当日价 / 当时已披露的 BPS；缺失宁缺勿错。
    price = pd.to_numeric(out.get("price"), errors="coerce")
    bps = pd.to_numeric(out.get("bps"), errors="coerce")
    out["pb"] = np.where((bps > 0).to_numpy() & (price > 0).to_numpy(),
                         (price / bps).to_numpy(), np.nan)

    # 一次性损益：用 as-of 的净利/营收重新判，命中则 roe/净利同比中性。
    from .factors import flag_oneoff_profit
    oneoff = flag_oneoff_profit(out)
    out.loc[oneoff, ["roe", "np_yoy"]] = np.nan

    changed = ((pd.to_numeric(out["roe"], errors="coerce") - roe_old).abs() > 0.01)
    changed_npy = ((pd.to_numeric(out["np_yoy"], errors="coerce") - npy_old).abs() > 1.0)
    stats["changed"] = round(float((changed | changed_npy)[ok].mean()) if ok.any() else 0.0, 4)

    lag = (out["date"] - m["pub"]).dt.days
    stats["lag_days"] = (float(lag[ok].median()) if ok.any() and pd.notna(lag[ok].median())
                         else None)

    latest = f.groupby("code")["report_date"].max()
    latest_map = m["code"].map(latest)
    backfilled = (m["report_date"] < latest_map).fillna(False)
    stats["backfilled"] = round(float(backfilled[ok].mean()) if ok.any() else 0.0, 4)
    stats["lookahead"] = round(float(
        (pd.to_datetime(m["notice_date"], errors="coerce") > out["date"]).fillna(False)[ok].mean())
        if ok.any() else 0.0, 4)

    fv = pd.Series(0.0, index=out.index, dtype=float)
    fq = pd.Series(0.0, index=out.index, dtype=float)
    sc = pd.Series(0.0, index=out.index, dtype=float)
    for _, idx in out.groupby("date").groups.items():
        a, b, c = _score_day(out.loc[idx], cfg)
        fv.loc[idx], fq.loc[idx], sc.loc[idx] = a, b, c
    out["f_value"] = fv
    out["f_quality"] = fq
    out["score_pit"] = sc
    out["_pit_ok"] = ok.to_numpy()
    out.attrs.update(attrs)
    stats["periods"] = int(f["report_date"].nunique())
    return out, stats

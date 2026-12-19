"""paper 台账（P3-13，2026-12）：每日榜单入账 → N 个交易日后结算 → 长期胜率/超额。

为什么这是唯一的硬证据：
  回测（backtest.py）是样本内的、且历史只有十几个快照日；自检 IC 只能说明"排序有点用"。
  只有"当天推出的榜 → 20 天后按真实价格结算"的记录，才不含任何事后选择。

两份文件，职责分离（"不可变"与"可结算"不冲突）：
  data/paper/ledger.csv   榜单入账，**写一次永不再改**（同日重跑按 date 跳过）
  data/paper/settle.csv   到期结算结果，按 (date, code) 追加一次

两个口径都记，不粉饰：
  ret      当日快照价（10:00 左右）→ 结算日快照价：与"看到榜单就买"最接近
  ret_cc   收盘对收盘：建仓日收盘 = 次日快照的 prev_close，结算日同理
           → 与回测的收盘价口径对齐，不会被盘中时点偏差污染
  退市/无价 → status=missing，不计入胜率但单独披露（避免"消失的票"美化成绩）
"""

from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd

from .config import Config

LEDGER_COLS = ["date", "code", "name", "rank", "score", "score_adj", "weight",
               "entry_px", "amt20", "kline_cov", "bench_code", "bench_close",
               "wfp", "code_sha", "input_hash", "output_hash", "recorded_at"]

SETTLE_COLS = ["date", "code", "exit_date", "hold_days", "entry_px", "exit_px",
               "ret", "ret_cc", "bench_ret", "excess", "status", "horizon", "settled_at"]


def ledger_path(cfg: Config) -> str:
    return os.path.join(cfg.paper_dir, "ledger.csv")


def settle_path(cfg: Config) -> str:
    return os.path.join(cfg.paper_dir, "settle.csv")


def stats_path(cfg: Config) -> str:
    return os.path.join(cfg.paper_dir, "stats.json")


def _read(path: str, cols: list[str], dtype: dict | None = None) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    try:
        d = pd.read_csv(path, dtype=dtype or {"code": str, "date": str})
    except Exception:
        return pd.DataFrame(columns=cols)
    if "code" in d.columns:
        d["code"] = d["code"].astype(str).str.zfill(6)
    if "date" in d.columns:
        d["date"] = d["date"].astype(str).str.replace("-", "", regex=False).str[:8]
    return d


def load_ledger(cfg: Config) -> pd.DataFrame:
    return _read(ledger_path(cfg), LEDGER_COLS)


def load_settle(cfg: Config) -> pd.DataFrame:
    return _read(settle_path(cfg), SETTLE_COLS)


def bench_level(cfg: Config, day: str) -> float:
    """基准（可复合）在某一日的点位（成分各自 ffill 后按权重合成，起点归一为 1000）。"""
    from . import benchmark
    closes = benchmark.load_closes(cfg)
    if closes.empty:
        return float("nan")
    key = (getattr(cfg, "benchmark", "") or "").lower()
    comps = benchmark.BENCHMARKS.get(key, benchmark.BENCHMARKS[benchmark.DEFAULT_BENCHMARK])[1]
    t = pd.to_datetime(str(day), format="%Y%m%d", errors="coerce")
    if pd.isna(t):
        return float("nan")
    acc = wsum = 0.0
    for code, w in comps:
        if code not in closes.columns:
            continue
        base = pd.to_numeric(closes[code], errors="coerce").dropna()
        if base.empty:
            continue
        s = base.reindex(base.index.union([t])).ffill()
        v = s.get(t)
        if v is None or pd.isna(v) or base.iloc[0] <= 0:
            continue
        acc += w * float(v) / float(base.iloc[0]) * 1000.0
        wsum += w
    return float(acc / wsum) if wsum > 0 else float("nan")


def record_day(cfg: Config, day: str, top: pd.DataFrame, *,
               bench_code: str = "", bench_close: float = float("nan"),
               wfp: str = "", code_sha: str = "",
               input_hash: str = "", output_hash: str = "",
               kline_cov: float = float("nan")) -> int:
    """把当日榜单写入台账。同日已入账 → 直接返回 0（不可变：绝不改写历史）。

    kline_cov：入账当日的 K 线覆盖率（缺 K 线的票低波记中性、硬约束豁免，样本质量
    随覆盖下降——2026-12-15 只有 20%、12-17/18 65%，结算统计时可据此剔除/加权）。
    返回新增行数。
    """
    if not getattr(cfg, "paper_enabled", True):
        return 0
    if top is None or top.empty:
        return 0
    if bench_close != bench_close:
        try:
            bench_close = bench_level(cfg, day)
        except Exception:
            bench_close = float("nan")
    if not bench_code:
        bench_code = str(getattr(cfg, "benchmark", ""))
    old = load_ledger(cfg)
    if not old.empty and str(day) in set(old["date"].astype(str)):
        return 0
    now = dt.datetime.now().isoformat(timespec="seconds")
    rows = []
    for _, r in top.iterrows():
        rows.append({
            "date": str(day),
            "code": str(r.get("code", "")).zfill(6),
            "name": r.get("name", ""),
            "rank": r.get("rank", np.nan),
            "score": r.get("score", np.nan),
            "score_adj": r.get("score_adj", np.nan),
            "weight": r.get("weight", np.nan),
            "entry_px": r.get("price", np.nan),
            "amt20": r.get("amt20", np.nan),
            "kline_cov": kline_cov,
            "bench_code": bench_code,
            "bench_close": bench_close,
            "wfp": wfp,
            "code_sha": code_sha,
            "input_hash": input_hash,
            "output_hash": output_hash,
            "recorded_at": now,
        })
    new = pd.DataFrame(rows)
    out = pd.concat([old, new], ignore_index=True) if not old.empty else new
    cols = [c for c in LEDGER_COLS if c in out.columns] + \
           [c for c in out.columns if c not in LEDGER_COLS]
    os.makedirs(cfg.paper_dir, exist_ok=True)
    out.to_csv(ledger_path(cfg), index=False, columns=cols, encoding="utf-8-sig")
    return int(len(new))


def calendar(cfg: Config, extra_days: list[str] | None = None) -> list[str]:
    """交易日历：基准指数收盘日 ∪ 历史面板日（∪ 显式传入），升序 YYYYMMDD。

    不依赖外部交易日历文件：有指数的日子就是交易日，跨年/长假自动正确。
    """
    from . import benchmark, history
    days: set[str] = set()
    try:
        closes = benchmark.load_closes(cfg)
        if not closes.empty:
            days |= {d.strftime("%Y%m%d") for d in closes.index}
    except Exception:
        pass
    try:
        panel = history.load_panel(cfg)
        if not panel.empty:
            days |= {str(d)[:8] for d in panel.index}
    except Exception:
        pass
    for d in extra_days or []:
        if d:
            days.add(str(d).replace("-", "")[:8])
    return sorted(days)


def _price_matrices(cfg: Config, extra_px: dict | None = None,
                    today: str | None = None):
    """返回 (price 快照价宽表, close 前收宽表)。

    price: history 面板的快照价 + 当日 dailydb 快照价（Actions 侧只有当日库）
    close: 面板的 prev_close（= 上一个交易日的收盘），用于收盘对收盘口径
    """
    from . import dailydb, history
    px = history.load_panel(cfg)
    close = pd.DataFrame()
    try:
        ex = history.load_panel_extra(cfg)
        if not ex.empty and "prev_close" in ex.columns:
            ex["prev_close"] = pd.to_numeric(ex["prev_close"], errors="coerce")
            close = ex.pivot_table(index="date", columns="code",
                                   values="prev_close", aggfunc="last")
    except Exception:
        pass
    # 当日库快照（云端只有当日 dailydb，没有 history 面板）
    if today:
        snap = dailydb.load_snapshot(cfg, str(today))
        if snap is not None and not snap.empty and "price" in snap.columns:
            s = pd.to_numeric(snap["price"], errors="coerce")
            row = pd.Series(s.to_numpy(),
                            index=snap["code"].astype(str).str.zfill(6).to_numpy())
            row = row[~row.index.duplicated()]
            if px.empty:
                px = pd.DataFrame([row], index=pd.Index([str(today)], dtype=object))
            else:
                px = px.copy()
                px.loc[str(today)] = row.reindex(px.columns)
    if extra_px and today:
        if px.empty:
            px = pd.DataFrame([pd.Series(extra_px)],
                              index=pd.Index([str(today)], dtype=object))
        else:
            px = px.copy()
            px.loc[str(today)] = pd.Series(extra_px).reindex(px.columns)
    for m in (px, close):
        if not m.empty:
            m.index = m.index.astype(str).str.replace("-", "", regex=False).str[:8]
    return px, close


def _bench_ret(cfg: Config, start: str, end: str, key: str | None = None) -> float:
    """基准（可复合）区间收益：成分指数各自 ffill 后按权重加权。缺成分自动剔除。"""
    from . import benchmark
    closes = benchmark.load_closes(cfg)
    if closes.empty:
        return float("nan")
    key = (key or getattr(cfg, "benchmark", "") or "").lower()
    comps = benchmark.BENCHMARKS.get(key, benchmark.BENCHMARKS[benchmark.DEFAULT_BENCHMARK])[1]
    idx = pd.DatetimeIndex([pd.to_datetime(start, format="%Y%m%d", errors="coerce"),
                            pd.to_datetime(end, format="%Y%m%d", errors="coerce")])
    if idx.isna().any():
        return float("nan")
    acc = wsum = 0.0
    for code, w in comps:
        if code not in closes.columns:
            continue
        s = closes[code].reindex(idx, method="ffill")
        if s.isna().any() or s.iloc[0] <= 0:
            continue
        acc += w * (float(s.iloc[-1]) / float(s.iloc[0]) - 1.0)
        wsum += w
    return float(acc / wsum) if wsum > 0 else float("nan")


def settle(cfg: Config, today: str | None = None,
           extra_px: dict | None = None) -> int:
    """把到期的入账批次结算（每条 (date, code) 只写一次）。返回新增行数。"""
    if not getattr(cfg, "paper_enabled", True):
        return 0
    led = load_ledger(cfg)
    if led.empty:
        return 0
    today = (today or dt.date.today().strftime("%Y%m%d")).replace("-", "")[:8]
    days = calendar(cfg, extra_days=[today] + list(led["date"].astype(str).unique()))
    pos = {d: i for i, d in enumerate(days)}
    done = load_settle(cfg)
    done_keys = set(zip(done["date"].astype(str), done["code"].astype(str))) if not done.empty else set()
    px, close = _price_matrices(cfg, extra_px=extra_px, today=today)
    horizon = int(getattr(cfg, "paper_horizon", 20))
    now = dt.datetime.now().isoformat(timespec="seconds")
    rows: list[dict] = []
    for day, grp in led.groupby("date", sort=True):
        day = str(day)
        if day not in pos:
            continue
        j = pos[day] + horizon
        if j >= len(days):
            continue
        exit_date = days[j]
        if exit_date > today:
            continue
        bret = _bench_ret(cfg, day, exit_date)
        for _, r in grp.iterrows():
            code = str(r["code"]).zfill(6)
            if (day, code) in done_keys:
                continue
            entry = float(r.get("entry_px") or np.nan)
            ex_px = _lookup(px, exit_date, code)
            status = "ok" if (entry == entry and entry > 0 and ex_px == ex_px and ex_px > 0) \
                else "missing"
            ret = ex_px / entry - 1.0 if status == "ok" else np.nan
            # 收盘对收盘：建仓日收盘 = 次日 prev_close；结算日收盘 = 次日 prev_close
            entry_cc = _next_close(close, days, pos.get(day), code)
            exit_cc = _next_close(close, days, j, code)
            ret_cc = (exit_cc / entry_cc - 1.0
                      if entry_cc == entry_cc and exit_cc == exit_cc
                      and entry_cc > 0 and exit_cc > 0 else np.nan)
            rows.append({
                "date": day, "code": code, "exit_date": exit_date,
                "hold_days": horizon, "entry_px": entry,
                "exit_px": ex_px if ex_px == ex_px else np.nan,
                "ret": ret, "ret_cc": ret_cc, "bench_ret": bret,
                "excess": (ret - bret) if ret == ret and bret == bret else np.nan,
                "status": status, "horizon": horizon, "settled_at": now,
            })
    if not rows:
        return 0
    new = pd.DataFrame(rows)
    out = pd.concat([done, new], ignore_index=True) if not done.empty else new
    cols = [c for c in SETTLE_COLS if c in out.columns] + \
           [c for c in out.columns if c not in SETTLE_COLS]
    os.makedirs(cfg.paper_dir, exist_ok=True)
    out.to_csv(settle_path(cfg), index=False, columns=cols, encoding="utf-8-sig")
    return int(len(new))


def _lookup(mat: pd.DataFrame, date: str, code: str) -> float:
    if mat is None or mat.empty or date not in mat.index or code not in mat.columns:
        return float("nan")
    try:
        v = mat.loc[date, code]
        return float(v) if pd.notna(v) else float("nan")
    except Exception:
        return float("nan")


def _next_close(close: pd.DataFrame, days: list[str], i: int | None, code: str) -> float:
    """第 i 个交易日的收盘价 = 第 i+1 个交易日面板里的 prev_close。"""
    if i is None or close.empty or i + 1 >= len(days):
        return float("nan")
    return _lookup(close, days[i + 1], code.strip().zfill(6))


def _tstat(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) < 2 or s.std(ddof=1) == 0:
        return float("nan")
    return float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))


def batch_frame(cfg: Config) -> pd.DataFrame:
    """按批次聚合：每批的组合收益 = Σ w·ret / Σ w（只算 ok 记录），超额 = 组合 − 基准。"""
    led = load_ledger(cfg)
    st = load_settle(cfg)
    if led.empty or st.empty:
        return pd.DataFrame(columns=["date", "exit_date", "n", "n_missing", "port_ret",
                                     "port_ret_cc", "bench_ret", "excess", "excess_cc", "wfp"])
    m = st.merge(led[["date", "code", "weight", "wfp"]], on=["date", "code"], how="left")
    w = pd.to_numeric(m["weight"], errors="coerce").fillna(1.0 / 50)
    m["ret_w"] = pd.to_numeric(m["ret"], errors="coerce") * w
    m["ret_cc_w"] = pd.to_numeric(m["ret_cc"], errors="coerce") * w
    ok = m["status"].astype(str) == "ok"
    out = []
    for day, g in m.groupby("date", sort=True):
        g_ok = g[ok.loc[g.index]]
        w_ok = w.loc[g_ok.index]
        wsum = float(w_ok.sum())
        port = float((pd.to_numeric(g_ok["ret"], errors="coerce") * w_ok).sum() / wsum) \
            if wsum > 0 else float("nan")
        cc = pd.to_numeric(g_ok["ret_cc"], errors="coerce")
        ccm = cc.notna()
        w_cc = float(w_ok[ccm].sum())
        port_cc = float((cc[ccm] * w_ok[ccm]).sum() / w_cc) if w_cc > 0 else float("nan")
        bench = float(pd.to_numeric(g["bench_ret"], errors="coerce").dropna().iloc[0]) \
            if pd.to_numeric(g["bench_ret"], errors="coerce").notna().any() else float("nan")
        out.append({
            "date": day, "exit_date": str(g["exit_date"].iloc[0]),
            "n": int(len(g_ok)), "n_missing": int((~ok.loc[g.index]).sum()),
            "port_ret": port, "port_ret_cc": port_cc, "bench_ret": bench,
            "excess": port - bench if port == port and bench == bench else np.nan,
            "excess_cc": port_cc - bench if port_cc == port_cc and bench == bench else np.nan,
            "wfp": str(g["wfp"].dropna().iloc[0]) if g["wfp"].notna().any() else "",
        })
    return pd.DataFrame(out)


def stats(cfg: Config) -> dict:
    """长期成绩：批次数、组合平均超额、胜率、t 值，以及 rank 分档/按月/按 wfp 拆分。

    口径说明：t 值按**批次**算（20 日不重叠），不是按股票算——同一批 50 只高度相关，
    按股票算 t 会虚高 7 倍（√50）量级，这是这类台账最常见的自欺。
    """
    led = load_ledger(cfg)
    st = load_settle(cfg)
    bf = batch_frame(cfg)
    if bf.empty:
        return {"ok": False, "recorded_days": int(led["date"].nunique()) if not led.empty else 0,
                "settled_days": 0, "records": int(len(st)) if not st.empty else 0,
                "horizon": int(getattr(cfg, "paper_horizon", 20))}
    ex = pd.to_numeric(bf["excess"], errors="coerce").dropna()
    excc = pd.to_numeric(bf["excess_cc"], errors="coerce").dropna()
    out = {
        "ok": True,
        "horizon": int(getattr(cfg, "paper_horizon", 20)),
        "recorded_days": int(led["date"].nunique()),
        "settled_days": int(bf["date"].nunique()),
        "records": int(len(st)),
        "missing": int(bf["n_missing"].sum()),
        "port_mean": float(pd.to_numeric(bf["port_ret"], errors="coerce").mean()),
        "bench_mean": float(pd.to_numeric(bf["bench_ret"], errors="coerce").mean()),
        "excess_mean": float(ex.mean()) if len(ex) else float("nan"),
        "excess_hit": float((ex > 0).mean()) if len(ex) else float("nan"),
        "excess_t": _tstat(ex),
        "excess_cc_mean": float(excc.mean()) if len(excc) else float("nan"),
        "excess_cc_hit": float((excc > 0).mean()) if len(excc) else float("nan"),
        "cost_note": "未扣成本；按 BT_AUM 口径每批扣 20 日持仓的一次往返",
        "first_date": str(bf["date"].iloc[0]), "last_date": str(bf["date"].iloc[-1]),
    }
    try:  # 报告用：最近几批明细（NaN → None，便于 JSON）
        cols = ["date", "exit_date", "n", "n_missing", "port_ret", "port_ret_cc",
                "bench_ret", "excess"]
        out["recent"] = [{c: (None if pd.isna(r[c]) else r[c]) for c in cols
                          if c in bf.columns} for _, r in bf.tail(6).iterrows()]
    except Exception:
        pass
    # rank 分档：每档的逐票平均超额（单票口径，仅看结构，不当显著性）
    try:
        m = st.merge(led[["date", "code", "rank"]], on=["date", "code"], how="left")
        m["excess"] = pd.to_numeric(m["excess"], errors="coerce")
        m = m[m["status"].astype(str) == "ok"]
        m["bucket"] = pd.cut(pd.to_numeric(m["rank"], errors="coerce"),
                             [0, 10, 20, 30, 40, 50], labels=["1-10", "11-20", "21-30",
                                                              "31-40", "41-50"])
        out["rank_buckets"] = {str(k): {"n": int(len(g)), "excess_mean": float(g["excess"].mean())}
                               for k, g in m.groupby("bucket", observed=True)}
        out["by_month"] = {str(k): {"n": int(g["date"].nunique()),
                                    "excess_mean": float(pd.to_numeric(g["excess"], errors="coerce").mean())}
                           for k, g in bf.assign(month=bf["date"].astype(str).str[:6]).groupby("month")}
        if "wfp" in bf.columns and bf["wfp"].notna().any():
            out["by_wfp"] = {str(k): {"n": int(len(g)),
                                      "excess_mean": float(pd.to_numeric(g["excess"], errors="coerce").mean())}
                             for k, g in bf[bf["wfp"].astype(str) != ""].groupby("wfp")}
    except Exception:
        pass
    return out


def pending(cfg: Config, today: str | None = None) -> dict:
    """入账但未结算的批次信息（报告里给"还要等几天"）。"""
    led = load_ledger(cfg)
    st = load_settle(cfg)
    if led.empty:
        return {"recorded_days": 0, "settled_days": 0, "pending": 0, "next_settle": ""}
    today = (today or dt.date.today().strftime("%Y%m%d")).replace("-", "")[:8]
    days = calendar(cfg, extra_days=[today])
    pos = {d: i for i, d in enumerate(days)}
    horizon = int(getattr(cfg, "paper_horizon", 20))
    settled = set(st["date"].astype(str)) if not st.empty else set()
    pend = [d for d in led["date"].astype(str).unique() if d not in settled]
    nxt = ""
    for d in sorted(pend):
        if d in pos and pos[d] + horizon < len(days):
            nxt = days[pos[d] + horizon]
            break
    return {"recorded_days": int(led["date"].nunique()), "settled_days": int(len(settled)),
            "pending": len(pend), "next_settle": nxt}


def write_stats(cfg: Config) -> dict:
    s = stats(cfg)
    s.update(pending(cfg))
    try:
        os.makedirs(cfg.paper_dir, exist_ok=True)
        with open(stats_path(cfg), "w", encoding="utf-8") as f:
            json.dump({"generated": dt.datetime.now().isoformat(timespec="seconds"), **s},
                      f, ensure_ascii=False, indent=2, default=str)
    except Exception:
        pass
    return s


def summary_line(s: dict) -> str:
    """一行摘要（日志/飞书）。"""
    if not s or not s.get("ok"):
        return (f"台账：已入账 {int(s.get('recorded_days') or 0)} 批，"
                f"尚无到期结算（持有 {int(s.get('horizon') or 0)} 个交易日）")
    return (f"台账：{s['settled_days']} 批已结算 · 组合平均超额 "
            f"{s['excess_mean']:+.2%} · 胜率 {float(s['excess_hit'] or 0):.0%} · "
            f"t={float(s.get('excess_t') or float('nan')):+.2f}")

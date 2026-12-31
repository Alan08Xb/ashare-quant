"""基准指数（P0）：中证500 / 中证全指 / 沪深300+中证500 各半，供回测算真实超额。

为什么换基准：原回测的「基准」是**打分池等权**——被清洗掉的 ST/次新/低成交额股
天然是差股票，等权池本身就有正偏；拿策略组合减它，超额里混着「清洗规则」的贡献，
不是选股 alpha。专业工具的基准是指数：默认中证500 000905（本策略榜单以中大盘为主，
与「筛出 50 只能持有的票」的可比基准更接近）；中证全指 000985 覆盖全 A（含中小盘），
适合看「全市场选股」口径；300/500 各半是可选的风格中性近似。

实现：
  - 东财 push2his kline，指数 secid = 1.000985 / 1.000300 / 1.000905，fqt=0（价格指数）；
  - 落盘 data/static/index_hist.csv（date, code, close），带 6h 缓存；
  - 前向收益按「快照日序列的位置」shift(-n)，与价格面板 fwd 同口径；
  - 指数数据缺失 → 该日回退打分池等权，并在 backtest.json 里记 fallback 天数。
  - 价格指数不含分红，策略超额会被轻微高估（A股股息率约 2%，20 日周期影响 <0.2pp）。
"""

from __future__ import annotations

import datetime as dt
import os
import sys
import time

import pandas as pd

from .config import Config
from .fetch import KLINE_MIRRORS, KLINE_URL, _get_json, fetch_kline_tencent_new

INDEX_FILE = "index_hist.csv"

# key -> (展示名, [(指数代码, 权重)])
BENCHMARKS: dict[str, tuple[str, list[tuple[str, float]]]] = {
    "csi500": ("中证500", [("000905", 1.0)]),
    "csi300": ("沪深300", [("000300", 1.0)]),
    "csi1000": ("中证1000", [("000852", 1.0)]),
    "csi_all": ("中证全指", [("000985", 1.0)]),
    "300500": ("沪深300/中证500各半", [("000300", 0.5), ("000905", 0.5)]),
    "pool": ("打分池等权", []),
}

# 默认基准：中证500（2026-12-11 由中证全指改）；BENCHMARK=csi_all 可切回全指
DEFAULT_BENCHMARK = "csi500"

# 对照组：主基准之外**恒定披露**（防止"挑基准"/事后换口径刷超额）。
# 大盘（沪深300）看能否打赢机构标准；同市值档（中证1000）看超额是不是纯小盘 beta；
# 全市场（中证全指）保留原口径可与历史对比。缺数据的自动略过，不报错。
COMPARE_KEYS: tuple[str, ...] = ("csi300", "csi1000", "csi_all")


def index_path(cfg) -> str:
    return os.path.join(cfg.static_dir, INDEX_FILE)


def benchmark_label(cfg: Config | None = None, key: str | None = None) -> str:
    cfg = cfg or Config()
    k = (key or cfg.benchmark or DEFAULT_BENCHMARK).lower()
    return BENCHMARKS.get(k, BENCHMARKS[DEFAULT_BENCHMARK])[0]


def fetch_index_close(code: str, beg: str, end: str) -> pd.Series:
    """单只指数日收盘（价格指数，不复权）。返回 index=日期 的 close。

    2026-12-28：腾讯优先（sh000905 等，与东财 index_hist 398 天对账 99.3~99.7% 完全一致），
    东财 push2his 降为兜底（NAS 出口被 push2 限流）。
    """
    try:
        k = fetch_kline_tencent_new(code, beg, end, bars=600,
                                    sym="sh" + str(code).zfill(6))
        if k is not None and not k.empty:
            s = pd.Series(pd.to_numeric(k["close"], errors="coerce").values,
                          index=pd.to_datetime(k["date"], errors="coerce"))
            s = s[s.index.notna()].sort_index()
            if not s.empty:
                return s
    except Exception as e:
        print(f"      腾讯基准 {code} 失败（{type(e).__name__}: {e}），回退东财",
              file=sys.stderr)
    data = _get_json(KLINE_URL, {
        "secid": f"1.{code}", "klt": 101, "fqt": 0, "beg": beg, "end": end,
        "fields1": "f1,f2,f3,f4,f5,f6", "fields2": "f51,f53",
    }, retries=3, alt_urls=KLINE_MIRRORS, deadline=60).get("data")
    if not data or not data.get("klines"):
        return pd.Series(dtype=float)
    rows = [k.split(",") for k in data["klines"]]
    s = pd.Series({r[0]: float(r[1]) for r in rows if len(r) >= 2})
    if s.empty:
        return s
    s.index = pd.to_datetime(s.index, errors="coerce")
    return s[~s.index.isna()].sort_index()


def load_closes(cfg) -> pd.DataFrame:
    """读回指数收盘宽表（index=日期，columns=指数代码）。缺失返回空表。"""
    try:
        df = pd.read_csv(index_path(cfg), dtype={"code": str, "date": str})
    except Exception:
        return pd.DataFrame()
    if df.empty or not {"date", "code", "close"}.issubset(df.columns):
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    return df.pivot_table(index="date", columns="code", values="close", aggfunc="last")


def refresh(cfg: Config, days: int = 500, force: bool = False) -> pd.DataFrame:
    """刷新指数日线（带缓存；失败静默保留旧库，回测自动回退 pool 基准）。"""
    p = index_path(cfg)
    try:
        if (not force and os.path.exists(p)
                and (time.time() - os.path.getmtime(p)) < cfg.benchmark_cache_hours * 3600):
            df = load_closes(cfg)
            print(f"      基准指数缓存有效（{df.shape[1] if not df.empty else 0} 只），跳过刷新",
                  file=sys.stderr)
            return df
    except Exception:
        pass
    end = dt.date.today()
    # 只落「已收盘」的日线：盘中 10:00 的 refresh 会拿到当日未收盘 bar，若当天之后没再
    # 刷新（拉取失败日）就会永久留下一个盘中假收盘（实测 index_hist 20261223 中证500
    # 存 6467.42，实际收盘 6376.70）。所以 date < 今天(北京) 才入库，历史里的当日行也剔掉。
    today_bj = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).date()
    cutoff = today_bj.strftime("%Y%m%d")
    beg = end - dt.timedelta(days=days)
    codes = sorted({c for _, comps in BENCHMARKS.values() for c, _ in comps})
    rows = []
    for code in codes:
        try:
            s = fetch_index_close(code, beg.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
        except Exception as e:
            print(f"      !! 基准 {code} 拉取失败（{type(e).__name__}: {e}）", file=sys.stderr)
            continue
        if s.empty:
            print(f"      !! 基准 {code} 返回空（代码/接口变更？）", file=sys.stderr)
            continue
        rows += [{"date": d.strftime("%Y%m%d"), "code": code, "close": float(v)}
                 for d, v in s.items() if d.date() < today_bj]
    if not rows:
        print("      !! 基准指数刷新失败，沿用旧库", file=sys.stderr)
        return load_closes(cfg)
    new = pd.DataFrame(rows)
    old_path = p
    try:
        old = pd.read_csv(old_path, dtype={"date": str, "code": str})
        old = old[old["date"].astype(str) < cutoff]     # 剔掉可能残留的当日盘中行
        new = pd.concat([old, new], ignore_index=True)
    except Exception:
        pass
    new = new.drop_duplicates(subset=["date", "code"], keep="last").sort_values(
        ["date", "code"])
    os.makedirs(cfg.static_dir, exist_ok=True)
    new.to_csv(old_path, index=False, encoding="utf-8-sig")
    print(f"      基准指数：{new['code'].nunique()} 只 / {len(new)} 行")
    return load_closes(cfg)


def _composite_forward(closes: pd.DataFrame, comps, idx: pd.DatetimeIndex,
                       n: int) -> pd.Series | None:
    """加权组合指数在快照日序列上的前向收益；缺的指数自动从权重里剔除并归一。

    一个成分都取不到（本地没有该指数数据）时返回 None，让调用方明确知道缺数据。
    """
    acc = pd.Series(0.0, index=idx, dtype=float)
    wsum = pd.Series(0.0, index=idx, dtype=float)
    for code, w in comps:
        if code not in closes.columns:
            continue
        s = closes[code].reindex(idx, method="ffill")
        fwd = s.shift(-n) / s - 1.0
        ok = fwd.notna()
        acc.loc[ok] += w * fwd.loc[ok]
        wsum.loc[ok] += w
    if float(wsum.max()) <= 0:
        return None
    return (acc / wsum).where(wsum > 0)


def _snapshot_index(dates) -> pd.DatetimeIndex:
    """快照日 → 去重排序的 DatetimeIndex（无法解析的丢掉）。"""
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates), errors="coerce")).dropna()
    return pd.DatetimeIndex(sorted(set(idx.normalize())))


def forward_returns(dates, n: int, cfg: Config | None = None):
    """快照日序列上的基准前向收益。

    dates: 快照日（datetime 或 YYYYMMDD）；n: 前向快照日数（与 fwd_n 同口径）。
    返回 (Series index=日期, float)，无指数数据时 (None, label)。
    """
    cfg = cfg or Config()
    key = (cfg.benchmark or DEFAULT_BENCHMARK).lower()
    label, comps = BENCHMARKS.get(key, BENCHMARKS[DEFAULT_BENCHMARK])
    if not comps:
        return None, label
    closes = load_closes(cfg)
    if closes.empty:
        return None, label
    idx = _snapshot_index(dates)
    if len(idx) == 0:
        return None, label
    return _composite_forward(closes, comps, idx, n), label


def forward_returns_map(dates, n: int, cfg: Config | None = None,
                        keys=None) -> dict[str, tuple[pd.Series | None, str]]:
    """主基准 + 对照组一次算完（只读一遍 index_hist）。

    返回 {key: (series|None, 展示名)}；主基准排第一，其后是固定对照组。
    """
    cfg = cfg or Config()
    main_key = (cfg.benchmark or DEFAULT_BENCHMARK).lower()
    order = [main_key] + [k for k in (keys or COMPARE_KEYS)]
    closes = load_closes(cfg)
    idx = _snapshot_index(dates) if (dates is not None and len(dates) > 0) else pd.DatetimeIndex([])
    out: dict[str, tuple[pd.Series | None, str]] = {}
    for k in order:
        k = (k or "").lower()
        if k in out or k not in BENCHMARKS:
            continue
        label, comps = BENCHMARKS[k]
        if not comps or closes.empty or len(idx) == 0:
            out[k] = (None, label)
            continue
        out[k] = (_composite_forward(closes, comps, idx, n), label)
    return out

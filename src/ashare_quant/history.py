"""历史快照归档：供滚动回测（IC / 分位收益）积累数据。

三类文件（同一目录 data/history，NAS 本地、gitignored）：
  <YYYYMMDD>.csv        全市场一阶段因子表（回测打分的横截面）
  deep_<YYYYMMDD>.csv   深检信号（deepbt 用，列结构与快照不同）
  panel_<YYYYMMDD>.csv  全市场收盘价面板（未清洗！修幸存者偏差用）

价格面板单独存的原因：前向收益若从"当日清洗后的股票池"里取，被 ST/停牌/成交额
不达标挤出去的票就没有 fwd 收益（"挤出去"与"之后下跌"高度相关），底部组被系统性
删掉、IC 被系统性抬高。面板留全市场原始收盘价，前向收益一律从面板取。
"""

from __future__ import annotations

import os

import pandas as pd

from .config import Config

# 存档用列：因子输入列必须全存，否则权重/口径变更后历史无法复算，IC 序列作废
SNAPSHOT_COLS = [
    "code", "name", "industry", "price", "pct", "amount", "turnover",
    "pe", "pb", "mktcap", "floatcap", "ret_60", "ret_ytd", "roe",
    "gross_margin", "np_yoy", "revenue_yoy", "debt", "net_profit",
    "ret_120", "ret_20", "turnover20", "turnover5", "absr20", "heat_adj",
    "oneoff_profit", "amt20",
    # point-in-time 财务口径 + 资金面/筹码面慢变因子输入（2026-12 三件套）
    "report_date", "notice_date", "holder_num", "holder_chg", "margin_chg20",
    "f_value", "f_quality", "f_momentum", "f_lowvol", "f_liquidity", "f_lowrisk",
    "f_margin", "f_holder",
    "f_industry", "score", "rank", "wfp",
]

# 深检信号存档列：用于回测"深检规则(筹码/形态/买点)的历史命中率"
# score/score_adj/rank 由 apply_deep_adj 并入 deep_disp 后存档，供 deepbt 检验
# "精调分 score_adj 的排序是否真比纯因子分 score 更有效"（最终榜单 vs 回测口径）。
DEEP_COLS = [
    "code", "name", "buy", "stop", "ma20", "main_cost", "profit",
    "close_vs_cost", "conc90", "conc70", "peak_state", "chip_adj", "chip_tag",
    "pattern_yearly", "pattern_platform", "pattern_adj", "rec", "badges",
    "hard_risk", "score", "score_adj", "rank",
    # 利润质量口径（2026-12 加）：扣非同比 / 投资收益占归母比 → 判断"真成长 vs 账面增长"
    "deduct_np", "deduct_yoy", "deduct_ratio", "invest_income", "invest_ratio",
]

_PANEL_PREFIX = "panel_"
_DEEP_PREFIX = "deep_"


def snapshot_path(cfg: Config, day: str) -> str:
    return os.path.join(cfg.history_dir, f"{day}.csv")


def save_snapshot(df: pd.DataFrame, cfg: Config, day: str, wfp: str = "") -> str:
    """存档全市场一阶段因子表。wfp=权重指纹（权重变更后回测可分段）。"""
    os.makedirs(cfg.history_dir, exist_ok=True)
    out = df[[c for c in SNAPSHOT_COLS if c in df.columns]].copy()
    out.insert(0, "date", day)
    if "wfp" not in out.columns and wfp:
        out["wfp"] = wfp
    path = snapshot_path(cfg, day)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def deep_snapshot_path(cfg: Config, day: str) -> str:
    return os.path.join(cfg.history_dir, f"{_DEEP_PREFIX}{day}.csv")


def save_deep_snapshot(deep: pd.DataFrame, cfg: Config, day: str) -> str:
    """把当日深检结果单独存档，供后续对深检规则本身做回测。"""
    if deep is None or deep.empty:
        return ""
    os.makedirs(cfg.history_dir, exist_ok=True)
    out = deep[[c for c in DEEP_COLS if c in deep.columns]].copy()
    out.insert(0, "date", day)
    path = deep_snapshot_path(cfg, day)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def panel_path(cfg: Config, day: str) -> str:
    return os.path.join(cfg.history_dir, f"{_PANEL_PREFIX}{day}.csv")


def save_price_panel(snap: pd.DataFrame, cfg: Config, day: str) -> str:
    """存档全市场收盘价面板（**未清洗**的原始快照：code/price/amount）。

    必须用清洗前的快照：清洗会剔 ST/次新/停牌/低成交额，用清洗后的池子存面板
    等于把"后来掉出池子的票"从历史里抹掉 → 回测幸存者偏差。
    """
    if snap is None or snap.empty or "code" not in snap.columns or "price" not in snap.columns:
        return ""
    os.makedirs(cfg.history_dir, exist_ok=True)
    cols = ["code", "price"] + [c for c in ("prev_close", "pct", "amount", "name")
                                if c in snap.columns]
    out = snap[cols].copy()
    out["code"] = out["code"].astype(str).str.zfill(6)
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out.insert(0, "date", day)
    path = panel_path(cfg, day)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_panel(cfg: Config) -> pd.DataFrame:
    """读回全市场收盘价面板（宽表：index=date YYYYMMDD 字符串，columns=code）。

    无面板文件（旧存档）时返回空表，回测自动回退旧口径。
    """
    if not os.path.isdir(cfg.history_dir):
        return pd.DataFrame()
    frames = []
    for fn in sorted(os.listdir(cfg.history_dir)):
        if fn.startswith(_PANEL_PREFIX) and fn.endswith(".csv"):
            try:
                frames.append(pd.read_csv(os.path.join(cfg.history_dir, fn),
                                          dtype={"code": str}))
            except Exception:
                continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["date"].astype(str).str.replace("-", "", regex=False).str[:8]
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.pivot_table(index="date", columns="code", values="price", aggfunc="last")


def load_panel_extra(cfg: Config) -> pd.DataFrame:
    """读回价格面板的附加列（date/code/prev_close/pct/name），供回测涨停可交易性过滤。

    旧存档无这些列 → 返回空表，回测跳过涨停过滤（不误伤）。
    """
    if not os.path.isdir(cfg.history_dir):
        return pd.DataFrame()
    frames = []
    for fn in sorted(os.listdir(cfg.history_dir)):
        if fn.startswith(_PANEL_PREFIX) and fn.endswith(".csv"):
            try:
                f = pd.read_csv(os.path.join(cfg.history_dir, fn), dtype={"code": str})
            except Exception:
                continue
            cols = [c for c in ("date", "code", "prev_close", "pct", "name")
                    if c in f.columns]
            if {"date", "code", "pct"}.issubset(cols):
                frames.append(f[cols])
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["date"].astype(str).str.replace("-", "", regex=False).str[:8]
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["pct"] = pd.to_numeric(df["pct"], errors="coerce")
    return df


def _parse_date_col(s: pd.Series) -> pd.Series:
    """把 '20261201' / '2026-12-01' 统一解析为日期。

    pandas 2.x 的 to_datetime 对 8 位整数串（如 '20261201'）会按纳秒纪元解释成
    1970 年（Pandas4Warning 预警过）——必须显式 format=%Y%m%d，再回退通用解析。
    """
    raw = s.astype(str).str.strip().str.replace("-", "", regex=False).str[:8]
    d = pd.to_datetime(raw, format="%Y%m%d", errors="coerce")
    return d.fillna(pd.to_datetime(s.astype(str), errors="coerce"))


def load_deep_history(cfg: Config) -> pd.DataFrame:
    """读回所有历史深检信号（deep_*.csv），拼接成长表。"""
    if not os.path.isdir(cfg.history_dir):
        return pd.DataFrame()
    frames = []
    for fn in sorted(os.listdir(cfg.history_dir)):
        if fn.startswith(_DEEP_PREFIX) and fn.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(cfg.history_dir, fn), dtype={"code": str}))
    if not frames:
        return pd.DataFrame()
    h = pd.concat(frames, ignore_index=True)
    h["date"] = _parse_date_col(h["date"])
    return h


def load_history(cfg: Config) -> pd.DataFrame:
    """读回所有历史快照（含当日），拼接成一个长表。

    deep_<day>.csv（深检信号，无 price/score）与 panel_<day>.csv（宽表价格面板）都
    不能混进回测长表——否则 date.nunique() 虚增、n_cross 错、fwd 收益被 NaN 行污染。
    """
    if not os.path.isdir(cfg.history_dir):
        return pd.DataFrame()
    frames = []
    for fn in sorted(os.listdir(cfg.history_dir)):
        if not fn.endswith(".csv"):
            continue
        if fn.startswith(_DEEP_PREFIX) or fn.startswith(_PANEL_PREFIX):
            continue
        frames.append(pd.read_csv(os.path.join(cfg.history_dir, fn), dtype={"code": str}))
    if not frames:
        return pd.DataFrame()
    h = pd.concat(frames, ignore_index=True)
    h["date"] = _parse_date_col(h["date"])
    h["date_n"] = h["date"].dt.strftime("%Y%m%d")
    return h


def list_available_days(cfg: Config) -> list[str]:
    if not os.path.isdir(cfg.history_dir):
        return []
    return sorted(os.path.splitext(fn)[0] for fn in os.listdir(cfg.history_dir)
                  if fn.endswith(".csv") and not fn.startswith((_DEEP_PREFIX, _PANEL_PREFIX)))


def save_all(cfg: Config, day: str, first_pass: pd.DataFrame, deep_disp: pd.DataFrame,
             raw_snap: pd.DataFrame, wfp: str = "") -> list[str]:
    """一次存齐三类产物（快照/深检/价格面板），返回写成功的路径列表。"""
    paths = [save_snapshot(first_pass, cfg, day, wfp)]
    if deep_disp is not None and not deep_disp.empty:
        p = save_deep_snapshot(deep_disp, cfg, day)
        if p:
            paths.append(p)
    p = save_price_panel(raw_snap, cfg, day)
    if p:
        paths.append(p)
    return paths

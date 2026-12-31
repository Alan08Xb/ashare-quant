"""深度校验：对综合分靠前的候选，逐只做基本面 / 成长 / 技术面 / 雷区扫描。

把用户的自选逻辑落地为可执行规则：
  1) 基本面硬指标：ROE 连续 N 年、经营现金流/净利、毛利率、负债率
  2) 成长加分：营收/净利同比
  3) 技术面择时：20 日均线 + 量能 + 筹码分布估算
  4) 雷区扫描：商誉、存贷双高、应收异常、大股东质押(可选)

输出每只股票的“信号徽章” + 一个透明的规则建议（不是荐股，是帮你归类）。
"""

from __future__ import annotations

import datetime as dt
import sys

import numpy as np
import pandas as pd

from .config import Config
from .fetch import (fetch_balance, fetch_income, fetch_kline, fetch_kline_auto,
                    fetch_kline_close, fetch_main_finance, fetch_top_holders)


# ---------------- 技术面 ----------------

def _ma_state(k: pd.DataFrame) -> str:
    """5/10/20/60 均线排列。"""
    if len(k) < 65:
        return "数据不足"
    c = k["close"]
    ma5, ma10, ma20, ma60 = (c.rolling(w).mean().iloc[-1] for w in (5, 10, 20, 60))
    if pd.isna(ma20) or pd.isna(ma60):
        return "数据不足"
    if ma5 > ma10 > ma20 > ma60:
        return "多头"
    if ma5 < ma10 < ma20 < ma60:
        return "空头"
    return "纠缠"


def technical(k: pd.DataFrame) -> dict:
    if k.empty or len(k) < 25:
        return {"ok": False}
    c = k["close"]
    last = c.iloc[-1]
    ma20 = c.rolling(20).mean().iloc[-1]
    dev20 = (last / ma20 - 1) if pd.notna(ma20) and ma20 > 0 else np.nan
    vol20 = k["volume"].rolling(20).mean().iloc[-1]
    vol_last = k["volume"].iloc[-1]
    vol_ratio = (vol_last / vol20) if (pd.notna(vol20) and vol20 > 0) else np.nan
    ret20 = (last / c.iloc[-21] - 1) if len(k) > 21 and c.iloc[-21] > 0 else np.nan
    lo, hi = c.min(), c.max()
    perc = (last - lo) / (hi - lo) if hi > lo else np.nan  # 近一年价格位置(估值位置近似)
    if vol_ratio is None or (pd.notna(vol_ratio) and np.isnan(vol_ratio)):
        vol_state = "平量"
    elif vol_ratio >= 1.5:
        vol_state = "放量"
    elif vol_ratio <= 0.7:
        vol_state = "缩量"
    else:
        vol_state = "平量"
    return {
        "ok": True,
        "ma_state": _ma_state(k),
        "close_vs_ma20": dev20,
        "vol_ratio": vol_ratio,
        "vol_state": vol_state,
        "ret20": ret20,
        "price_perc": perc,
    }


def _triangle(kdf: pd.DataFrame, bins: int) -> dict:
    """三角分布筹码核心算法（全窗口 / 近 30 日主力成本共用）。

    每天把当日成交量按三角分布摊到 [low,high] 价格带上（峰值在均价，向两端线性衰减），
    先按当日换手率 t 对存量筹码衰减 (1-t) 再叠加当日筹码，最后归一化。
    返回 {"centers","x","cost_line"}；数据不足返回 {}。
    """
    o = kdf["open"].values.astype(float)
    c = kdf["close"].values.astype(float)
    h = kdf["high"].values.astype(float)
    l = kdf["low"].values.astype(float)
    turn_raw = kdf["turnover"].values.astype(float)
    med = np.nanmedian(turn_raw)
    if np.isnan(med):
        return {}   # 全窗口无换手数据：筹码分布不可信（与旧“全跳过→全零”同结果）
    # 缺失换手日用窗口内中位数插补而非跳过：跳过会丢失当日衰减与筹码叠加，
    # 使早期缺换手数据的票成本线偏向近期。
    turn = np.nan_to_num(turn_raw, nan=med).clip(0, 100) / 100.0
    n = len(kdf)
    lo, hi = l.min(), h.max()
    if n == 0 or not (hi > lo) or np.isnan(hi) or np.isnan(lo):
        return {}
    step = (hi - lo) / bins
    if step <= 0:
        return {}
    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    x = np.zeros(bins)
    for i in range(n):
        t = min(turn[i], 1.0)
        if t <= 0:
            continue
        x *= (1.0 - t)
        avg = (o[i] + c[i] + h[i] + l[i]) / 4.0
        if h[i] == l[i]:                    # 一字板：全量堆在均价带
            x[int(np.clip((avg - lo) / step, 0, bins - 1))] += t
        else:
            L = int(np.clip((l[i] - lo) / step, 0, bins - 1))
            H = int(np.clip((h[i] - lo) / step, 0, bins - 1))
            peak = 2.0 / (h[i] - l[i])      # 使三角形面积积分 = 1
            for j in range(L, H + 1):
                p = centers[j]
                if p <= avg:
                    w = (p - l[i]) / (avg - l[i]) if avg > l[i] else 1.0
                else:
                    w = (h[i] - p) / (h[i] - avg) if h[i] > avg else 1.0
                x[j] += t * peak * w
    if x.sum() <= 1e-9:
        return {}
    x = x / x.sum()
    return {"centers": centers, "x": x, "cost_line": float((centers * x).sum())}


def chip_distribution(k: pd.DataFrame, window: int = 120, bins: int = 90) -> dict:
    """筹码分布估算（三角分布 + 换手衰减，非精确数据，勿当主力底牌）。

    算法（对比旧版"逐日单点+换手衰减"）：
      1. 把窗口内 [最低, 最高] 价格区间划分为 bins 个价格带；
      2. 对每一天，该日成交量按"三角分布"摊到当日 [low, high] 的各个价格带上：
         峰值位于均价 (O+C+H+L)/4，向两端线性衰减为 0（一字板则全量堆在该价）；
      3. 每天先按当日换手率 t 对全部存量筹码做衰减 (1-t)，再叠加当日新增三角筹码；
      4. 最后归一化，得各价格带的筹码占比。
    相比旧版"每天只有一个价点"更贴近真实成交分布，获利盘/集中度更可信。
    """
    if len(k) < 60 or "turnover" not in k.columns:
        return {"ok": False}
    k = k.tail(window).copy()
    res = _triangle(k, bins)
    if not res:
        return {"ok": False}
    centers, x, cost_line = res["centers"], res["x"], res["cost_line"]
    last = float(k["close"].iloc[-1])

    profit = float(x[centers < last].sum())        # 获利盘比例
    dev_cost = last / cost_line - 1 if cost_line > 0 else np.nan

    # 30 日主力筹码成本均线：仅用最近 30 根 K 线重算（同算法，复用 _triangle）
    k30 = k.tail(30)
    res30 = _triangle(k30, bins) if len(k30) >= 20 else {}
    main_cost = float(res30["cost_line"]) if res30 else float("nan")

    # 峰数判定（在筹码分布上找局部峰）
    sm = np.convolve(x, np.ones(3) / 3, mode="same")
    peaks = [i for i in range(1, bins - 1)
             if sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 0.05]
    if len(peaks) == 0:
        peak_state = "发散"
    elif len(peaks) == 1:
        peak_state = "单峰"
    elif len(peaks) == 2:
        peak_state = "双峰"
    else:
        peak_state = "多峰"
    # 90% / 70% 筹码集中度：对应分位价格带的收窄程度，越小越集中
    cum = np.cumsum(x)

    def _quantile(q: float) -> float:
        idx = int(np.searchsorted(cum, q))
        return float(centers[min(idx, bins - 1)])

    lo90, hi90 = _quantile(0.05), _quantile(0.95)
    lo70, hi70 = _quantile(0.15), _quantile(0.85)
    conc90 = (hi90 - lo90) / (hi90 + lo90) if hi90 + lo90 > 0 else np.nan
    conc70 = (hi70 - lo70) / (hi70 + lo70) if hi70 + lo70 > 0 else np.nan
    return {
        "ok": True,
        "profit": profit,
        "cost_line": cost_line,
        "main_cost": main_cost,          # 30 日主力筹码成本均线
        "close_vs_cost": dev_cost,
        "peak_state": peak_state,
        "chip_lo": lo90,
        "chip_hi": hi90,
        "conc90": conc90,                # 90%筹码集中度
        "conc70": conc70,                # 70%筹码集中度
    }


# ---------------- 结构形态策略 ----------------

def pattern_yearly_pullback(k: pd.DataFrame, lookback: int = 60) -> bool:
    """回踩年线策略：趋势上行后缩量回踩年线获支撑。

    规则：
      1. 取最近 lookback 日；前段为期间最高收盘价之前的 K 线，后段为其后；
      2. 前段首日收盘在年线(250日)下方、末日收盘在年线上方（即完成上穿年线）；
      3. 后段全程收盘都在年线上方（回踩不破年线）；
      4. 最高价日到后段最低价日相隔 10~50 个自然日；
      5. 回踩缩量：最高价日量 / 后段最低量日量 > 2，且回踩低点价 / 高点价 < 0.8。
    """
    if k is None or len(k) < 250 + lookback:
        return False
    kk = k.copy()
    kk["ma250"] = kk["close"].rolling(250).mean()
    seg = kk.tail(lookback).dropna(subset=["ma250"])
    if len(seg) < 10:
        return False
    i_hi = seg["close"].idxmax()
    front = seg.loc[seg.index < i_hi]
    back = seg.loc[seg.index >= i_hi]
    if len(front) < 5 or len(back) < 5:
        return False
    # 前段上穿年线
    if not (front.iloc[0]["close"] < front.iloc[0]["ma250"]
            and front.iloc[-1]["close"] > front.iloc[-1]["ma250"]):
        return False
    # 后段全程不破年线
    if (back["close"] < back["ma250"]).any():
        return False
    i_lo = back["close"].idxmin()
    days = (seg.loc[i_lo, "date"] - seg.loc[i_hi, "date"]).days
    if not (10 <= days <= 50):
        return False
    v_hi, v_lo = seg.loc[i_hi, "volume"], seg.loc[i_lo, "volume"]
    if v_lo <= 0 or v_hi / v_lo <= 2:
        return False
    if seg.loc[i_lo, "close"] / seg.loc[i_hi, "close"] >= 0.8:
        return False
    return True


def pattern_platform_breakout(k: pd.DataFrame, lookback: int = 60,
                              min_amount: float = 0.0) -> bool:
    """平台突破策略：长期平台整理后放量突破年线区间上沿。

    规则：
      1. 取最近 lookback 日，找到某日：收盘价 ≥ 60日线 > 开盘价（放量长阳上穿60日线）；
      2. 该日当日放量上涨：涨跌幅≥2%、收盘≥开盘、量/5日均量≥2；
         （成交额门槛 min_amount 仅当>0才启用；深检池已过 min_amount 清洗，默认不额外卡额）
      3. 且突破之前的该区间内，任意一日收盘价与 60 日线的偏离都在 -5%~20%（平台区间不破位）。
    """
    if k is None or len(k) < 60 + lookback:
        return False
    kk = k.copy()
    kk["ma60"] = kk["close"].rolling(60).mean()
    kk["vol5"] = kk["volume"].rolling(5).mean()
    seg = kk.tail(lookback).dropna(subset=["ma60", "vol5"])
    if len(seg) < 10:
        return False
    idx = list(seg.index)
    for i, di in enumerate(idx):
        row = seg.loc[di]
        if not (row["close"] >= row["ma60"] > row["open"]):
            continue
        if row["close"] < row["open"]:
            continue
        if min_amount > 0 and row["amount"] < min_amount:
            continue
        if row["volume"] / row["vol5"] < 2:
            continue
        prev_close = seg["close"].iloc[i - 1] if i > 0 else np.nan
        if np.isnan(prev_close) or row["close"] / prev_close - 1 < 0.02:
            continue
        # 突破之前：平台区间收盘与60日线偏离在 -5%~20%
        before = seg.loc[seg.index < di]
        if len(before) < 5:
            continue
        dev = (before["close"] - before["ma60"]) / before["ma60"]
        if ((dev < -0.05) | (dev > 0.20)).any():
            continue
        return True
    return False


# ---------------- 基本面 ----------------

def _annual(mf: pd.DataFrame) -> pd.DataFrame:
    """取出年报（12-31）行。"""
    if mf.empty:
        return mf
    d = pd.to_datetime(mf["REPORT_DATE"], errors="coerce")
    mf = mf.assign(_dt=d)
    return mf[mf["_dt"].dt.month == 12]


def _wsum(vals: list, w: tuple) -> float | None:
    """对最近 3 期做加权；权重归一化（0.6/0.2/0.2）。缺期则跳过该期并重新归一。"""
    import math
    pairs = [(a, b) for a, b in zip(vals, w)
             if a is not None and not (isinstance(a, float) and math.isnan(a))]
    if not pairs:
        return None
    tot = sum(p for _, p in pairs)
    if tot <= 0:
        return None
    return float(sum(v * p for v, p in pairs) / tot)


def fundamental(code: str, cfg: Config) -> dict:
    mf = fetch_main_finance(code)
    bl = fetch_balance(code)
    r: dict = {"ok": False}

    if not mf.empty:
        mf["_dt"] = pd.to_datetime(mf["REPORT_DATE"], errors="coerce")
        mf = mf.dropna(subset=["_dt"]).sort_values("_dt")
        latest = mf.iloc[-1]
        # 最近 3 个报告期（最新在前），用于 0.6/0.2/0.2 加权
        last3 = list(mf.tail(3).iloc[::-1].to_dict("records"))
        roe_w = _wsum([x.get("ROEJQ") for x in last3], cfg.fin_w)
        gm_w = _wsum([x.get("XSMLL") for x in last3], cfg.fin_w)
        debt_w = _wsum([x.get("ZCFZL") for x in last3], cfg.fin_w)
        cf_w = _wsum(
            [x.get("MGJYXJJE") / x.get("EPSJB") if x.get("EPSJB") and x.get("EPSJB") > 0
             else None for x in last3], cfg.fin_w)
        ann = _annual(mf).sort_values("_dt")
        # ROE 连续 N 年 ≥ 阈值（取最近最多 3 个年报）
        roe_vals = ann["ROEJQ"].dropna().tail(3).tolist()
        roe_n = int(sum(1 for v in roe_vals if v >= cfg.roe_min)) if roe_vals else 0
        roe_years = len(roe_vals)
        # ROE 稳定性：最近最多 4 个年报的变异系数(标准差/均值)，越小越稳定。
        # 只做信号徽章/AI 素材，不改分——能否进排序由 deepbt 回测验证后再定。
        roe_all = ann["ROEJQ"].dropna().tail(4).tolist()
        if len(roe_all) >= 3:
            _m = float(np.mean(roe_all))
            roe_cv = (float(np.std(roe_all)) / abs(_m)) if abs(_m) > 1e-9 else np.nan
        else:
            roe_cv = np.nan
        ann_latest = ann.iloc[-1] if not ann.empty else latest
        eps, cf = ann_latest.get("EPSJB", np.nan), ann_latest.get("MGJYXJJE", np.nan)
        cash_ratio = (cf / eps) if (pd.notna(eps) and pd.notna(cf) and eps > 0) else np.nan
        r.update({
            "ok": True,
            "roe_n": roe_n, "roe_years": roe_years,
            "roe_recent": float(ann_latest["ROEJQ"]) if pd.notna(ann_latest.get("ROEJQ")) else np.nan,
            "roe_cv": roe_cv,            # 最近4年报ROE变异系数（稳定性素材，不改分）
            "roe_w": roe_w,                # 三期加权 ROE
            "cash_ratio": cash_ratio,
            "cash_ratio_w": cf_w,          # 三期加权 经营现金/净利
            "gross_margin": gm_w,          # 三期加权毛利率
            "debt": debt_w,                # 三期加权负债率
            "np_yoy": float(latest["PARENTNETPROFITTZ"]) if pd.notna(latest.get("PARENTNETPROFITTZ")) else np.nan,
            "revenue_yoy": float(latest["TOTALOPERATEREVETZ"]) if pd.notna(latest.get("TOTALOPERATEREVETZ")) else np.nan,
            "ar_ratio": float(latest["YSZKYYSR"]) if pd.notna(latest.get("YSZKYYSR")) else np.nan,
        })

    if not bl.empty:
        bl["_dt"] = pd.to_datetime(bl["REPORT_DATE"], errors="coerce")
        b = bl.sort_values("_dt").iloc[-1]
        eq = b["TOTAL_ASSETS"] - b["TOTAL_LIABILITIES"]
        ta = b["TOTAL_ASSETS"]
        gw = (b["GOODWILL"] / eq) if (pd.notna(eq) and pd.notna(b.get("GOODWILL")) and eq > 0) else np.nan
        cd_double = (
            pd.notna(b.get("MONETARYFUNDS")) and pd.notna(b.get("SHORT_LOAN")) and pd.notna(ta) and ta > 0
            and (b["MONETARYFUNDS"] / ta) > 0.2 and (b["SHORT_LOAN"] / ta) > 0.1
        )
        r.update({
            "goodwill_ratio": gw,
            "cash_asset_ratio": float(b["MONETARYFUNDS"] / ta) if (pd.notna(b.get("MONETARYFUNDS")) and ta and ta > 0) else np.nan,
            "cd_double": bool(cd_double),
        })

    # ---- 利润质量口径（扣非 / 投资收益）：识别"利润不是主营来的" ----
    # 归母同比会被低基数与一次性损益放大；扣非同比 + 投资收益占比才是判断"真成长 vs 账面增长"的依据。
    # 失败只留空（资料缺失时判断层显示 —，绝不阻塞深检）。
    try:
        inc = fetch_income(code)
        if not inc.empty:
            inc["_dt"] = pd.to_datetime(inc["REPORT_DATE"], errors="coerce")
            inc = inc.dropna(subset=["_dt"]).sort_values("_dt")
            i0 = inc.iloc[-1]
            pnp = i0.get("PARENT_NETPROFIT")
            dnp = i0.get("DEDUCT_PARENT_NETPROFIT")
            inv = i0.get("INVEST_INCOME")
            fv = i0.get("FAIRVALUE_CHANGE_INCOME")
            pnp_f = float(pnp) if pd.notna(pnp) else np.nan
            if pd.notna(dnp):
                r["deduct_np"] = float(dnp)
                r["deduct_yoy"] = (float(i0["DEDUCT_PARENT_NETPROFIT_YOY"])
                                   if pd.notna(i0.get("DEDUCT_PARENT_NETPROFIT_YOY")) else np.nan)
                r["deduct_ratio"] = (float(dnp) / pnp_f
                                     if pnp_f == pnp_f and abs(pnp_f) > 1e-6 else np.nan)
                inv_f = float(inv) if pd.notna(inv) else 0.0
                fv_f = float(fv) if pd.notna(fv) else 0.0
                r["invest_income"] = float(inv) if pd.notna(inv) else np.nan
                r["invest_ratio"] = ((inv_f + fv_f) / pnp_f
                                     if pnp_f == pnp_f and abs(pnp_f) > 1e-6 else np.nan)
            if i0.get("REPORT_DATE") is not None:
                r["income_period"] = str(i0["REPORT_DATE"])[:10]
    except Exception:
        pass
    return r


def pledge_ratio(code: str) -> float | None:
    """大股东质押比例（可选）：依赖 akshare，未安装则返回 None（不报错）。"""
    try:
        import akshare as ak
        df = ak.stock_gpzy_pledge_ratio_em(symbol=code)
        if df is None or df.empty:
            return None
        col = [c for c in df.columns if "质押比例" in c]
        if not col:
            return None
        return float(pd.to_numeric(df[col[0]], errors="coerce").dropna().iloc[-1]) / 100.0
    except Exception:
        return None


def fund_holding(code: str, cfg: Config) -> dict:
    """看前 fund_top_n 大股东的持股比例环比与是否新进（东财自带字段）。

    用东财 RPT_F10_EH_HOLDERS 的 HOLD_NUM_RATIO(持股比例%) / CHANGE_RATIO(环比%) /
    HOLDER_NEW(新进)，判定大基金是 增持/新进(高加分)、持平持有(中加分)、还是减持(扣分)。
    范围从前十大扩到前 fund_top_n(默认20)大股东，信号从"是否在榜"改为"持股比例环比"。
    返回 {ok, new, rising, hold, falling, names, ratio_sum, ratio_change, bonus}。
    字段缺失(降级源)时环比归 0 → 退化为持平持有，绝不崩 run。
    """
    out = {"ok": False, "new": False, "rising": False, "hold": False, "falling": False,
           "names": [], "ratio_sum": 0.0, "ratio_change": 0.0, "bonus": 0.0,
           # 北向代理（香港中央结算持股环比，季度披露；2024-08 起无日频个股数据）
           "hkcc_ratio": 0.0, "hkcc_change": 0.0, "hkcc_bonus": 0.0}
    try:
        h = fetch_top_holders(code, size=max(2 * cfg.fund_top_n, 30))
        if h.empty or "END_DATE" not in h.columns or "HOLDER_NAME" not in h.columns:
            return out
        h = h.assign(_d=pd.to_datetime(h["END_DATE"], errors="coerce")).dropna(subset=["_d"])
        if h.empty:
            return out
        # 只看最新报告期；东财 CHANGE_RATIO 已是各股东相对上期的环比
        latest_d = h["_d"].max()
        cur = h[h["_d"] == latest_d].copy()
        if "HOLD_NUM_RATIO" in cur.columns:
            cur["HOLD_NUM_RATIO"] = pd.to_numeric(cur["HOLD_NUM_RATIO"], errors="coerce")
            cur = cur.sort_values("HOLD_NUM_RATIO", ascending=False)
        cur = cur.head(cfg.fund_top_n)   # 前 fund_top_n 大股东
        found = cur[cur["HOLDER_NAME"].astype(str).apply(
            lambda n: any(kw in n for kw in cfg.fund_keywords))]
        if found.empty:
            return out
        names = sorted(set(found["HOLDER_NAME"].astype(str)))
        ratio = (pd.to_numeric(found.get("HOLD_NUM_RATIO"), errors="coerce")
                 if "HOLD_NUM_RATIO" in found.columns else None)
        ratio_sum = float(ratio.fillna(0.0).sum()) if ratio is not None else 0.0
        chg = (pd.to_numeric(found.get("CHANGE_RATIO"), errors="coerce")
               if "CHANGE_RATIO" in found.columns else None)
        ratio_change = float(chg.fillna(0.0).sum()) if chg is not None else 0.0
        # 新进：东财 HOLDER_NEW 标记；字段缺失时视为未标记(保守)
        is_new = False
        if "HOLDER_NEW" in found.columns:
            is_new = bool(pd.to_numeric(found.get("HOLDER_NEW"), errors="coerce")
                          .fillna(0).gt(0).any())
        th = cfg.fund_change_thresh
        rising = ratio_change > th
        falling = ratio_change < -th
        if falling:
            bonus = float(cfg.fund_bonus_cut)
        elif rising or is_new:
            bonus = float(cfg.fund_bonus_new)
        else:
            bonus = float(cfg.fund_bonus_hold)
        out.update({"ok": True, "new": bool(is_new), "rising": bool(rising),
                    "hold": bool(not rising and not falling and not is_new),
                    "falling": bool(falling), "names": names,
                    "ratio_sum": round(ratio_sum, 2), "ratio_change": round(ratio_change, 2),
                    "bonus": bonus})
        # 北向代理：前 fund_top_n 大股东里的「香港中央结算」持股比例环比。
        # 2024-08-19 起交易所不再日频披露北向个股持股，只能做季度慢变信号；
        # 与 fund_bonus 分开算，由 _deep_one 相加进深检层。
        try:
            hk = cur[cur["HOLDER_NAME"].astype(str).apply(
                lambda n: any(kw in n for kw in cfg.hkcc_keywords))]
            if not hk.empty:
                hr = pd.to_numeric(hk.get("HOLD_NUM_RATIO"), errors="coerce")
                hc = pd.to_numeric(hk.get("CHANGE_RATIO"), errors="coerce")
                hkcc_change = float(hc.fillna(0.0).sum()) if hc is not None else 0.0
                hkcc_bonus = 0.0
                if hkcc_change > float(cfg.hkcc_thresh):
                    hkcc_bonus = float(cfg.hkcc_bonus_up)
                elif hkcc_change < -float(cfg.hkcc_thresh):
                    hkcc_bonus = float(cfg.hkcc_bonus_down)
                out.update({"hkcc_ratio": round(float(hr.fillna(0.0).sum()), 2) if hr is not None else 0.0,
                            "hkcc_change": round(hkcc_change, 2),
                            "hkcc_bonus": hkcc_bonus})
        except Exception:
            pass
        return out
    except Exception:
        return out


def buy_zone(k: pd.DataFrame, chip: dict) -> dict:
    """建议买入价 / 止损价：以 20 日线与 30 日主力筹码成本均线的较高者为支撑参考。

    参考列：
      - ma20       20 日均线
      - cost_line  筹码成本均线（全窗口加权）
      - main_cost  主力筹码成本均线（近 30 日加权）
    建议买入 = max(ma20, main_cost)；现价跌破 20 日线时以 20 日线为买点（等站上）。
    """
    if k.empty or len(k) < 25:
        return {"buy": None, "stop": None, "ma20": None, "cost_line": None, "main_cost": None}
    close = k["close"]
    ma20 = close.rolling(20).mean().iloc[-1]
    cost = chip.get("cost_line") if chip and chip.get("ok") else np.nan
    main_cost = chip.get("main_cost") if chip and chip.get("ok") else np.nan
    # 支撑参考：20 日线 与 主力(30日)筹码成本均线的较高者
    refs = [v for v in (ma20, main_cost) if pd.notna(v) and v > 0]
    support = max(refs) if refs else (float(ma20) if pd.notna(ma20) else float("nan"))
    last = close.iloc[-1]
    if last < ma20:                     # 空头/跌破：以 20 日线为买点(等站上)
        buy, stop = float(ma20), float(ma20) * 0.95
    else:
        ref = float(support)
        # 支撑参考可能高于现价（急跌后 30 日成本线仍在头顶）：买点钳制到现价，
        # 避免“建议买入价 > 现价”的怪异语义（高于现价时按现价等回踩再买）。
        buy = ref if ref <= last else last
        stop = buy * 0.95
    return {"buy": round(buy, 2), "stop": round(stop, 2),
            "ma20": round(float(ma20), 2) if pd.notna(ma20) else None,
            "cost_line": round(float(cost), 2) if pd.notna(cost) else None,
            "main_cost": round(float(main_cost), 2) if pd.notna(main_cost) else None}


def chip_parts(d: dict, cfg: Config) -> tuple[float, float]:
    """筹码位置的 (加分, 惩罚) 两个分量（分开返回，供打分与徽章打标共用）。

    加法项（基本面好时）：贴成本 +chip_bonus、超跌 +chip_bonus_dip、筹码集中 +chip_bonus_conc；
    惩罚项：价格远高于筹码成本线 / 获利盘过高 → 追高接盘风险。
    两者量纲必须一致（2026-12 修：惩罚此前硬编码在旧 4.0 量纲，上限 2.0 = 加分上限
    0.25 的 8 倍，等于"追高即一票否决"）。现在斜率/上限都由 config 标定。
    """
    dev, profit = d.get("close_vs_cost"), d.get("profit")
    if not d.get("chip_ok") or pd.isna(dev) or pd.isna(profit):
        return 0.0, 0.0
    pen = 0.0
    # 追高惩罚：价格远高于筹码成本线 → 大多数持仓者浮盈巨大 → 抛压/接盘风险
    if dev > cfg.chip_pen_dev:
        pen += min((dev - cfg.chip_pen_dev) * float(cfg.chip_pen_slope),
                   float(cfg.chip_pen_cap))
    # 获利盘过高（>85% 浮盈）→ 主力随时兑现
    if profit > cfg.chip_pen_profit:
        pen += min((profit - cfg.chip_pen_profit) * float(cfg.chip_pen_profit_slope),
                   float(cfg.chip_pen_profit_cap))
    # 低位机会：基本面好 且 价格贴近成本线(主力浮盈小) → 抛压小、机会大
    qok = quality_ok(d, cfg)
    bonus = 0.0
    if qok and -cfg.chip_bonus_dev <= dev <= cfg.chip_bonus_dev and 0.15 <= profit <= 0.75:
        bonus = float(cfg.chip_bonus)
    elif qok and dev < -cfg.chip_bonus_dev and profit <= 0.35:
        bonus = float(cfg.chip_bonus_dip)   # 主力明显浮亏 + 基本面好 → 超跌机会
    # 筹码高度集中 + 基本面好 → 主力锁仓、抛压小
    c90 = d.get("conc90")
    if qok and c90 is not None and c90 == c90 and c90 < cfg.chip_conc_tight:
        bonus += float(cfg.chip_bonus_conc)
    return float(bonus), float(pen)


def chip_tag(adj: float, cfg: Config) -> str:
    """筹码打标：贴成本（加分够显著）/ 追高（有惩罚），供徽章与 deepbt 分组用。

    2026-12 修：此前徽章与 deepbt 都用 chip_adj>=0.4 / <=-0.4 判定，而 ÷4 重标度后
    加分上限只有 0.25 —— "贴成本"分组永远 n=0（死代码）。现在阈值来自 config。
    """
    if adj >= float(cfg.chip_tag_bonus):
        return "贴成本"
    if adj < 0:
        return "追高"
    return ""


def chip_adjust(d: dict, cfg: Config) -> float:
    """筹码位置对综合分的调整（净额 = 加分 − 惩罚），保留旧接口。"""
    bonus, pen = chip_parts(d, cfg)
    return bonus - pen


# ---------------- 信号合成与建议 ----------------

def quality_ok(d: dict, cfg: Config) -> bool:
    """基本面达标的统一判定：ROE 连续≥2 年 + 经营现金/净利 ≥ 门槛。
    供 chip_adjust 与 _badges 共用，避免两处阈值口径漂移。"""
    cr = d.get("cash_ratio")
    return (d.get("roe_n", 0) >= 2
            and cr is not None and not pd.isna(cr)
            and cr >= cfg.cashflow_min)


def _badges(d: dict, cfg: Config) -> tuple[list[str], str, bool]:
    """生成信号徽章 + 一个规则化建议标签。返回 (徽章, 建议, 是否硬雷区)。

    hard_risk 单独返回，供 _deep_one 存入信号列，让 apply_deep_adj 能对雷区股扣分。
    """
    b: list[str] = []
    hard_risk = False

    # 技术面
    if d.get("tech_ok"):
        ms = d["ma_state"]
        b.append("多头排列" if ms == "多头" else ("空头排列" if ms == "空头" else "均线纠缠"))
        dv = d.get("close_vs_ma20")
        if pd.notna(dv):
            b.append("回踩20日线" if 0 <= dv <= 0.05 else ("站上20日线" if dv > 0.05 else "跌破20日线"))
        b.append(d.get("vol_state") + f"({d.get('vol_ratio', float('nan')):.2f})")
    if d.get("chip_ok"):
        b.append(f"筹码{d.get('peak_state')}·获利盘{d.get('profit', 0):.0%}")
        b.append(f"价/成本线{d.get('close_vs_cost', float('nan')):+.0%}")
        c90 = d.get("conc90")
        if c90 is not None and c90 == c90:   # 非 None 且非 NaN
            b.append(("筹码集中✓" if c90 < cfg.chip_conc_tight else f"筹码{c90:.0%}"))
    # 结构形态买点
    if d.get("pattern_yearly"):
        b.append("回踩年线✓")
    if d.get("pattern_platform"):
        b.append("平台突破✓")

    # 基本面
    if d.get("fund_ok"):
        roe_n, roe_years = d.get("roe_n", 0), d.get("roe_years", 0)
        b.append(f"ROE≥{cfg.roe_min:.0f}%：{roe_n}/{roe_years}年")
        # ROE 稳定性徽章：≥3 个年报且变异系数 ≤ 阈值（只提示，不改分）
        cv = d.get("roe_cv")
        if roe_years >= 3 and cv is not None and cv == cv and cv <= cfg.roe_cv_max:
            b.append("ROE稳定✓")
        cr = d.get("cash_ratio")
        if pd.notna(cr):
            b.append("现金流" + ("✓" if cr >= cfg.cashflow_min else "✗" + f"({cr:.2f})"))
        g = d.get("gross_margin")
        if pd.notna(g):
            b.append(f"毛利{g:.0f}%")
        ny = d.get("np_yoy")
        if pd.notna(ny):
            b.append(("成长·净利" + f"+{ny:.0f}%") if ny > 30 else f"净利{ny:+.0f}%")

    # 雷区
    gw = d.get("goodwill_ratio")
    if pd.notna(gw):
        if gw > cfg.goodwill_max:
            b.append(f"商誉⚠({gw:.0%})"); hard_risk = True
        elif gw > 0:
            b.append(f"商誉{gw:.0%}")
    db = d.get("debt")
    if pd.notna(db) and db > cfg.debt_max:
        b.append(f"高负债⚠({db:.0f}%)")
    # 注意：cd_double 必须用 `is True` 判定——数据缺失时它是 NaN，而 bool(NaN)==True，
    # 用真值判断会把"存贷双高数据缺失"的银行/缺数票误判成硬雷区(系统性误杀低估值银行)。
    if d.get("cd_double") is True:
        b.append("存贷双高❌"); hard_risk = True
    ar = d.get("ar_ratio")
    if pd.notna(ar) and ar > 0.5:
        b.append(f"应收高⚠({ar:.0%})")
    pl = d.get("pledge")
    if pd.notna(pl):   # NaN/None 都视为缺数不判定（与 cd_double 同一教训：缺失≠0）
        if pl > cfg.pledge_max:
            b.append(f"质押高⚠({pl:.0%})"); hard_risk = True
        else:
            b.append(f"质押{pl:.0%}")

    # 建议
    qok = quality_ok(d, cfg)
    if hard_risk:
        rec = "回避·雷区"
    elif qok and not (pd.notna(db) and db > cfg.debt_max):
        # 结构形态买点命中 → 优先观察
        if (d.get("pattern_yearly") or d.get("pattern_platform")):
            rec = "优选·形态买点✓"
        elif d.get("ma_state") == "多头" and d.get("close_vs_ma20", 9) <= 0.05 and d.get("price_perc", 1) <= 0.9:
            rec = "优选·可分批观察"
        elif d.get("ma_state") == "多头":
            rec = "趋势向上·等回踩"
        else:
            rec = "质地好·等买点"
    else:
        rec = "一般·观望"
    return b, rec, hard_risk


def _deep_one(code: str, s, cfg: Config) -> dict | None:
    """对单只候选做完整深检，返回信号 dict；多次重试后仍失败返回 None（不中断整体）。

    每只内部做 5 次东财请求（K线/F10主营/F10负债/十大股东/质押）。东财瞬时抖动
    可能让某一两次失败，这里整只重试 cfg.deep_retry_per_stock 次再放弃，减少
    "并发下部分股票因一次抖动被跳过"。
    """
    import time
    last_exc: Exception | None = None
    for attempt in range(cfg.deep_retry_per_stock + 1):
        try:
            # K 线：腾讯 newfqkline 优先（含换手/成交额），东财 push2his 兜底
            k = fetch_kline_auto(code, (dt.date.today() - dt.timedelta(days=520)).strftime("%Y%m%d"),
                                 dt.date.today().strftime("%Y%m%d"))
            tech = technical(k)
            chip = chip_distribution(k)
            # 结构形态买点（回踩年线 / 平台突破）
            pat_yearly = pattern_yearly_pullback(k, cfg.pattern_yearly_days) if cfg.pattern_enable else False
            pat_platform = pattern_platform_breakout(k, cfg.pattern_platform_days,
                                             float(cfg.pattern_min_amount)) if cfg.pattern_enable else False
            fund = fundamental(code, cfg)
            pl = pledge_ratio(code) if fund.get("ok") else None
            fh = fund_holding(code, cfg)
            bz = buy_zone(k, chip)
            d = dict(tech)
            d["tech_ok"] = d.pop("ok", False)
            if chip.get("ok"):
                for kk, vv in chip.items():
                    if kk != "ok":
                        d[kk] = vv              # profit, cost_line, close_vs_cost, peak_state, chip_lo, chip_hi
            d["chip_ok"] = chip.get("ok", False)
            if fund.get("ok"):
                for kk, vv in fund.items():
                    if kk != "ok":
                        d[kk] = vv              # roe_n, roe_years, cash_ratio, gross_margin, debt, np_yoy, goodwill_ratio, ...
            d["fund_ok"] = fund.get("ok", False)
            d["pledge"] = pl
            d["fund_bonus"] = fh.get("bonus", 0.0) + fh.get("hkcc_bonus", 0.0)
            d["hkcc_change"] = fh.get("hkcc_change", 0.0)
            if fh.get("falling"):
                d["fund_state"] = "减持"
            elif fh.get("new"):
                d["fund_state"] = "新增"
            elif fh.get("rising"):
                d["fund_state"] = "增持"
            elif fh.get("hold"):
                d["fund_state"] = "持有"
            else:
                d["fund_state"] = "无"
            d["buy"], d["stop"] = bz.get("buy"), bz.get("stop")
            d["ma20"] = bz.get("ma20")
            d["cost_line"] = bz.get("cost_line")
            d["main_cost"] = bz.get("main_cost")
            d["code"], d["name"] = code, s.get("name")
            d["pattern_yearly"] = pat_yearly
            d["pattern_platform"] = pat_platform
            # 回踩年线/平台突破高度相关，同时命中偏少；加分封顶 1×，避免叠加高估。
            d["pattern_adj"] = float(cfg.pattern_bonus if (pat_yearly or pat_platform) else 0.0)
            d["chip_adj"] = chip_adjust(d, cfg)
            d["chip_tag"] = chip_tag(d["chip_adj"], cfg)
            badges, rec, hard_risk = _badges(d, cfg)
            d["hard_risk"] = hard_risk   # 供 apply_deep_adj 对硬雷区做排序惩罚(压出榜单)
            if fh.get("falling"):
                badges.insert(0, "大基金减持⚠")
            elif fh.get("new") or fh.get("rising"):
                badges.insert(0, "大基金增持✓")
            elif fh.get("hold"):
                badges.insert(0, "大基金持有")
            # 北向（香港中央结算）季度持股环比：单独一行徽章，与国内大基金分开看
            if fh.get("hkcc_change", 0.0) > float(cfg.hkcc_thresh):
                badges.insert(0, "北向增持✓")
            elif fh.get("hkcc_change", 0.0) < -float(cfg.hkcc_thresh):
                badges.insert(0, "北向减持⚠")
            if chip_tag(d["chip_adj"], cfg) == "贴成本":
                badges.append("贴近成本·主力浮盈小✓")
            elif d["chip_adj"] < 0:
                badges.append("追高·接盘风险⚠")
            d["badges"] = " | ".join(badges) if badges else "数据不足"
            d["rec"] = rec
            return d
        except Exception as e:
            last_exc = e
            if attempt < cfg.deep_retry_per_stock:
                time.sleep(1.0 + attempt)       # 退避后整只重试
    # 多次重试后仍失败：只跳这一只，不中断整体
    print(f"      深检 {code} 重试 {cfg.deep_retry_per_stock} 次仍失败"
          f"（{type(last_exc).__name__}: {last_exc}），跳过", file=sys.stderr)
    return None


def deep_check(candidates: pd.DataFrame, cfg: Config,
               deadline: float | None = 1200.0) -> pd.DataFrame:
    """对候选逐只做深度校验，返回含信号列与徽章的 DataFrame。

    并发：东财 K线/F10 是独立 HTTP 请求，线程安全，用 cfg.deep_concurrency 个线程
    并行逐只深检，单只内再带重试。相比原串行实现，同样熔断时间内能检完全部候选，
    让 fund_bonus / chip_adj 加成覆盖所有 Top（不再只有一半被深检、排名加成不一致）。

    deadline: 整体耗时熔断（秒）。东财 K线/F10 长期故障时到点即停，用已完成的返回。
    """
    import time
    from concurrent import futures as cf

    deadline = cfg.deep_deadline if deadline is None else deadline
    t0 = time.time()
    rows = []
    codes = [str(c).zfill(6) for c in candidates["code"].tolist()]
    names = {str(s["code"]).zfill(6): s.get("name") for _, s in candidates.iterrows()}

    ex = cf.ThreadPoolExecutor(max_workers=max(1, cfg.deep_concurrency))
    try:
        futs = {}
        # 逐只提交，未提交完的由熔断截止
        for c in codes:
            if deadline is not None and (time.time() - t0) > deadline:
                break
            futs[ex.submit(_deep_one, c, {"name": names.get(c)}, cfg)] = c
        for f in cf.as_completed(futs, timeout=None):
            try:
                d = f.result()
                if d is not None:
                    rows.append(d)
            except Exception:
                pass
            if deadline is not None and (time.time() - t0) > deadline:
                print(f"      深检已达 {deadline:.0f}s 整体熔断，完成 {len(rows)}/{len(codes)} 只，"
                      f"其余跳过…", file=sys.stderr)
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return pd.DataFrame(rows)


INCOME_COLS = ["deduct_np", "deduct_yoy", "deduct_ratio", "invest_income", "invest_ratio"]


def enrich_income(df: pd.DataFrame, cfg: Config, deadline: float | None = 150.0,
                  concurrency: int = 8) -> pd.DataFrame:
    """给已有 top/deep 表补扣非净利/投资收益口径（只抓利润表一次/只）。

    用途：复用旧库（_run_from_db）时 deep.csv 是旧代码产物、没有扣非列，
    而 AI 判断"利润是否主营来的"离不开它。并发+熔断，失败静默留 NaN（不阻塞 run）。
    返回新表（不原地改），缺列补 NaN。
    """
    import time
    from concurrent import futures as cf

    if df is None or df.empty:
        return df
    df = df.copy()
    for c in INCOME_COLS:
        if c not in df.columns:
            df[c] = np.nan
    codes = [str(c).zfill(6) for c in df["code"].tolist()]
    got: dict[str, dict] = {}

    def _one(code: str) -> tuple[str, dict]:
        inc = fetch_income(code, size=4)
        if inc.empty:
            return code, {}
        inc["_dt"] = pd.to_datetime(inc["REPORT_DATE"], errors="coerce")
        inc = inc.dropna(subset=["_dt"]).sort_values("_dt")
        i0 = inc.iloc[-1]
        pnp = i0.get("PARENT_NETPROFIT")
        dnp = i0.get("DEDUCT_PARENT_NETPROFIT")
        pnp_f = float(pnp) if pd.notna(pnp) else np.nan
        out: dict = {}
        if pd.notna(dnp):
            inv = i0.get("INVEST_INCOME")
            fv = i0.get("FAIRVALUE_CHANGE_INCOME")
            inv_f = float(inv) if pd.notna(inv) else 0.0
            fv_f = float(fv) if pd.notna(fv) else 0.0
            out["deduct_np"] = float(dnp)
            out["deduct_yoy"] = (float(i0["DEDUCT_PARENT_NETPROFIT_YOY"])
                                 if pd.notna(i0.get("DEDUCT_PARENT_NETPROFIT_YOY")) else np.nan)
            out["deduct_ratio"] = (float(dnp) / pnp_f
                                   if pnp_f == pnp_f and abs(pnp_f) > 1e-6 else np.nan)
            out["invest_income"] = float(inv) if pd.notna(inv) else np.nan
            out["invest_ratio"] = ((inv_f + fv_f) / pnp_f
                                   if pnp_f == pnp_f and abs(pnp_f) > 1e-6 else np.nan)
        return code, out

    t0 = time.time()
    ex = cf.ThreadPoolExecutor(max_workers=max(1, concurrency))
    try:
        futs = {}
        for c in codes:
            if deadline is not None and (time.time() - t0) > deadline:
                break
            futs[ex.submit(_one, c)] = c
        for f in cf.as_completed(futs, timeout=None):
            try:
                c, v = f.result()
                if v:
                    got[c] = v
            except Exception:
                pass
            if deadline is not None and (time.time() - t0) > deadline:
                print(f"[income] 已达 {deadline:.0f}s 熔断，扣非口径覆盖 {len(got)}/{len(codes)} 只",
                      file=sys.stderr)
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    for k, v in got.items():
        m = df["code"].astype(str).str.zfill(6) == k
        for c2 in INCOME_COLS:
            if c2 in v:
                df.loc[m, c2] = v[c2]
    print(f"[income] 扣非/投资收益口径覆盖 {len(got)}/{len(codes)} 只")
    return df
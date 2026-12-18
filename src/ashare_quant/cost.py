"""交易成本模型（P2-9，2026-12）：真实费用分档 + 平方根冲击 + 容量估算。

为什么废弃固定的 bt_cost_per_side=15bp/边：
  A股真实费用（交易所/券商公示口径，2026-12 核对；佣金按用户券商 万1）——
    佣金     万1/边（**最低 5 元/笔**：单笔 <5 万时按 5 元计；50 只持仓需 ≥250 万才摆脱）
    过户费   成交额 0.001%/边（沪深双向）
    经手费   成交额 0.00341%/边
    印花税   成交额 0.05%，**仅卖出**（2023-08-28 减半后维持）
  → 纯费用往返 ≈ 10.9bp。旧的 15bp/边 = 30bp 往返：对小资金高估约 3.6 倍，
    对大资金（>5000万）又严重低估（真实冲击成本远大于费用）。

两个必须建进去的细节：
  1) **最低佣金 5 元/笔**：10 万资金分 50 只 = 每只 2000 元 → 佣金 5 元 = 25bp/边，
     往返 50bp 起。小资金 + 宽持仓的成本结构是"最低佣金主导"，不是滑点主导。
  2) **冲击成本 ≠ 常数**：平方根律 impact = k · σ_daily · sqrt(交易额 / 20日均额)。
     10 万资金参与度 0.02% 时冲击可忽略；2 亿资金参与度 3% 时冲击主导。

容量口径：单票交易额 ≤ 20 日均额 × bt_adv_cap（默认 10%）→
  容量 = adv_cap · min_i(amt20_i / w_i)。这是"不会把自己做成对手盘"的资金上限。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

# 单票默认日内波动率（年化 35% ≈ 日 2.2%）：回测里没有逐票 K 线时用，仅影响二阶项
DEFAULT_SIGMA_DAILY = 0.022


def _fee_bp(notional: float, cfg: Config) -> float:
    """单边纯费用（bp）：佣金(含最低 5 元) + 过户费 + 经手费。"""
    comm_rate = float(getattr(cfg, "bt_commission_bp", 1.0)) / 1e4
    min_comm = float(getattr(cfg, "bt_min_commission", 5.0))
    if notional <= 0:
        return float("nan")
    comm = max(notional * comm_rate, min_comm)
    return (comm / notional * 1e4
            + float(getattr(cfg, "bt_transfer_bp", 0.1))
            + float(getattr(cfg, "bt_handling_bp", 0.34)))


def side_cost_bp(notional: float, amt20: float | None, sigma_daily: float | None,
                 cfg: Config, sell: bool = False) -> float:
    """单票单边成本（bp）= 费用 + k·σ·sqrt(参与度) [+ 印花税(仅卖出)]。

    notional ≤ 0 或 amt20 缺失 → 只算费用，冲击按 0（缺失时不要凭空加成本）。
    """
    fee = _fee_bp(notional, cfg)
    if fee != fee:
        return float("nan")
    k = float(getattr(cfg, "bt_impact_k", 1.0))
    sig = sigma_daily if (sigma_daily and sigma_daily == sigma_daily and sigma_daily > 0) \
        else DEFAULT_SIGMA_DAILY
    imp = 0.0
    if amt20 and amt20 == amt20 and amt20 > 0 and notional > 0 and k > 0:
        part = min(1.0, notional / float(amt20))
        imp = k * sig * np.sqrt(part) * 1e4
    return fee + imp + (float(getattr(cfg, "bt_stamp_bp", 5.0)) if sell else 0.0)


def round_trip_bp(notional: float, amt20: float | None, sigma_daily: float | None,
                  cfg: Config) -> float:
    """单票往返成本（bp）= 买 + 卖。"""
    return (side_cost_bp(notional, amt20, sigma_daily, cfg, sell=False)
            + side_cost_bp(notional, amt20, sigma_daily, cfg, sell=True))


def _sigma_map(top: pd.DataFrame, sigma: dict | None, cfg: Config | None = None) -> pd.Series:
    """逐票日波动率：sigma 传的是**年化**波动率（vol_map），这里除以 √252 转日频。"""
    codes = top["code"].astype(str).str.zfill(6) if "code" in top.columns \
        else pd.Series(top.index.astype(str), index=top.index)
    if sigma:
        ann = float(getattr(cfg, "vol_annualize", 252.0) or 252.0)
        s = pd.to_numeric(codes.map(lambda c: sigma.get(c, np.nan)), errors="coerce")
        s = s / np.sqrt(ann)
        return s.fillna(DEFAULT_SIGMA_DAILY)
    return pd.Series(DEFAULT_SIGMA_DAILY, index=top.index, dtype=float)


def portfolio_cost(top: pd.DataFrame, cfg: Config, aum: float | None = None,
                   sigma: dict | None = None) -> dict:
    """组合往返成本 + 容量（按当前权重的加权口径）。

    top: 需含 code / weight；amt20 列存在则用逐票 20 日均额，缺失按参与度 0 处理。
    sigma: {code: 年化波动率}（cli/pull 侧 vol_map），缺失用 DEFAULT_SIGMA_DAILY。
    返回 {aum, mode, rt_bp, rt_frac, fee_rt_bp, impact_rt_bp, notional,
          per_name(Series bp), capacity_10adv, capacity_20adv, notes}
    """
    aum = float(getattr(cfg, "bt_aum", 1e5) if aum is None else aum)
    mode = str(getattr(cfg, "bt_cost_mode", "tiered") or "tiered").lower()
    w = pd.to_numeric(top.get("weight"), errors="coerce") if "weight" in top.columns \
        else pd.Series(1.0 / max(1, len(top)), index=top.index)
    w = w.fillna(0.0)
    wsum = float(w.sum())
    if wsum > 1.0 + 1e-9:            # 权重不归一时按比例缩放（现金部分不交易）
        w = w / wsum
    amt = pd.to_numeric(top["amt20"], errors="coerce") if "amt20" in top.columns \
        else pd.Series(np.nan, index=top.index)
    sig = _sigma_map(top, sigma, cfg)
    notional = aum * w

    if mode == "fixed":
        c = float(getattr(cfg, "bt_cost_per_side", 0.0015))
        return {"aum": aum, "mode": "fixed", "rt_bp": 2 * c * 1e4, "rt_frac": 2 * c,
                "fee_rt_bp": 2 * c * 1e4, "impact_rt_bp": 0.0, "notional": float(notional.sum()),
                "per_name": pd.Series(2 * c * 1e4, index=top.index, dtype=float),
                "capacity_10adv": float("nan"), "capacity_20adv": float("nan"),
                "notes": ["固定成本口径（BT_COST_MODE=fixed）"]}

    rt = np.array([round_trip_bp(n, a, s, cfg) for n, a, s in zip(notional, amt, sig)],
                  dtype=float)
    fee_rt = np.array([2 * _fee_bp(n, cfg) + float(getattr(cfg, "bt_stamp_bp", 5.0))
                       for n in notional], dtype=float)
    ok = np.isfinite(rt)
    rt_frac = float(np.nansum(w.to_numpy()[ok] * rt[ok]) / max(1e-9, float(w.to_numpy()[ok].sum())))
    notes = []
    # 最低佣金占比：小资金被 5 元/笔吃掉多少（这才是小资金的真实摩擦）
    min_comm = float(getattr(cfg, "bt_min_commission", 5.0))
    comm_rate = float(getattr(cfg, "bt_commission_bp", 1.0)) / 1e4
    tiny = notional[(notional > 0) & (notional * comm_rate < min_comm)]
    if len(tiny):
        floor_px = min_comm / comm_rate           # 单笔金额低于此值 → 佣金按最低 5 元
        n_names = max(1, int(len(top)))
        notes.append(
            f"{len(tiny)}/{len(top)} 只的单笔金额 < {floor_px / 1e4:.2f}万（最低佣金门槛），"
            f"佣金按 {min_comm:.0f} 元/笔计 = 单边 "
            f"{min_comm / max(1e-9, float(notional.median())) * 1e4:.0f}bp；"
            f"要摆脱门槛需总资金 ≥ {floor_px * n_names / 1e4:.0f}万（{n_names} 只），"
            f"或减少持仓数 / 用免五券商")
    cap10 = cap20 = float("nan")
    if amt.notna().any():
        ratio = amt / w.replace(0, np.nan)
        cap10 = float(0.10 * ratio.min())
        cap20 = float(0.20 * ratio.min())
    return {
        "aum": aum, "mode": "tiered",
        "rt_bp": float(np.nanmedian(rt)), "rt_frac": rt_frac / 1e4,
        "fee_rt_bp": float(np.nanmedian(fee_rt)),
        "impact_rt_bp": float(np.nanmedian(rt - fee_rt)),
        "notional": float(notional.sum()),
        "per_name": pd.Series(rt, index=top.index, dtype=float),
        "capacity_10adv": cap10, "capacity_20adv": cap20,
        "notes": notes,
    }


def aum_ladder(top: pd.DataFrame, cfg: Config, sigma: dict | None = None,
               excess_mean: float | None = None,
               cost_mult: float = 1.0) -> list[dict]:
    """资金量阶梯：同一批持仓在不同 AUM 下的往返成本（bp）与扣成本后超额。

    excess_mean = 未扣成本的组合日均超额（回测主周期），给了就顺带算 net。
    cost_mult  = 成本摊销系数（本期换手比例）：与主表 excess_net 同口径，
                 否则阶梯表会比主表多扣 2 倍，读者会以为两处数字打架。
    """
    levels = getattr(cfg, "bt_aum_levels", (1e5, 1e6, 5e6, 2e7)) or ()
    mult = float(cost_mult) if (cost_mult == cost_mult and cost_mult >= 0) else 1.0
    out = []
    for aum in levels:
        c = portfolio_cost(top, cfg, aum=aum, sigma=sigma)
        row = {"aum": float(aum), "rt_bp": c["rt_bp"], "fee_rt_bp": c["fee_rt_bp"],
               "impact_rt_bp": c["impact_rt_bp"], "rt_frac": c["rt_frac"],
               "cost_mult": mult}
        if excess_mean is not None and excess_mean == excess_mean:
            row["excess_net"] = float(excess_mean) - c["rt_frac"] * mult
        out.append(row)
    return out


def fee_desc(cfg: Config | None = None) -> str:
    """费用口径文案（报告/网页用）：跟 config 走，别在报告里硬编码费率。

    改 BT_COMMISSION_BP / BT_MIN_COMMISSION 后文案自动同步（每次改费率都要改
    config 默认值 + 报告文案，两处漂移过一次：佣金已改万1、文案还写万2.5）。
    """
    cfg = cfg or Config()
    comm = float(getattr(cfg, "bt_commission_bp", 1.0))
    comm_s = f"{comm:g}"
    floor = float(getattr(cfg, "bt_min_commission", 5.0))
    floor_s = f"含最低{floor:g}元" if floor > 0 else "免最低"
    return f"佣金万{comm_s}{floor_s}+过户+经手+印花税"


def cost_bp_for_horizon(top: pd.DataFrame, cfg: Config, sigma: dict | None = None) -> float:
    """回测里按天扣的往返成本（bp）：ene 组合权重加权，供 excess_net 使用。"""
    c = portfolio_cost(top, cfg, sigma=sigma)
    return float(c["rt_bp"])

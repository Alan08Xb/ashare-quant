"""命令行入口。

用法：
  python -m ashare_quant run            # 抓数据→清洗→打分→深度校验→报告
  python -m ashare_quant top            # 只打印今日 Top 表格
  python -m ashare_quant history        # 列出已积累的历史天数
  python -m ashare_quant backtest       # 只跑自我检验回测
  python -m ashare_quant ai             # 对已有 latest.json 重新生成 AI 解读
  python -m ashare_quant nav --code 600519   # 单只股票近一年净值（参考）
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

from .ai import ai_interpret, save_json_field, write_ai_report
from .backtest import run_backtest
from .config import Config
from .core import apply_deep_adj, deep_archive_frame, deep_with_retry
from . import dailydb
from . import pull
from . import benchmark
from .deep import deep_check, enrich_income
from .deep_bs import deep_check_from_baostock
from .factors import (add_momentum_columns, annualized_vol, attribution_block,
                      compute_factors, factor_targets, variance_attribution,
                      weight_fingerprint)
from .feishu import push_latest
from .fetch import (fetch_kline, fetch_kline_close, fetch_market_snapshot,
                    fetch_pool_kline_stats)
from . import history
from .history import list_available_days, load_deep_history, load_history
from .report import cmp_line, write_reports
from .staticdb import load_static, merge_aux, merge_static, save_static
from .universe import clean_universe, industry_stats, listing_days


def _run(print_top_only: bool = False) -> pd.DataFrame:
    cfg = Config()
    day = dt.date.today().strftime("%Y%m%d")

    # ===== 当日数据仓库优先 =====
    # 东财拉取任务(NAS)已在 10:00 落库当日东财数据 → 100% 从库拉取，纯本地、零网络、秒级。
    # 库不新鲜(拉取失败/非交易日) → 先给东财第二次机会（保险重拉），仍失败走降级路径。
    if dailydb.is_fresh(cfg, day):
        print(f"[run] 当日数据仓库已更新（data/dailydb/{day}/），100% 从静态库拉取…")
        return _run_from_db(day, cfg, print_top_only)

    # 复用当日已成功的旧快照（2026-12-10 修）：manifest success 但超出新鲜窗口
    # （NAS 10:00 落库，下午/傍晚 dispatch 必然超 1h）时，旧逻辑会在云端重拉东财——
    # 机房 IP 被东财 502/连接重置，白跑 70 分钟再降级到新浪+baostock（K 线覆盖 9%，
    # 动量/低波因子实质熄火）。当日已落库的东财快照即使旧几小时，也远好于降级结果。
    m_day = dailydb.load_manifest(cfg, day)
    if m_day and m_day.get("status") == "success" \
            and dailydb.is_full_source(m_day.get("source")):
        print(f"[run] 当日库更新于 {m_day.get('updated_at')}（非新鲜窗口），"
              f"直接复用当日东财快照，不在云端重拉（东财对机房 IP 不友好）…",
              file=sys.stderr)
        return _run_from_db(day, cfg, print_top_only)

    # 保险重拉（2026-12）：收到 dispatch 但当日东财数据没落库（NAS 拉取失败/监控补触发），
    # 在 Actions 上再拉一次东财。NAS 失败不一定等于东财挂了——可能只是 NAS 侧网络/临时
    # 风暴，Actions 另一条链路常能成功。成功 → 100% 东财数据（最理想，按现流程从库渲染）；
    # 失败 → 原降级路径（新浪+baostock）。fast 模式快照重试 1×45s、深检重试 1×60s：
    # 东财对机房 IP 屏蔽时 ~2 分钟判死，不白等 NAS 的 25 分钟重试预算。
    if not print_top_only:
        print("[run] 当日东财数据未收到，尝试在 Actions 上重新拉取一次东财（保险）…")
        try:
            rc = pull.pull(cfg, fast=True)
            if rc == 0:
                print("[run] ✅ 重新拉取东财成功，按现流程从库渲染（东财数据优先）…")
                return _run_from_db(day, cfg, print_top_only)
            print("[run] 重新拉取东财未成功，按现流程走降级路径（新浪+baostock）…",
                  file=sys.stderr)
        except Exception as e:
            print(f"[run] !! 重新拉取东财异常（{type(e).__name__}: {e}），"
                  f"按现流程走降级路径…", file=sys.stderr)

    print(f"[1/6] 抓取全市场快照（{dt.datetime.now().strftime('%H:%M:%S')}）...")
    snap, source = fetch_market_snapshot(cfg.market_fs(), cfg.snapshot_fields())
    if snap.empty:
        print("!! 未取到数据，可能非交易日或接口异常。", file=sys.stderr)
        sys.exit(2)

    # 数据质量日报（P3-11）：在**清洗前**的原始快照上做（清洗后停牌/亏损恒为 0）。
    qdiag: dict = {}
    if getattr(cfg, "quality_enabled", True):
        try:
            from . import quality
            qdiag = quality.diagnose(cfg, snap, day)
            quality.record(cfg, day, qdiag)
            print(f"      {quality.summary_line(qdiag)}")
            for w in (qdiag.get("warns") or []):
                print(f"      !! 数据质量：{w}", file=sys.stderr)
        except Exception as e:
            print(f"      !! 数据质量检查失败（{type(e).__name__}: {e}），跳过", file=sys.stderr)

    # ---- 静态基本面库：东财通时全市场落盘；东财挂(新浪源)时回填慢变因子 ----
    # 行业/ROE/毛利率/净利/上市日 是季度级慢变数据。东财通时把全市场这些列存盘，
    # 东财故障日(新浪源)读回补全，让 quality 因子与 industry_bonus 在降级路径照样
    # 生效，避免退化成"低 PB 银行/高速刷屏"。static 为空=东财不通且静态库也冷启动。
    static: dict = {}
    if dailydb.is_full_source(source):
        try:
            if save_static(snap, cfg):
                print(f"      已更新静态基本面库（{dt.date.today().isoformat()}）",
                      file=sys.stderr)
        except Exception as e:
            print(f"      !! 静态库写入失败（{type(e).__name__}: {e}），忽略",
                  file=sys.stderr)
    else:
        static = load_static(cfg)
        if static:
            snap = merge_static(snap, static)
            print(f"      已从静态库回填慢变因子（{len(static)} 只：行业/ROE/毛利/净利/上市日）",
                  file=sys.stderr)
        else:
            print("      新浪源且静态库为空（首次冷启动？），走两段式 baostock 补齐降级路径",
                  file=sys.stderr)

    # 盘前/休市保护：A股 09:30 前快照的“最新价 f2”字段多为空("-")，会导致清洗后 0 只，
    # 误以为是选股失败。此时明确提示等待开盘，而不是静默产出空结果。
    prices = pd.to_numeric(snap["price"], errors="coerce")
    if prices.notna().sum() == 0:
        print(f"!! 快照 {len(snap)} 只的实时价全为空（现在可能在北京时间 09:30 开盘前，"
              f"或已休市）。请等到开盘后（约 09:35 起）再运行。", file=sys.stderr)
        sys.exit(2)

    print(f"[2/6] 清洗股票池（原始 {len(snap)} 只）...")
    uni = clean_universe(snap, cfg)
    print(f"      {industry_stats(uni)}")
    if uni.empty:
        # 盘前/休市/接口异常都会导致清洗后 0 只：若静默继续，会把空结果提交成报告，
        # 覆盖昨天的好数据。直接报错退出，让 CI 失败，避免污染历史。
        print("!! 清洗后股票池为 0 只。可能原因：当前在北京时间 09:30 开盘前/已休市 "
              "(实时价或成交额字段为空)，或数据接口异常。请开盘后再跑。", file=sys.stderr)
        sys.exit(2)

    print("[2.5/6] 抓历史 K 线（波动率/动量/换手数据源，可熔断）...")
    beg = (dt.date.today() - dt.timedelta(days=cfg.kline_lookback_days)).strftime("%Y%m%d")
    end = dt.date.today().strftime("%Y%m%d")
    # 一次抓取同时拿收盘价（波动率/12-1 动量）与 20 日换手均值（流动性因子）——
    # 旧实现两次抓 K 线请求数翻倍、两套 deadline 各自熔断，还易出现"波动率全覆盖
    # 但换手只一半"。K 线部分覆盖时缺失因子自动归 0（中性），可正常出榜。
    kinfo: dict = {}
    stats = fetch_pool_kline_stats(uni["code"].astype(str).tolist(), beg, end,
                                   cfg.vol_concurrency, cfg.vol_kline_deadline,
                                   window=cfg.liquidity_window,
                                   call_deadline=getattr(cfg, "kline_call_deadline", 8.0),
                                   bs_budget=getattr(cfg, "kline_bs_budget", 300.0),
                                   use_fallback=getattr(cfg, "kline_fallback", True),
                                   info=kinfo)
    closes = {c: v["close"] for c, v in stats.items()}
    vol_map = {c: annualized_vol(s, cfg.vol_days, cfg.vol_annualize) for c, s in closes.items()}
    print(f"      波动率覆盖 {len(vol_map)}/{len(uni)} 只")

    # P1 动量结构：用已抓 K 线补算中期动量列（与 pull 主链路共用 add_momentum_columns，
    # 保证主/降级口径一致）。A股 ≤1 个月强反转、3-12 月动量有效，单期 60 日动量夹在
    # 中间有效性偏弱。补 ret_120(中长期窗口)与 ret_20(近月)两列，_raw_momentum 取
    # "ret_120 − w·ret_20"剔除近月反转，某只算不出 ret_120 时逐只回退 ret_60。
    uni = add_momentum_columns(uni, closes, cfg)
    uni["turnover20"] = uni["code"].astype(str).str.zfill(6).map(
        lambda c: stats.get(c, {}).get("turnover20"))
    uni["turnover5"] = uni["code"].astype(str).str.zfill(6).map(
        lambda c: stats.get(c, {}).get("turnover5"))
    uni["absr20"] = uni["code"].astype(str).str.zfill(6).map(
        lambda c: stats.get(c, {}).get("absr20"))
    uni["amt20"] = uni["code"].astype(str).str.zfill(6).map(
        lambda c: stats.get(c, {}).get("amt20"))
    cov_turn = int(pd.to_numeric(uni["turnover20"], errors="coerce").notna().sum())
    print(f"      换手率20日均值覆盖 {cov_turn}/{len(uni)} 只")
    try:
        from . import quality as _q
        _q.record_kline(cfg, day, cov_turn / max(1, len(uni)))
    except Exception:
        pass

    # 资金面/筹码面慢变列（只读静态库，零网络）：报告期/股东户数/两融变化。
    try:
        from . import flows
        aux = flows.load_aux_cached(cfg)
        if any(aux.values()):
            uni = merge_aux(uni, aux)
            print(f"      已回填辅助因子（报告期 {len(aux.get('report_dates') or {})} / "
                  f"股东户数 {len(aux.get('holders') or {})} / "
                  f"两融变化 {len(aux.get('margin_chg20') or {})} 只）", file=sys.stderr)
    except Exception as e:
        print(f"      !! 辅助因子回填失败（{type(e).__name__}: {e}），跳过", file=sys.stderr)

    # P0 回测数据源：PIT 财务面板 + 基准指数（缓存；失败沿用旧库，不阻塞出榜）。
    # 只在东财可用时刷：Actions 机房 IP 对东财 F10/push2his 不友好，降级路径上
    # 硬刷会白耗 7 分钟（最后仍是空），所以 source=sina 时直接用旧缓存/回退。
    from . import benchmark
    from . import pit as pit_mod
    if dailydb.is_full_source(source):
        for _name, _fn in (("PIT 财务面板", lambda: pit_mod.refresh(cfg)),
                           ("基准指数", lambda: benchmark.refresh(cfg))):
            try:
                _fn()
            except Exception as e:
                print(f"      !! {_name}刷新失败（{type(e).__name__}: {e}），沿用旧库",
                      file=sys.stderr)
    else:
        print("      跳过 PIT/基准刷新（非东财源）：回测沿用本地缓存，缺失则回退旧口径",
              file=sys.stderr)

    # 新浪源若已回填静态库(行业/ROE/毛利/净利/上市日)，quality 与 industry_bonus 已生效，
    # 走和东财一样的单遍打分，不再两段式(那段只为补缺失基本面)。仅当新浪源且静态库也为空
    # (首次冷启动，只能靠 baostock 补)才走两段式，并加绝对质量门槛防低价垃圾股刷屏。
    use_two_stage = (source == "sina" and not static)
    if use_two_stage:
        # ===== 新浪快照降级 + 静态库冷启动：两段式筛选 =====
        # 第一段：新浪只有估值/流动性字段（质量/成长/行业缺列自动归 0）→ 粗筛 top coarse_top
        print(f"[3a/6] 粗筛（仅估值/流动性因子）→ top {cfg.coarse_top} ...")
        first_pass = compute_factors(uni, cfg, vol_map)          # 全市场因子表（回测归档用）
        coarse = first_pass.nlargest(cfg.coarse_top, "score").copy()

        # 第二段：baostock 补齐粗筛池的质量/成长，K线补 60 日动量，再精筛出 top_n
        print(f"[3b/6] baostock 补齐 {len(coarse)} 只基本面（质量/成长/动量）...")
        fund = None
        try:
            from .baostock_src import enrich as bs_enrich
            fund = bs_enrich([str(c).zfill(6) for c in coarse["code"]], fill_ret60=False)
            fund.index = fund.index.astype(str)
            for col in ("roe", "gross_margin", "np_yoy", "net_profit"):
                if col in fund.columns:
                    coarse[col] = coarse["code"].astype(str).map(fund[col])
            # 动量：优先用已抓的 K 线收盘算 60 日涨幅（免额外请求）
            def _ret60(c: str) -> float:
                s = closes.get(str(c).zfill(6))
                if s is None or len(s) < 2:
                    return float("nan")
                base = s.iloc[-61] if len(s) >= 61 else s.iloc[0]
                if not base or base != base or base <= 0:   # 防 0/NaN 收盘 → 除零崩整段补齐
                    return float("nan")
                return float((s.iloc[-1] / base - 1) * 100)
            coarse["ret_60"] = coarse["code"].astype(str).map(_ret60)
            # 动量兜底：东财 K线覆盖不足时（closes 缺失）用 baostock 补 60 日涨幅，
            # 避免降级路径动量因子整体失效、分数结构残缺。单只 0.2s，仅补缺失的。
            missing = coarse["code"].astype(str)[coarse["ret_60"].isna()].tolist()
            if missing:
                # baostock socket 长连接非线程安全，必须串行（并发会乱码/卡死）。
                from .baostock_src import fetch_ret60 as bs_ret60
                import time as _t
                cov0 = coarse["ret_60"].notna().sum()
                _t0 = _t.time()
                _budget = 120.0   # 动量兜底整体熔断：baostock 抽风时不磨太久，用已补到的继续
                added = 0
                for c in missing:
                    if (_t.time() - _t0) > _budget:
                        print(f"      动量兜底达 {_budget:.0f}s 熔断，补 {added} 只后停止…",
                              file=sys.stderr)
                        break
                    v = bs_ret60(str(c).zfill(6))
                    if pd.notna(v):
                        hit = coarse.index[coarse["code"].astype(str) == c]
                        if len(hit) > 0:
                            coarse.loc[hit[0], "ret_60"] = v
                            added += 1
                print(f"      动量兜底: 东财K线覆盖 {cov0}/{len(coarse)}, "
                      f"baostock 补 {added} 只", file=sys.stderr)
            # 次新复核：新浪无上市日，用 baostock 上市日回填后排除不足 N 天的。
            # 注意 baostock 的 ipoDate 是 "2001-08-27"（带横线）——不能 to_numeric 后整数
            # 相减：横线日期全变 NaN → 次新过滤静默失效；且整数相减跨月/跨年虚增天数
            # （20261205-20261128=77 天），与 universe.py 修过的 days_listed 同款坑。
            # 复用 universe.listing_days：统一按真实自然日差过滤，兼容两种日期格式。
            if "ipo_date" in fund.columns:
                coarse["ipo_date"] = coarse["code"].astype(str).map(fund["ipo_date"])
                days = listing_days(coarse["ipo_date"])
                coarse = coarse[days.isna() | (days >= cfg.min_listing_days)]
        except Exception as e:
            print(f"      !! baostock 补齐失败（{type(e).__name__}: {e}），"
                  f"退化为仅估值/流动性因子", file=sys.stderr)
            fund = None
        if fund is not None:
            _cov = lambda c: f"{c} {int(fund[c].notna().sum())}/{len(fund)}" if c in fund.columns else f"{c} 缺列"
            print(f"      baostock 补齐: {_cov('roe')} | {_cov('np_yoy')} | "
                  f"ret_60 {int(coarse['ret_60'].notna().sum())}/{len(coarse)}")
        # 冷启动质量门槛：两段式只能用 baostock 补 ROE/净利，粗筛池偏小(100只)、z-score
        # 横截面窄，易被"低 PB 稳定股(银行/高速)"主导。加绝对门槛把 ROE<阈值 或 净利同比
        # <阈值 的低价垃圾股直接剔掉(缺失值不拦，避免误杀 baostock 没补到的)。
        _mask = pd.Series(True, index=coarse.index)
        if "roe" in coarse.columns:
            _roe = pd.to_numeric(coarse["roe"], errors="coerce")
            _mask &= (_roe.isna() | (_roe >= cfg.degraded_roe_min))
        if "np_yoy" in coarse.columns:
            _npy = pd.to_numeric(coarse["np_yoy"], errors="coerce")
            _mask &= (_npy.isna() | (_npy >= cfg.degraded_np_yoy_min))
        _before = len(coarse)
        coarse = coarse[_mask]
        if len(coarse) < _before:
            print(f"      降级质量门槛: {_before} → {len(coarse)} 只 "
                  f"(ROE≥{cfg.degraded_roe_min:.0f}%或缺失 & 净利同比≥{cfg.degraded_np_yoy_min:.0f}%或缺失)",
                  file=sys.stderr)
        print("[3c/6] 二次精筛（质量/成长/动量因子已生效）...")
        scored = compute_factors(coarse, cfg, vol_map)
    else:
        print("[3/6] 计算因子并打分...")
        first_pass = compute_factors(uni, cfg, vol_map)
        scored = first_pass

    # P1 去相关诊断：打印全市场四因子两两相关，暴露隐性重复计分(不改分，只提示)。
    if cfg.print_factor_corr:
        try:
            from .factors import factor_corr
            fc = factor_corr(first_pass)
            if not fc.empty:
                print("\n因子两两相关（全市场 | 去相关诊断，仅提示不干预）：", file=sys.stderr)
                print(fc.round(2).to_string(), file=sys.stderr)
        except Exception as e:
            print(f"      !! 因子相关性诊断失败（{type(e).__name__}: {e}）", file=sys.stderr)
        # 实测方差归因：校验"权重=目标方差占比"是否真落地（相关性≠0 时与 target 有偏差）
        try:
            va = variance_attribution(first_pass, cfg)
            if va:
                tgt = {k: f"{v*100:.0f}%" for k, v in factor_targets(cfg).items()}
                print(f"  目标方差占比 {tgt}", file=sys.stderr)
                print(f"  实测方差占比 { {k: f'{v*100:.0f}%' for k, v in va.items()} }", file=sys.stderr)
        except Exception as e:
            print(f"      !! 方差归因失败（{type(e).__name__}: {e}）", file=sys.stderr)

    cand = scored.sort_values("rank").head(max(cfg.top_n, cfg.deep_top))
    top = cand.head(cfg.top_n)

    if print_top_only:
        _print_top(top)
        return top

    print(f"[4/6] 深度校验 Top {cfg.deep_top}（基本面/技术面/雷区/大基金）...")
    cand_top = cand.head(cfg.deep_top)
    deep = deep_with_retry(cand_top, cfg)
    # 深检覆盖门禁（2026-12-19，与 pull 主链路同口径）：< deep_min_ratio×deep_top → baostock
    # 逐只补缺；仍 < deep_min_cov → 标 degraded、不入 paper 台账。旧实现只判 deep.empty，
    # 12-15 深检只完成 9/100 却照常出榜入账。
    have_codes = set(deep["code"].astype(str)) if not deep.empty else set()
    need_df = cand_top[~cand_top["code"].astype(str).isin(have_codes)]
    if len(need_df) and (deep.empty or len(deep) < cfg.deep_min_ratio * cfg.deep_top):
        print(f"      深检只完成 {len(have_codes)}/{cfg.deep_top}，用 baostock 补缺 {len(need_df)} 只…")
        extra = deep_check_from_baostock(need_df, cfg)
        if not extra.empty:
            deep = pd.concat([deep, extra], ignore_index=True) if not deep.empty else extra
    deep_deg = len(deep) < cfg.deep_min_cov * cfg.deep_top
    print(f"      深度校验完成（{len(deep)} 只）")
    if deep_deg:
        print(f"      !! 深检覆盖 {len(deep)}/{cfg.deep_top} < {cfg.deep_min_cov:.0%}："
              f"当日标 degraded，榜单不入 paper 台账", file=sys.stderr)

    # 深度加成 + 行业加成：合入精调分 score_adj，重新排名后再取 Top N。
    # score 保留为纯因子分（价值/质量/动量/低波动），归档回测口径一致、可归因；
    # score_adj = 纯因子分 + 行业政策加成(f_industry) + 基金/筹码/形态深检加成。
    top, deep_disp = apply_deep_adj(cand, deep, cfg)

    # 归档（三类产物）：全市场一阶段因子表（回测口径，第一遍全市场因子表而非二次精筛
    # 小表）+ 深检信号（带 score/score_adj/rank，deepbt 用）+ 全市场收盘价面板
    # （**清洗前** raw snap，回测前向收益从面板取、修幸存者偏差）。
    # wfp=权重指纹：权重变更后回测样本可按指纹分段，不同体系的 score 不混算。
    wfp = weight_fingerprint(cfg)
    hp = history.save_all(cfg, day, first_pass, deep_archive_frame(cand, deep), snap, wfp)
    print(f"[5/6] 回测 + 归档（{len(hp)} 个历史文件，wfp={wfp}）...")
    bt = run_backtest(cfg, sigma=vol_map)
    # paper 台账：先结算到期批次，再入账当日榜单（degraded 榜单不入账，避免污染样本外记录）
    from . import paper, provenance
    paper_stats: dict = {}
    prov: dict = {}
    try:
        prov = provenance.provenance_block(cfg, first_pass, top)
        if dailydb.is_full_source(source) and not deep_deg:
            n_set = paper.settle(cfg, day)
            paper.record_day(cfg, day, top, wfp=wfp,
                             code_sha=(prov.get("env") or {}).get("code_sha", ""),
                             input_hash=prov.get("input_hash", ""),
                             output_hash=prov.get("output_hash", ""),
                             kline_cov=round(cov_turn / max(1, len(uni)), 3))
        else:
            n_set = paper.settle(cfg, day)
            print("      台账：降级榜单不入账（只结算历史批次）", file=sys.stderr)
        if n_set:
            print(f"      台账：结算 {n_set} 条到期记录")
        paper_stats = paper.write_stats(cfg)
        print(f"      {paper.summary_line(paper_stats)}")
    except Exception as e:
        print(f"      !! paper 台账失败（{type(e).__name__}: {e}），跳过", file=sys.stderr)
    meta = {
        "source": source,                 # 当日数据源：eastmoney=字段齐全 / sina=baostock 二次筛选补齐
        "universe": industry_stats(uni, len(first_pass)),
        "universe_rows": int(len(snap)),
        "clean_rows": int(len(uni)),
        "scored_rows": int(len(first_pass)),
        "w_value": cfg.w_value, "w_quality": cfg.w_quality,
        "w_momentum": cfg.w_momentum, "w_lowvol": cfg.w_lowvol,
        "w_liquidity": cfg.w_liquidity,
        "w_lowrisk": (cfg.w_lowvol + cfg.w_liquidity) if cfg.merge_lowrisk else None,
        "merge_lowrisk": cfg.merge_lowrisk,
        "size_neutral": cfg.size_neutral, "topn": cfg.top_n,
        "industry_cap": cfg.industry_cap_ratio,
        "max_weight": cfg.max_weight,
        "benchmark": cfg.benchmark,
        "benchmark_label": benchmark.benchmark_label(cfg),
        "vol_days": cfg.vol_days, "fund_bonus_new": cfg.fund_bonus_new,
        "w_margin": cfg.w_margin, "w_holder": cfg.w_holder,
        "exclude_industry": ",".join(cfg.exclude_industry_kw),
        "wfp": wfp,
        "pit": (bt or {}).get("pit"),
        # 数据降级提示：东财接口故障时 source=sina 且关键字段缺失，分数不具可比性
        "degraded": bool(not dailydb.is_full_source(source) or deep_deg),
    }
    # 标定纪律 + 数据完整度（与 pull 主链路同口径，报告头可读）
    try:
        meta.update(attribution_block(first_pass, cfg))
    except Exception:
        pass
    meta["kline_coverage"] = round(cov_turn / max(1, len(uni)), 3)
    if kinfo:
        meta["kline"] = {"by_source": kinfo.get("by_source"),
                         "covered": kinfo.get("covered"), "total": kinfo.get("total"),
                         "elapsed_s": kinfo.get("elapsed_s")}
    if qdiag:
        meta["data_quality"] = {"verdict": qdiag.get("verdict"),
                                 "warns": qdiag.get("warns") or [],
                                 "metrics": qdiag.get("metrics") or {}}
    if paper_stats:
        meta["paper"] = paper_stats
    if prov:
        meta["provenance"] = prov
    try:
        rd = pd.to_datetime(uni.get("report_date"), errors="coerce").dropna()
        if len(rd):
            latest = rd.max()
            meta["report_period"] = f"{latest.year}Q{(latest.month - 1) // 3 + 1}"
            meta["report_date"] = latest.strftime("%Y-%m-%d")
        nd = pd.to_datetime(uni.get("notice_date"), errors="coerce").dropna()
        if len(nd):
            meta["notice_date_max"] = nd.max().strftime("%Y-%m-%d")
    except Exception:
        pass
    ai_text = ""
    if cfg.ai_api_key:
        print("[6/6] AI 解读...")
        deep_disp = _ensure_income(deep_disp, cfg)
        ai_text = ai_interpret(cfg, top.to_dict(orient="records"),
                               deep_disp.to_dict(orient="records") if not deep_disp.empty else [], meta)
        if ai_text:
            write_ai_report(cfg, ai_text)
    paths = write_reports(top, meta, bt, cfg, deep_disp, ai_text)
    print("      报告已写入：")
    for k, p in paths.items():
        print(f"        {k:5s}  {p}")
    _print_backtest(bt, cfg)
    _print_top(top)
    return top


def _ensure_income(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """扣非/投资收益口径缺失时补抓一次（旧库产物/baostock 降级路径），失败静默不影响出榜。

    AI 判断"利润是不是主营来的"依赖它；缺失时事实包显示 —，判断层会自行声明数据不足。
    """
    if df is None or df.empty:
        return df
    try:
        if "deduct_ratio" in df.columns and pd.to_numeric(
                df["deduct_ratio"], errors="coerce").notna().any():
            return df
        return enrich_income(df, cfg, deadline=90.0)
    except Exception as e:
        print(f"[income] 补抓扣非口径失败（不影响出榜）：{e}", file=sys.stderr)
        return df


def _run_from_db(day: str, cfg: Config, print_top_only: bool) -> pd.DataFrame:
    """当日数据仓库已更新 → 100% 从库拉取，纯本地渲染（零网络、秒级）。"""
    data = dailydb.load_day(cfg, day)
    top, deep, meta, bt = data["top"], data["deep"], data["meta"], data["backtest"]
    # 数据快照时间（manifest）→ 报告头展示：盘中每次跑榜是"几点第几版"
    m = dailydb.load_manifest(cfg, day)
    if m.get("updated_at"):
        meta["data_time"] = m["updated_at"]
    # 非新鲜窗口内复用：报告红条明示快照落库时刻，避免把上午 10:00 的价当盘中最新价
    try:
        if not dailydb.is_fresh(cfg, day):
            meta["stale_db"] = True
    except Exception:
        pass
    # 模型版本守卫：库权重指纹 ≠ 当前代码 = NAS 跑的是旧版，榜单与新模型不可比。
    # 2026-12-09 事故根因：NAS 停在 12-07 旧代码（meta 权重 1.0/1.5/1.0/0.5），
    # 主链路"从库渲染"整榜都是旧模型产物。这里至少大声警告，不再静默。
    try:
        cur_wfp = weight_fingerprint(cfg)
        if meta.get("wfp") and meta.get("wfp") != cur_wfp:
            print(f"!! 库权重指纹 {meta.get('wfp')} ≠ 当前代码 {cur_wfp}："
                  f"data/dailydb 是旧版代码产物，榜单与 HEAD 模型不可比，"
                  f"请升级 NAS 部署（git pull + 重装 venv）", file=sys.stderr)
        elif not meta.get("wfp"):
            print("!! 库 meta 无权重指纹（wfp）＝ NAS 跑的是 2026-12-08 前的旧代码，"
                  "榜单分数与新模型不可比，请升级 NAS 部署", file=sys.stderr)
    except Exception:
        pass
    # 库产物代码版本门禁（P1-4）：库里的 provenance.env.code_sha ≠ 当前代码 → 报告红条写明。
    # 为什么：_run_from_db 直接渲染库里的 backtest.json，不重算——旧库会让新指标（成本/净值/
    # 对照基准）静默缺失，读者却以为看的是 HEAD 的结果（2026-12-11 实测：库是 06:35 产物、
    # 无 provenance，网页仍显示中证全指、无成本/净值）。
    snap_db = dailydb.load_snapshot(cfg, day)
    if snap_db is not None and not snap_db.empty:
        # 旧库 meta 只有两层池子字符串；补可交易行数（P1-5），报告头才能写三层。
        meta.setdefault("scored_rows", int(len(snap_db)))
    try:
        from . import provenance as prov_mod
        cur_sha = prov_mod.code_sha()
        cur_src = prov_mod.src_hash()
        lib_env = ((meta.get("provenance") or {}).get("env") or {})
        msg = prov_mod.lib_stale_reason(lib_env, cur_sha, cur_src)
        if msg:
            meta["lib_stale"] = msg
    except Exception:
        pass
    # 旧版 NAS 库 meta 缺新字段（12-10 前产物无 report_period/var_attr/kline_coverage）：
    # 用当日快照 + 静态库离线补齐，让报告头/方差归因/覆盖红条在复用旧库时同样生效。
    # 纯本地计算（秒级），不碰网络。
    if not meta.get("var_attr") or not meta.get("report_period"):
        try:
            from . import flows
            snap = dailydb.load_snapshot(cfg, day)
            if snap is not None and not snap.empty:
                s2 = merge_aux(snap, flows.load_aux_cached(cfg))
                if "turnover20" in s2.columns:
                    meta["kline_coverage"] = round(
                        float(s2["turnover20"].notna().mean()), 3)
                try:
                    meta.update(attribution_block(s2, cfg))
                except Exception:
                    pass
                rd = pd.to_datetime(s2.get("report_date"), errors="coerce").dropna()
                if len(rd):
                    latest = rd.max()
                    meta["report_period"] = f"{latest.year}Q{(latest.month - 1) // 3 + 1}"
                    meta["report_date"] = latest.strftime("%Y-%m-%d")
                nd = pd.to_datetime(s2.get("notice_date"), errors="coerce").dropna()
                if len(nd):
                    meta["notice_date_max"] = nd.max().strftime("%Y-%m-%d")
        except Exception:
            pass
    if top.empty:
        print("!! 数据仓库 manifest=success 但 top 为空（落盘不完整），无法出报告。",
              file=sys.stderr)
        return pd.DataFrame()
    if print_top_only:
        _print_top(top)
        return top
    # 深检兜底：库快照新鲜但深检为空（拉取时东财+baostock 深检都失败）→ 按规格补深检。
    # Actions 东财被屏蔽，直接 baostock（快）；补到则用库 snapshot 重建 cand 重排。
    if deep.empty:
        print("[run] 库深检为空（拉取时失败），用 baostock 补深检…")
        snap = snap_db
        if not snap.empty:
            cand = snap.sort_values("rank").head(max(cfg.top_n, cfg.deep_top))
            deep = deep_check_from_baostock(cand.head(cfg.deep_top), cfg)
            if not deep.empty:
                top, deep = apply_deep_adj(cand, deep, cfg)
    # AI 解读（可选）：从库里的 top/deep 重新生成，不重跑抓数
    ai_text = ""
    if cfg.ai_api_key:
        print("[run] AI 解读（读库数据）...")
        deep = _ensure_income(deep, cfg)
        ai_text = ai_interpret(cfg, top.to_dict(orient="records"),
                               deep.to_dict(orient="records") if not deep.empty else [], meta)
        if ai_text:
            write_ai_report(cfg, ai_text)
    # 台账（云端侧）：结算到期批次 + 当日榜单补入账（NAS 已入账则自动跳过，幂等）
    try:
        from . import paper, provenance
        n_set = paper.settle(cfg, day)
        if not meta.get("degraded"):
            paper.record_day(cfg, day, top, wfp=meta.get("wfp", ""))
        else:
            print("      台账：降级榜单不入账（只结算历史批次）", file=sys.stderr)
        if n_set:
            print(f"      台账：结算 {n_set} 条到期记录")
        meta["paper"] = paper.write_stats(cfg)
        if not meta.get("provenance"):
            # 传当日快照：归档要能自证「这份榜单来自哪份 snapshot」（P1-4，input_hash）。
            meta["provenance"] = provenance.provenance_block(cfg, snap_db, top)
        print(f"      {paper.summary_line(meta['paper'])}")
    except Exception as e:
        print(f"      !! paper 台账失败（{type(e).__name__}: {e}），跳过", file=sys.stderr)
    paths = write_reports(top, meta, bt, cfg, deep, ai_text)
    print("      报告已写入：")
    for k, p in paths.items():
        print(f"        {k:5s}  {p}")
    _print_backtest(bt, cfg)
    _print_top(top)
    return top


def _deep_backtest(cfg: Config) -> None:
    """对已积累的深检信号(deep_*.csv)回测：验证"结构形态/筹码集中/追高/形态买点"的历史命中率。

    用历史快照(含price)给每个深检信号算后 20/60 日的区间收益，分组看：
      形态命中(yearly/platform) vs 未命中；
      筹码高度集中(conc90<阈值) vs 未集中；
      追高风险(chip_adj<=-0.4) vs 贴成本(chip_adj>=0.4)。
    这是把"深检规则"本身变成可回测的信号，而非只信规则的主观直觉。
    """
    deep = load_deep_history(cfg)
    if deep.empty:
        print("尚未积累任何深检信号（deep_*.csv），每日 run 会自动存档。", file=sys.stderr)
        return
    snap = load_history(cfg)
    if snap.empty:
        print("无历史快照，无法计算后续收益。", file=sys.stderr)
        return
    snap = snap[["date", "code", "price"]].copy()
    # 用"该 code 的完整快照序列"对齐后 N 个交易日收益，而不是稀疏的深检记录序列。
    # 深检只覆盖 Top50，同一 code 在 deep 序列里隔几天才出现一次，shift(-N) 会跨更多自然日；
    # 改按全市场快照逐 code 排日序，取第 N 个交易日后的收盘，口径与主回测一致。
    snap = snap.sort_values(["code", "date"])
    snap["fwd20_price"] = snap.groupby("code")["price"].shift(-20)
    snap["fwd60_price"] = snap.groupby("code")["price"].shift(-60)
    deep = deep.merge(snap[["date", "code", "price", "fwd20_price", "fwd60_price"]],
                      on=["date", "code"], how="left")
    deep["fwd_20"] = deep["fwd20_price"] / deep["price"] - 1.0
    deep["fwd_60"] = deep["fwd60_price"] / deep["price"] - 1.0
    fwd = "fwd_20"

    def _stat(cond):
        s = deep.loc[cond, fwd]
        return (len(s), s.mean(), (s > 0).mean()) if len(s) else (0, np.nan, np.nan)

    print(f"深检规则回测（{fwd}日区间，样本=信号命中组）：")
    print(f"  累计 {deep['date'].nunique()} 个交易日，{len(deep)} 条深检记录\n")

    def _line(name, cond):
        n, mean, hit = _stat(cond)
        if n:
            print(f"  {name:<22s}  n={n:3d}  平均{fwd}日 {mean:+.1%}  胜率 {hit:.0%}")

    def _col_bool(name):
        """历史 deep_*.csv 里取布尔列；旧快照缺列 → 全 False（不崩）。"""
        if name in deep.columns:
            return deep[name].fillna(False).astype(bool)
        return pd.Series(False, index=deep.index)

    def _col_num(name, default=0.0):
        if name in deep.columns:
            return pd.to_numeric(deep[name], errors="coerce")
        return pd.Series(default, index=deep.index)

    def _col_str(name, default=""):
        if name in deep.columns:
            return deep[name].fillna(default).astype(str)
        return pd.Series(default, index=deep.index)

    py, pp = _col_bool("pattern_yearly"), _col_bool("pattern_platform")
    ca, c90 = _col_num("chip_adj"), _col_num("conc90", np.nan)
    ct = _col_str("chip_tag")

    _line("全量深检基线", deep[fwd].notna())
    _line("  形态命中(回踩/平台)", py | pp)
    _line("  回踩年线", py)
    _line("  平台突破", pp)
    _line("  筹码集中(conc90<0.15)", (c90 < 0.15).fillna(False))
    # 贴成本/追高用 chip_tag 打标分组（2026-12 修：旧实现用 chip_adj>=0.4 判定，
    # 而 ÷4 重标度后加分上限 0.25，"贴成本"组永远 n=0，是死代码）
    _line("  贴成本(筹码加分)", ct == "贴成本")
    _line("  追高风险(筹码)", ct == "追高")
    rcv = _col_num("roe_cv", np.nan)
    _line(f"  ROE稳定(roe_cv<{cfg.roe_cv_max})", (rcv < cfg.roe_cv_max).fillna(False))

    # 精调分排序有效性（P1 修复）：score_adj 是否比纯因子分 score 对后 20 日收益更有预测力。
    # 需要 deep_<day>.csv 带 score/score_adj 列（2026-12 后存档才有；旧快照自动跳过）。
    if {"score", "score_adj"}.issubset(deep.columns):
        sub = deep.dropna(subset=["score", "score_adj", fwd])
        if len(sub) >= 30:
            ic_adj = sub["score_adj"].corr(sub[fwd], method="spearman")
            ic_pure = sub["score"].corr(sub[fwd], method="spearman")
            rho = sub["score"].corr(sub["score_adj"], method="spearman")
            print(f"\n精调分 vs 纯因子分（Top 深检样本 n={len(sub)}）：")
            print(f"  score_adj RankIC {ic_adj:+.3f} vs score RankIC {ic_pure:+.3f}"
                  f" | 两者秩相关 {rho:+.2f}")
            print("  （score_adj IC 明显更高 → 深检加成在改善排序；更低 → 加成在帮倒忙）")
        else:
            print(f"\n精调分排序检验样本不足（n={len(sub)}<30），继续积累 deep_*.csv 后生效。")
    print("\n提示：样本量小(n<20)时胜率不稳定；持续 run 会逐步积累有效统计。")


def _print_backtest(bt: dict, cfg: Config) -> None:
    """打印回测摘要（含策略健康度闸门 + 实测方差归因）。"""
    if not bt.get("ok"):
        return
    hz = bt.get("horizons", {})
    print(f"自我检验（{bt['days']} 交易日 · 主周期 {bt['main_horizon']}日 · "
          f"成本 {bt.get('cost_per_side', 0):.2%}/边 · 权重指纹 {bt.get('wfp')}）：")
    for n in sorted(hz, key=int):
        p = hz[n]
        net = p.get("spread_net_mean")
        net_s = f" | 扣成本后 {net:+.2%}" if net is not None and net == net else ""
        print(f"  {n:>2}日 组合超额 {p.get('excess_mean', float('nan')):+.2%} "
              f"(vs {bt.get('benchmark_label') or benchmark.benchmark_label(cfg)}) "
              f"| 分组差 {p['spread_mean']:+.2%}{net_s} "
              f"| RankIC {p['ic_mean']:+.3f} | ICIR(非重叠) {p.get('icir_nonoverlap', float('nan')):+.2f} "
              f"(t={p.get('t_stat', float('nan')):+.2f}) | 多头占优 {p['hit_rate']:.0%} "
              f"| 换手 {p.get('turnover', float('nan')):.0%} | 样本 {p['valid_days']}天")
    cmp_txt = cmp_line({}, bt)
    if cmp_txt:
        print(f"  对照（同一组合只换基准，主周期 {bt.get('main_horizon')}日）：{cmp_txt}")
    # 成本与容量（P2-9）：真实费用 + 平方根冲击，按配置资金量算往返成本
    c = bt.get("cost") or {}
    if c:
        cap = c.get("capacity_10adv")
        cap_s = f" | 容量(10%ADV) {cap / 1e8:.2f}亿" if isinstance(cap, (int, float)) and cap == cap else ""
        print(f"  成本（{c.get('mode')} · 资金 {c.get('aum', 0) / 1e4:.0f}万）：往返 {c.get('rt_bp', float('nan')):.1f}bp "
              f"= 费用 {c.get('fee_rt_bp', float('nan')):.1f}bp + 冲击 {c.get('impact_rt_bp', float('nan')):.1f}bp{cap_s}")
    # 净值曲线（P2-10）：20 日重叠持仓
    nav = (bt.get("nav") or {}).get("stats") or {}
    if nav and nav.get("port_net"):
        p2 = nav["port_net"]
        b = nav.get("bench") or {}
        print(f"  净值（{nav.get('days')} 个交易日 {nav.get('start')}~{nav.get('end')}，"
              f"单批持 {(bt.get('nav') or {}).get('horizon')} 日）："
              f"组合 {p2['total']:+.2%}（扣成本）/ 基准 {b.get('total', float('nan')):+.2%} "
              f"| 最大回撤 {p2['max_dd']:+.1%} vs 基准 {b.get('max_dd', float('nan')):+.1%}")
    # 单因子 IC 分解：识别帮倒忙的因子
    pf = bt.get("per_factor_ic") or {}
    if pf:
        print("单因子 RankIC（主周期，ICIR 非重叠采样）：")
        for f, m in pf.items():
            if str(bt["main_horizon"]) in m:
                d = m[str(bt["main_horizon"])]
                print(f"  {f:12s} IC {d['ic_mean']:+.3f} | ICIR {d['icir']:+.2f} "
                      f"| n={d.get('n_nonoverlap', d['days'])}")
    # 策略健康度闸门：方向存疑时红字警告
    h = bt.get("health") or {}
    print(f"健康度：{h.get('status', '?')} —— {h.get('reason', '')}")


def _print_top(top: pd.DataFrame) -> None:
    print("\n=== Top 组合（精调分 0-100 = 纯因子分 + 行业/基金/筹码/形态加成） ===")
    cols = [c for c in ["rank", "code", "name", "industry", "price", "pct",
                        "roe", "np_yoy", "pe", "pb", "floatcap",
                        "score_adj_pct", "score_pct"] if c in top.columns]
    disp = top[cols].copy()
    disp["floatcap"] = pd.to_numeric(disp["floatcap"], errors="coerce") / 1e8
    disp = disp.round({"floatcap": 0, "roe": 1, "pe": 1, "pb": 2,
                       "score_adj_pct": 1, "score_pct": 1, "pct": 2})
    print(disp.to_string(index=False))


def _nav(code: str) -> None:
    end = dt.date.today()
    beg = end - dt.timedelta(days=365)
    k = fetch_kline(code, beg.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
    if k.empty:
        print(f"未取到 {code} 的 K 线。", file=sys.stderr)
        sys.exit(2)
    nav = k[["date", "close"]].copy()
    nav["close"] = nav["close"] / nav["close"].iloc[0]
    print(nav.tail(260).to_string(index=False))


def _ai_rerun(cfg: Config) -> None:
    """用已有的 latest.json（top + deep）重新生成 AI 解读，不重跑抓数。"""
    if not cfg.ai_api_key:
        print("未配置 AI_API_KEY。设置环境变量 AI_API_KEY（可选 AI_BASE_URL/AI_MODEL）后重试。",
              file=sys.stderr)
        sys.exit(3)
    path = "reports/latest.json"
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("未找到 reports/latest.json，请先运行 python -m ashare_quant run。", file=sys.stderr)
        sys.exit(3)
    top = data.get("top", [])
    deep = data.get("deep", [])
    meta = data.get("meta", {})
    if not top:
        print("latest.json 里没有 top 数据。", file=sys.stderr)
        sys.exit(3)
    print(f"正在生成 AI 解读（{len(top)} 只）...")
    text = ai_interpret(cfg, top, deep, meta)
    print("AI 解读完成，写入 reports/ai.md 并更新 latest.json")
    write_ai_report(cfg, text)
    save_json_field(cfg, text)


def main() -> None:
    p = argparse.ArgumentParser(prog="ashare-quant", description="A股多因子选股")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="完整运行")
    sp_pull = sub.add_parser("pull", help="东财拉取任务(NAS 10:00)：抓东财落库 data/dailydb")
    sp_pull.add_argument("--day", default=None, help="指定落库日期 YYYYMMDD（默认今天；补历史日用）")
    sub.add_parser("top", help="只打印今日Top")
    sub.add_parser("history", help="列出历史天数")
    sub.add_parser("backtest", help="只跑自我检验")
    sub.add_parser("deepbt", help="回测深检规则(筹码/形态/买点)历史命中率")
    sub.add_parser("paper", help="结算 paper 台账并打印样本外成绩")
    sub.add_parser("ai", help="对已有 latest.json 重新生成 AI 解读")
    sub.add_parser("feishu", help="把已有 latest.json 结果推送到飞书机器人")
    sp = sub.add_parser("nav", help="单股近一年净值")
    sp.add_argument("code")
    args = p.parse_args()

    cfg = Config()
    if args.cmd == "run":
        _run(print_top_only=False)
    elif args.cmd == "pull":
        sys.exit(pull.pull(cfg, day=getattr(args, "day", None)))
    elif args.cmd == "top":
        _run(print_top_only=True)
    elif args.cmd == "ai":
        _ai_rerun(cfg)
    elif args.cmd == "feishu":
        sys.exit(push_latest(cfg))
    elif args.cmd == "history":
        days = list_available_days(cfg)
        print(f"已积累 {len(days)} 个交易日的快照：{', '.join(days[-10:]) if days else '无'}")
    elif args.cmd == "backtest":
        bt = run_backtest(cfg)
        if bt.get("ok"):
            _print_backtest(bt, cfg)
        else:
            print(f"历史不足（{bt.get('days',0)} 天），继续每日运行即可积累。")
    elif args.cmd == "deepbt":
        _deep_backtest(cfg)
    elif args.cmd == "paper":
        from . import paper
        n = paper.settle(cfg)
        s = paper.write_stats(cfg)
        print(f"结算新增 {n} 条；{paper.summary_line(s)}")
        print(f"入账 {int(s.get('recorded_days') or 0)} 批 / 已结算 "
              f"{int(s.get('settled_days') or 0)} 批 / 待结算 {int(s.get('pending') or 0)} 批"
              f" / 下一结算日 {s.get('next_settle') or '—'}")
    elif args.cmd == "nav":
        _nav(args.code)


if __name__ == "__main__":
    main()
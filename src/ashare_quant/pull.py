"""东财拉取任务：在 NAS（本地 IP，东财不封）每日 10:00 交易日运行。

把"脆弱的东财抓取 + 深检"从分析流程里剥离成独立任务：
  1. 东财快照（429/5xx 时停 pull_retry_interval 秒重试，最多 pull_retry_times 次：默认 4×200s）→ 清洗 → 打分
  2. 归档全市场一阶段因子表到本地 history（回测口径与积累，在 NAS 侧）
  3. 定 Top → 东财深检（K线/F10/股东）→ 精调分 score_adj 重新排名
  4. 全量落盘 data/dailydb/<date>/（快照/top/deep/meta/backtest/manifest=success）
  5. git push + 触发分析任务 dispatch（由外层 NAS cron 负责）

拉取失败(东财持续 429/502) → manifest 标 failed，分析任务自动降级新浪+baostock。
本任务绝不主动回退新浪——降级是分析任务的职责，保证职责单一、路径可预测。
"""

from __future__ import annotations

import datetime as dt
import os
import sys

import pandas as pd

from . import dailydb
from .backtest import run_backtest
from .config import Config
from .factors import (add_momentum_columns, annualized_vol, attribution_block,
                      compute_factors, weight_fingerprint)
from .fetch import (Push2RateLimitError, fetch_pool_kline_stats, fetch_snapshot,
                    fetch_snapshot_composite)
from . import history
from . import staticdb
from . import benchmark
from . import pit
from .staticdb import save_static
from .universe import clean_universe, industry_stats
from . import core


def _retryable(exc: BaseException) -> bool:
    """东财拉取是否可重试：429/5xx 或网络抖动都算（都是瞬时故障）。"""
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None):
        code = resp.status_code
        if code == 429 or 500 <= code <= 599:
            return True
        return False          # 其它 4xx（如字段错/参数错）是永久错误，不重试
    # 无 HTTP 响应（连接中断/超时/JSON 解析）→ 网络瞬时故障，可重试
    return True


def _mark_failed_unless_success(cfg, day, source="eastmoney") -> None:
    """拉取失败时把当日标记 failed，但若当日已有 success 快照则保留，不降级。
    防止定时任务成功落库后，一次手动补跑在坏网络窗口失败反而把好数据降级。"""
    m = dailydb.load_manifest(cfg, day)
    if m and m.get("status") == "success":
        print(f"[pull] 今日已有 success 快照，保留 {day} 不降级为 failed",
              file=sys.stderr)
        return
    dailydb.mark_status(cfg, day, "failed", source, {}, "")


def _eastmoney_snapshot(cfg: Config, retry_times: int | None = None,
                        retry_interval: int | None = None) -> pd.DataFrame:
    """东财全市场快照，带 429/5xx 重试（interval×times 兜底）。失败抛最后异常。

    retry_times/retry_interval 可覆盖 cfg——Actions 保险重拉（fast）用快速参数
    （1×45s），东财对机房 IP 屏蔽时 ~2 分钟判死，不白等 NAS 的 25 分钟预算。
    """
    import time
    rt = cfg.pull_retry_times if retry_times is None else retry_times
    iv = cfg.pull_retry_interval if retry_interval is None else retry_interval
    for attempt in range(rt + 1):
        try:
            snap = fetch_snapshot(cfg.market_fs(), cfg.snapshot_fields())
            if snap.empty:
                raise RuntimeError("东财快照为空（可能非交易日或接口异常）")
            return snap
        except Push2RateLimitError:
            raise   # 限流不是抖动：立刻停手（重试只会延长封禁），由 pull() 判失败/冷却
        except Exception as e:
            if not _retryable(e):
                raise                     # 永久错误（参数/字段错等）：立即失败，不重试
            if attempt >= rt:
                raise
            # 429/5xx（东财主动限流）：等 interval 秒，别连续打；
            # 无 HTTP 响应的连接重置是本地网络的瞬时抖动，换镜像快试即可，
            # 没必要干等 5 分钟（那样 5 次重试全落在同一个坏窗口里）。
            has_resp = getattr(e, "response", None) is not None
            wait = iv if has_resp else min(iv, 45)
            print(f"      !! 东财快照第 {attempt+1} 次失败（{type(e).__name__}: {e}），"
                  f"等 {wait}s 重试…", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _snapshot_with_fallback(cfg: Config, day: str, fast: bool = False):
    """当日全市场快照：主源 = 腾讯行情 + 东财 datacenter 拼装（0 次 push2）；失败回退东财 clist。

    2026-12-28 起 NAS 家宽出口被东财 push2 IP 级限流（clist 一页都拿不到），拼装源
    全程不碰 push2。SNAPSHOT_SRC=eastmoney 可强制回旧 clist 路径（对比/回滚用）。
    返回 (snap, source, info)：source=eastmoney_mix（拼装，字段齐全）或 eastmoney（clist）。
    异常原样上抛，由 pull() 判失败并 mark failed。
    """
    import os
    prefer = (os.environ.get("SNAPSHOT_SRC") or getattr(cfg, "snapshot_src", "tencent")
              or "tencent").strip().lower()
    if prefer != "eastmoney":
        try:
            try:
                pit.refresh(cfg)      # 拼装快照的财务列来自 PIT 面板：先刷（20h 缓存，通常秒回）
            except Exception as e:
                print(f"      !! PIT 面板刷新失败（{type(e).__name__}: {e}），沿用旧库",
                      file=sys.stderr)
            snap = fetch_snapshot_composite(cfg, day, fast=fast)
            if snap is not None and not snap.empty:
                return snap, "eastmoney_mix", {
                    "src": "tencent+emdc",
                    "quotes": "tencent qt.gtimg.cn（批量实时行情）",
                    "industry": "emdc RPT_VALUEANALYSIS_DET（T-1 板块名，与 clist f100 一致）",
                    "fundamentals": "pit fin_hist（RPT_LICO_FN_CPD + RPT_DMSK_FN_BALANCE）",
                    "ipo_date": "emdc RPT_F10_ORG_BASICINFO（近 400 天新股）",
                }
        except Exception as e:
            print(f"[pull] !! 拼装快照失败（{type(e).__name__}: {e}），回退东财 clist…",
                  file=sys.stderr)
    snap = _eastmoney_snapshot(cfg, retry_times=(1 if fast else None),
                               retry_interval=(45 if fast else None))
    return snap, "eastmoney", {"src": "eastmoney clist"}


def _ret60_from_closes(closes: dict, n: int = 60) -> dict:
    """K 线收盘序列 → 60 交易日涨跌幅%（拼装快照没有 clist f24，用 K 线补）。"""
    out: dict = {}
    for c, s in (closes or {}).items():
        try:
            v = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
            if len(v) > n:
                out[str(c).zfill(6)] = float((v.iloc[-1] / v.iloc[-1 - n] - 1.0) * 100.0)
        except Exception:
            continue
    return out


def pull(cfg: Config | None = None, *, fast: bool = False,
         day: str | None = None) -> int:
    """东财拉取任务主入口。返回退出码：0=成功落库；2=拉取失败(分析侧将降级)。

    day=YYYYMMDD 可指定落库日期（默认今天；补历史日/周末复跑用，`--day`）。
    fast=True：保险重拉模式——GitHub Actions 收到 dispatch 但当日东财数据未落库时，
    在 Actions 上给东财第二次机会。快照重试收紧为 1×45s、深检重试收紧为 1×60s，
    东财不通快速判死（~2 分钟）走降级；成功则完整拉取落库，分析侧 100% 用东财。
    """
    import time
    cfg = cfg or Config()
    day = day or dt.date.today().strftime("%Y%m%d")
    try:
        asof = dt.datetime.strptime(day, "%Y%m%d").date()
    except ValueError:
        print(f"[pull] !! --day 格式错误：{day}（要 YYYYMMDD）", file=sys.stderr)
        return 2
    t0 = time.time()
    print(f"[pull] 东财拉取任务开始（{day}）…")

    # 1) 快照：主源 = 腾讯行情 + 东财 datacenter 拼装（0 次 push2）；失败回退东财 clist
    source = "eastmoney_mix"
    snap_info: dict = {}
    try:
        snap, source, snap_info = _snapshot_with_fallback(cfg, day, fast)
    except Push2RateLimitError as e:
        print(f"[pull] !! 东财限流（IP 级反爬），已立刻停手不再重试：{e} "
              f"今日数据仓库标记 failed，等外层冷却（5/30 分钟）后再试；"
              f"分析任务将降级新浪+baostock。", file=sys.stderr)
        _mark_failed_unless_success(cfg, day, source)
        return 2
    except Exception as e:
        print(f"[pull] !! 快照失败（拼装源与东财 clist 均失败：{type(e).__name__}: {e}）。"
              f"今日数据仓库标记 failed，等外层冷却（5/30 分钟）后再试。", file=sys.stderr)
        _mark_failed_unless_success(cfg, day, source)
        return 2
    print(f"[pull] 快照源：{source}（{snap_info.get('src', '')}）· {len(snap)} 只")

    # 2) 静态基本面库：东财通时全市场落盘慢变列（行业/ROE/毛利/净利/上市日）
    try:
        if save_static(snap, cfg):
            print(f"      已更新静态基本面库（{dt.date.today().isoformat()}）", file=sys.stderr)
    except Exception as e:
        print(f"      !! 静态库写入失败（{type(e).__name__}: {e}），忽略", file=sys.stderr)

    # 3) 盘前/休市保护
    prices = pd.to_numeric(snap["price"], errors="coerce")
    if prices.notna().sum() == 0:
        print(f"[pull] !! 快照 {len(snap)} 只实时价全空（现在可能在北京时间 10:00 开盘前或已休市）。"
              f"标记 failed，分析侧降级。", file=sys.stderr)
        _mark_failed_unless_success(cfg, day, source)
        return 2

    # 3.5) 数据质量日报（P3-11）：必须在 clean_universe **之前**跑原始快照——
    # 清洗会整行剔掉停牌/亏损/低成交额，清洗后的池子查不出上游口径变化。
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

    # 4) 清洗 + 波动率
    uni = clean_universe(snap, cfg)
    print(f"[pull] 清洗：{industry_stats(uni)}")
    if uni.empty:
        print("[pull] !! 清洗后 0 只，标记 failed（分析侧降级）。", file=sys.stderr)
        _mark_failed_unless_success(cfg, day, source)
        return 2
    beg = (asof - dt.timedelta(days=cfg.kline_lookback_days)).strftime("%Y%m%d")
    end = day
    # 一次抓 K 线同时拿收盘价(波动率/动量)与 20 日换手均值(流动性因子)——旧实现两次抓取
    # 让全市场请求数翻倍、两套 deadline 各自熔断，还会出现"波动率全覆盖但换手只一半"。
    kinfo: dict = {}
    # 流通股本（估值表 FREE_SHARES_A，拼装源带；东财源也有 f21 但无股数字段）→ 新浪 K 线算换手用
    shares_map: dict = {}
    if "float_shares" in snap.columns:
        fs = pd.to_numeric(snap["float_shares"], errors="coerce")
        shares_map = {str(c).zfill(6): float(v) for c, v in zip(snap["code"], fs)
                      if pd.notna(v) and float(v) > 0}
    stats = fetch_pool_kline_stats(uni["code"].astype(str).tolist(), beg, end,
                                   cfg.vol_concurrency, cfg.vol_kline_deadline,
                                   window=cfg.liquidity_window,
                                   call_deadline=getattr(cfg, "kline_call_deadline", 8.0),
                                   bs_budget=getattr(cfg, "kline_bs_budget", 300.0),
                                   use_fallback=getattr(cfg, "kline_fallback", True),
                                   info=kinfo, shares=shares_map)
    closes = {c: v["close"] for c, v in stats.items()}
    # ret_60：拼装快照没有 clist f24 → 用刚抓的 K 线收盘序列算 60 交易日涨跌幅补上
    r60 = _ret60_from_closes(closes)
    if r60:
        codes6 = uni["code"].astype(str).str.zfill(6)
        if "ret_60" in uni.columns:
            uni["ret_60"] = pd.to_numeric(uni["ret_60"], errors="coerce").fillna(codes6.map(r60))
        else:
            uni["ret_60"] = codes6.map(r60)
    vol_map = {c: annualized_vol(s, cfg.vol_days, cfg.vol_annualize) for c, s in closes.items()}
    print(f"      波动率覆盖 {len(vol_map)}/{len(uni)} 只")

    # P1 动量结构：用已抓 K 线补 ret_120/ret_20，动量 = ret_120 − w·ret_20（12-1 式）。
    # 与 cli 共用同一实现，保证主/降级口径一致。
    uni = add_momentum_columns(uni, closes, cfg)

    # 流动性因子：20 日换手均值（同上一次抓取的 K 线），缺失回退当日换手。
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

    # 5) 打分（全市场一阶段因子表，归档回测口径）
    # 资金面/筹码面慢变列先回填（报告期/股东户数/两融 20 日变化），再做清洗打分，
    # 让 f_holder/f_margin 与 report_date 一并进存档（因子默认 0 权重，供 IC 验证）。
    aux: dict = {}
    try:
        from . import flows
        aux = flows.refresh_aux(cfg)
        for k, v in (("report_dates", "财报报告期"), ("holders", "股东户数"),
                     ("margin_chg20", "两融变化")):
            if aux.get(k):
                print(f"      辅助因子里程碑：{v} {len(aux[k])} 只")
        uni = staticdb.merge_aux(uni, aux)
    except Exception as e:
        print(f"      !! 辅助因子合并失败（{type(e).__name__}: {e}），跳过", file=sys.stderr)
    # P0 回测数据源：PIT 财务面板（按披露日回溯）+ 基准指数（默认中证500）。
    # 都有本地缓存、失败静默沿用旧库，绝不阻塞当日出榜。
    for _name, _fn in (("PIT 财务面板", lambda: pit.refresh(cfg)),
                       ("基准指数", lambda: benchmark.refresh(cfg))):
        try:
            _fn()
        except Exception as e:
            print(f"      !! {_name}刷新失败（{type(e).__name__}: {e}），沿用旧库",
                  file=sys.stderr)

    first_pass = compute_factors(uni, cfg, vol_map)
    cand = first_pass.sort_values("rank").head(max(cfg.top_n, cfg.deep_top))

    # 6) 东财深检 Top（本地 IP，可连东财；失败自动重试补深检；fast 模式收紧重试等待）
    print(f"[pull] 深检 Top {cfg.deep_top}…")
    cand_top = cand.head(cfg.deep_top)
    deep = core.deep_with_retry(cand_top, cfg,
                                retry_interval=(60 if fast else None),
                                retry_times=(1 if fast else None))
    # 深检覆盖门禁（2026-12-19）：旧实现只在 deep 全空时回退 baostock——12-15 东财深检
    # 只完成 9/100，91 个候选无加成、无硬雷区筛查（risk_pen=0）却照常出榜入账，零告警。
    # 现在：< deep_min_ratio×deep_top → baostock 逐只补缺；仍 < deep_min_cov → 标 degraded 不入账。
    have_codes = set(deep["code"].astype(str)) if not deep.empty else set()
    need_df = cand_top[~cand_top["code"].astype(str).isin(have_codes)]
    if len(need_df) and (deep.empty or len(deep) < cfg.deep_min_ratio * cfg.deep_top):
        print(f"      [pull] 深检只完成 {len(have_codes)}/{cfg.deep_top}，"
              f"用 baostock 补缺 {len(need_df)} 只…")
        from .deep_bs import deep_check_from_baostock
        extra = deep_check_from_baostock(need_df, cfg)
        if not extra.empty:
            deep = pd.concat([deep, extra], ignore_index=True) if not deep.empty else extra
    deep_deg = len(deep) < cfg.deep_min_cov * cfg.deep_top
    print(f"      深检完成（{len(deep)} 只）")
    if deep_deg:
        print(f"      !! 深检覆盖 {len(deep)}/{cfg.deep_top} < {cfg.deep_min_cov:.0%}："
              f"当日标 degraded，榜单不入 paper 台账", file=sys.stderr)
    top, deep_disp = core.apply_deep_adj(cand, deep, cfg)

    # 7) 归档（NAS 本地 history 持久）：全市场一阶段因子表 + 深检信号 + 全市场收盘价面板
    # 面板必须用**清洗前**的 raw snap（含 ST/次新/低成交额股），前向收益从面板取才没有
    # 幸存者偏差。wfp=权重指纹，权重变更后回测样本可按指纹分段。
    wfp = weight_fingerprint(cfg)
    # 深检全量存档（附加②）：51-100 名也进 deep_<day>.csv，deepbt 才能检验加成换血能力
    deep_arch = core.deep_archive_frame(cand, deep)
    hp = history.save_all(cfg, day, first_pass, deep_arch, snap, wfp)
    print(f"      历史归档：{len(hp)} 个文件（快照/深检/价格面板，wfp={wfp}）")

    # 8) 回测（在 NAS 侧用本地积累的 history 计算；vol_map 传给成本模型做逐票冲击）
    bt = run_backtest(cfg, sigma=vol_map)

    # 8.5) paper 台账（P3-13）：先结算到期批次，再把当日榜单写死入账（不可变）。
    # 写入放在 NAS 拉取侧：这里同时有 history 面板（结算价）与 git 仓库（提交）。
    from . import paper, provenance
    paper_stats: dict = {}
    prov = {}
    try:
        prov = provenance.provenance_block(cfg, first_pass, top)
        n_set = paper.settle(cfg, day)
        if deep_deg:
            n_new = 0
            print("      台账：深检覆盖不足，本日不入账（只结算历史批次）", file=sys.stderr)
        else:
            n_new = paper.record_day(cfg, day, top, wfp=wfp,
                                     code_sha=(prov.get("env") or {}).get("code_sha", ""),
                                     input_hash=prov.get("input_hash", ""),
                                     output_hash=prov.get("output_hash", ""),
                                     kline_cov=round(cov_turn / max(1, len(uni)), 3))
        paper_stats = paper.write_stats(cfg)
        if n_new:
            print(f"      台账：入账 {n_new} 条（{day}）")
        if n_set:
            print(f"      台账：结算 {n_set} 条到期记录")
        print(f"      {paper.summary_line(paper_stats)}")
    except Exception as e:
        print(f"      !! paper 台账失败（{type(e).__name__}: {e}），跳过", file=sys.stderr)

    # 9) 元信息
    meta = {
        "source": source,                     # eastmoney_mix=腾讯行情+datacenter 拼装 / eastmoney=clist
        "snapshot_src": snap_info,
        "universe": industry_stats(uni, len(first_pass)),
        # 池子三层行数（P1-5）：报告头写"原始 → 清洗 → 可交易"，
        # 单看 industry_stats 的 3419 会让人以为被流动性过滤的 882 只还在池里。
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
        # 深检覆盖不足也算降级（2026-12-19 起）；K 线源构成单独记在 kline
        "degraded": bool(deep_deg),
    }
    # 标定纪律（实测方差占比/因子相关/偏离告警）+ 数据完整度（K线覆盖/财报期）
    try:
        meta.update(attribution_block(first_pass, cfg))
    except Exception:
        pass
    meta["kline_coverage"] = round(cov_turn / max(1, len(uni)), 3)
    if kinfo:
        meta["kline"] = {"by_source": kinfo.get("by_source"),
                         "covered": kinfo.get("covered"), "total": kinfo.get("total"),
                         "elapsed_s": kinfo.get("elapsed_s"),
                         "order": (os.environ.get("KLINE_SRC_ORDER")
                                   or "tencent,sina,baostock,eastmoney")}
    # 影子权重诊断（P1-7）：低波正交后前 50 名会变多少人（只观察，不改生产权重）
    try:
        from .factors import shadow_block
        meta["shadow"] = shadow_block(first_pass, cfg)
    except Exception:
        pass
    if qdiag:
        meta["data_quality"] = {"verdict": qdiag.get("verdict"),
                                 "warns": qdiag.get("warns") or [],
                                 "metrics": qdiag.get("metrics") or {}}
    if paper_stats:
        meta["paper"] = paper_stats
    if prov:
        meta["provenance"] = prov
    if cov_turn < 0.9 * len(uni):
        print(f"!! K线覆盖率 {meta['kline_coverage']:.0%} < 90%："
              f"turnover20/ret_120 缺失部分按中性处理，流动性约束与动量因子不完整",
              file=sys.stderr)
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

    # 10) 全部落盘 + manifest=success；仓库瘦身：只保留当日 dailydb
    dailydb.save_day(cfg, day, snapshot=first_pass, top=top,
                     deep=deep_disp, meta=meta, backtest=bt, quality=qdiag)
    dailydb.prune_old(cfg, day)
    print(f"[pull] ✅ 数据仓库已更新：data/dailydb/{day}/ "
          f"(top {len(top)} / deep {len(deep_disp)} / 用时 {time.time()-t0:.0f}s)")
    return 0


def run_pull_cli() -> None:
    sys.exit(pull())
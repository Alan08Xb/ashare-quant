"""选股核心编排：深检重试 + 精调分合并。被 cli(分析任务) 和 pull(拉取任务) 共用。"""

from __future__ import annotations

import datetime as dt
import math
import sys

import pandas as pd

from .config import Config
from .deep import deep_check
from .fetch import fetch_kline


def eastmoney_alive(cfg: Config) -> bool:
    """探活东财：对一只股票拉 K 线，通即为恢复（成功秒级，失败 20s 超时）。"""
    import time
    try:
        end = dt.date.today()
        beg = end - dt.timedelta(days=40)
        k = fetch_kline("600519", beg.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
        return not k.empty
    except Exception:
        return False


def deep_with_retry(candidates: pd.DataFrame, cfg: Config,
                    retry_interval: int | None = None,
                    retry_times: int | None = None) -> pd.DataFrame:
    """深度校验，失败/为空时自动重试补深检。

    东财 K线/F10 故障时 deep_check 会熔断返回空表——但那是单次调度，东财几分钟后恢复
    也不会回头补，导致当日深检永久缺失。这里在深检为空时按 interval×times 等待重试：
    每次先探活东财，恢复才重跑 deep_check（避免东财持续挂时整轮 600s 白跑）。
    retry_interval/retry_times 可覆盖 cfg（Actions 保险重拉 fast 模式用快速参数）。
    """
    import time

    ri = cfg.deep_retry_interval if retry_interval is None else retry_interval
    rt = cfg.deep_retry_times if retry_times is None else retry_times

    def _run_once() -> pd.DataFrame:
        try:
            return deep_check(candidates, cfg, cfg.deep_deadline)
        except Exception as e:
            print(f"      !! 深度校验失败（{type(e).__name__}: {e}），本日仅输出 Top 榜单"
                  f"（无深度信号）。", file=sys.stderr)
            return pd.DataFrame()

    deep = _run_once()
    if not deep.empty or rt <= 0:
        return deep

    print(f"      深检为空（东财接口故障），每 {ri}s 重试 "
          f"{rt} 次探活补深检…", file=sys.stderr)
    for i in range(rt):
        time.sleep(ri)
        print(f"      → 重试 {i+1}/{rt}：探活东财…")
        if not eastmoney_alive(cfg):
            print(f"         东财仍不可用，继续等待。")
            continue
        print(f"         东财已恢复，重跑深检…")
        deep = _run_once()
        if not deep.empty:
            print(f"         深检补成功（{len(deep)} 只）")
            break
    if deep.empty:
        print(f"      深检重试 {rt} 次后仍失败，本日仅输出 Top 榜单"
              f"（无深度信号），东财恢复后次日自动正常。", file=sys.stderr)
    return deep


def _truthy(v) -> bool:
    """安全布尔：None/NaN → False，numpy.bool_/bool → 原值。

    不能写 `if v:` —— bool(nan)==True 会把"缺数据的行"判成硬雷区；也不能写
    `v is True` —— 从 CSV 读回的布尔是 numpy.bool_，`is True` 恒为 False。
    """
    if v is None:
        return False
    try:
        if pd.isna(v):
            return False
    except (TypeError, ValueError):
        pass
    return bool(v)


def deep_archive_frame(cand: pd.DataFrame, deep: pd.DataFrame) -> pd.DataFrame:
    """深检全量存档帧（deep_top 行，附加 score/score_adj/rank）。

    附加②：apply_deep_adj 返回的 deep_disp 只含进 Top 的 code（展示用），第 51-100 名
    的深检信号被丢掉，deepbt 无法回答"第 51-100 名加上加成会不会进榜"。存档用全量，
    展示仍用 top 子集。
    """
    if deep is None or deep.empty:
        return deep
    out = deep.copy()
    for col in ("score", "score_adj", "rank"):
        if col in cand.columns:
            lut = dict(zip(cand["code"].astype(str), cand[col]))
            out[col] = out["code"].astype(str).map(lut)
    if "rank" in out.columns:
        out = out.sort_values("rank", na_position="last")
    return out


def select_top(cand: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """按 score_adj 取 Top N，并施加单行业上限（组合约束）。

    因子层的行业中性化只保证"行业内比较"，不限制组合里放多少只同行业票——旧版
    Top50 曾出现 11 只银行（22%），等于一个隐性行业押注。这里在选股层加硬约束：
    单行业最多 max(industry_cap_min, ceil(top_n × industry_cap_ratio)) 只，行业缺失的
    股票不做限制（用 code 当独立桶）。约束后不足 top_n 时用剩余最高分补齐。
    """
    if cand.empty:
        return cand
    n = int(cfg.top_n)
    ratio = float(getattr(cfg, "industry_cap_ratio", 0) or 0)
    if ratio <= 0:
        return cand.head(n)
    cap = max(int(getattr(cfg, "industry_cap_min", 2)), math.ceil(n * ratio))
    picks: list = []
    counts: dict[str, int] = {}
    for idx, row in cand.iterrows():
        ind = str(row.get("industry", "")).strip()
        if ind in ("", "nan", "None", "<NA>"):
            key = f"__{row.get('code')}"      # 行业缺失：不参与行业约束
        else:
            key = ind
        if counts.get(key, 0) >= cap:
            continue
        counts[key] = counts.get(key, 0) + 1
        picks.append(idx)
        if len(picks) >= n:
            break
    if len(picks) < n:                        # 行业太集中时用剩余最高分补齐
        picked = set(picks)
        picks += [i for i in cand.index if i not in picked][:n - len(picks)]
    return cand.loc[picks]


def apply_deep_adj(cand: pd.DataFrame, deep: pd.DataFrame, cfg: Config):
    """把深检加成(基金/筹码/形态) + 行业加成合入精调分 score_adj，重新排名出 Top。

    score 保留为纯因子分（价值/质量/动量/低波），归档回测口径一致、可归因；
    score_adj = 纯因子分 + 行业政策加成(f_industry) + 基金/筹码/形态深检加成 - 雷区惩罚。
    返回 (top, deep_disp)。深检部分失败/熔断时 deep 缺行，缺失 code 加成归 0。
    """
    cand = cand.copy()
    cand["heat_adj"] = cand["heat_adj"] if "heat_adj" in cand.columns else 0.0
    if not deep.empty:
        deep = deep.set_index("code")
        def _map(col, default=0.0):
            if col in deep.columns:
                return cand["code"].astype(str).map(
                    lambda c: deep.loc[c, col] if c in deep.index else default)
            return pd.Series(default, index=cand.index)
        cand["fund_bonus"] = _map("fund_bonus")
        cand["chip_adj"] = _map("chip_adj").fillna(0.0)
        cand["pattern_adj"] = _map("pattern_adj").fillna(0.0)
        cand["industry_adj"] = cand["f_industry"] if "f_industry" in cand.columns else 0.0
        # P0 雷区排序惩罚：硬雷区(商誉/存贷双高/质押高)扣 risk_penalty，把它压出榜单，
        # 与清洗层剔 ST/负净资产同口径。baostock 兜底深检(deep_bs)无 hard_risk 列 → 全 0。
        if "hard_risk" in deep.columns:
            cand["risk_pen"] = cand["code"].astype(str).map(
                lambda c: (float(cfg.risk_penalty) if _truthy(deep.loc[c, "hard_risk"]) else 0.0)
                if c in deep.index else 0.0)
        else:
            cand["risk_pen"] = 0.0
        cand["score_adj"] = cand["score"] + cand["industry_adj"] + cand["fund_bonus"] \
            + cand["chip_adj"] + cand["pattern_adj"] + cand["heat_adj"] - cand["risk_pen"]
        # 加成量级检查：加成绝对值总和 vs score 标准差。超过 1.5× 说明加成分量过高，
        # 只警告不干预（用户据此调 config 的 *_BONUS 值）。
        try:
            tot = (cand["industry_adj"].abs() + cand["fund_bonus"].abs()
                   + cand["chip_adj"].abs() + cand["pattern_adj"].abs()
                   + cand["heat_adj"].abs() + cand["risk_pen"].abs()).median()
            sd = float(cand["score"].std(ddof=0))
            if sd > 0 and tot > 1.5 * sd:
                print(f"      !! 深检加成中位数 {tot:.3f} 超过 score 标准差 {sd:.3f} 的 1.5×，"
                      f"加成可能主宰排名（请检查 *_BONUS / RISK_PENALTY 配置）",
                      file=sys.stderr)
        except Exception:
            pass
    else:
        cand["fund_bonus"] = 0.0
        cand["chip_adj"] = 0.0
        cand["pattern_adj"] = 0.0
        cand["risk_pen"] = 0.0
        cand["industry_adj"] = cand["f_industry"] if "f_industry" in cand.columns else 0.0
        cand["score_adj"] = cand["score"] + cand["industry_adj"] + cand["heat_adj"]
    cand["rank"] = cand["score_adj"].rank(ascending=False, method="first")
    cand = cand.sort_values("rank")
    top = select_top(cand, cfg)
    if not deep.empty:
        # 只取 deep 里真实存在的 code：深检部分失败/熔断时 deep 缺行，直接 .loc 会 KeyError
        deep_codes = [c for c in top["code"].astype(str) if c in deep.index]
        deep_disp = deep.loc[deep_codes].reset_index() if deep_codes else deep
        # 深检存档要带纯因子分/精调分/排名（deepbt 检验 score_adj 排序是否真比 score 有效）
        if not deep_disp.empty:
            for col in ("score", "score_adj", "rank"):
                if col in cand.columns:
                    lookup = {str(c): float(v) for c, v in
                              zip(cand["code"].astype(str), cand[col]) if pd.notna(v)}
                    deep_disp[col] = deep_disp["code"].astype(str).map(lookup)
    else:
        deep_disp = deep
    return top, deep_disp
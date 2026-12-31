"""当日数据仓库：东财拉取任务(NAS)每日落盘，分析任务(GitHub Actions)读它出报告。

架构：把"脆弱的东财抓取"从分析流程里彻底剥离。NAS 在 10:00 交易日跑 `pull`，
把当日全市场快照 + Top 深检信号 + meta/backtest 落盘到 data/dailydb/<date>/，
并写 manifest.json 标注"当日是否已更新"。分析任务先查 manifest：当日是东财快照
来源且 status==success → 100% 从库拉取（纯本地、秒级、零网络）；否则降级走
新浪+baostock 路径。

目录约定：
  data/dailydb/<date>/
    snapshot.csv    当日全市场一阶段因子表（与 history 归档同格式，供回测口径一致）
    top.json        Top N 最终结果（score_adj 精调分，含行业/基金/筹码/形态加成）
    deep.csv        当日 Top 深检信号
    meta.json       数据源/权重/股票池等元信息
    backtest.json   回测结果（在 NAS 侧用本地积累的 history 计算后落盘）
    manifest.json   {"date","status","source","updated_at","universe"}  新鲜度标志
"""

from __future__ import annotations

import datetime as dt
import json
import os

import pandas as pd

from . import history

# 北京时区（UTC+8，无 DST）
_BJ = dt.timezone(dt.timedelta(hours=8))


def day_dir(cfg, date: str) -> str:
    return os.path.join(cfg.dailydb_dir, date)


def manifest_path(cfg, date: str) -> str:
    return os.path.join(day_dir(cfg, date), "manifest.json")


def load_manifest(cfg, date: str) -> dict:
    """读当日 manifest；文件不存在/损坏返回 {}（不报错）。"""
    p = manifest_path(cfg, date)
    try:
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        return m if isinstance(m, dict) else {}
    except Exception:
        return {}


def _parse_updated_at(m: dict) -> dt.datetime | None:
    """解析 manifest.updated_at 为 aware 北京时间。旧 manifest 存 naive 本地时间
    （NAS 是北京时间）→ 补 UTC+8；带 tz 的规范化到北京。解析失败返回 None。"""
    raw = m.get("updated_at")
    if not raw:
        return None
    try:
        t = dt.datetime.fromisoformat(str(raw))
        if t.tzinfo is None:
            t = t.replace(tzinfo=_BJ)
        return t.astimezone(_BJ)
    except (ValueError, TypeError):
        return None


def is_full_source(src) -> bool:
    """当日快照是否「字段齐全」的非降级源：eastmoney（clist）/ eastmoney_mix（腾讯+datacenter 拼装）。"""
    s = str(src or "")
    return s == "eastmoney" or s.startswith("eastmoney_")


def is_fresh(cfg, date: str, now_bj: dt.datetime | None = None) -> bool:
    """当日数据仓库是否新鲜可用（2026-12 收紧口径）：

    date==当日 && source==eastmoney && status==success
    && 更新于北京时间当日 09:45 之后（开盘 15 分钟后才认新鲜，防隔夜旧库）
    && 更新时间距今 ≤ fresh_window_hours（默认 1h；NAS 10:00 落库→dispatch
       正常命中；watchdog 下午补跑落库需在 1h 内 dispatch，超窗走保险重拉，
       fast 模式 ~2 分钟判死，可接受）。
    now_bj 供测试注入固定时间；生产环境默认取当前北京时间。
    """
    if not (m := load_manifest(cfg, date)):
        return False
    if (m.get("date") != date or m.get("status") != "success"
            or not is_full_source(m.get("source"))):
        return False
    t = _parse_updated_at(m)
    if t is None:
        return False
    now = now_bj or dt.datetime.now(_BJ)
    if (now - t).total_seconds() > cfg.fresh_window_hours * 3600:
        return False
    try:
        hh, mm = (int(x) for x in cfg.fresh_after_bj.split(":"))
        after = t.replace(hour=hh, minute=mm, second=0, microsecond=0)
    except (ValueError, AttributeError):
        after = t.replace(hour=9, minute=45, second=0, microsecond=0)
    return t >= after


def mark_status(cfg, date: str, status: str, source: str, meta: dict, universe: str) -> None:
    """写/更新当日 manifest（pull 拉取成功/失败时调用）。

    updated_at 存北京时间带时区（ISO8601），供 Actions（UTC）侧 is_fresh 无歧义解析。
    """
    os.makedirs(day_dir(cfg, date), exist_ok=True)
    m = {
        "date": date,
        "status": status,
        "source": source,
        "updated_at": dt.datetime.now(_BJ).isoformat(timespec="seconds"),
        "universe": universe,
    }
    with open(manifest_path(cfg, date), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)


def save_day(cfg, date: str, *, snapshot: pd.DataFrame,
             top: pd.DataFrame, deep: pd.DataFrame | None,
             meta: dict, backtest: dict,
             quality: dict | None = None) -> None:
    """拉取任务把当日结果全部落盘（含 manifest status=success）。

    snapshot 只存 history.SNAPSHOT_COLS 里的因子输入列（2026-12-09 修）：旧实现
    全列直存，NAS 旧代码没算 turnover20/absr20/ret_120 → 下游回退到盘中换手/ret_60
    口径漂移。按白名单存，保证无论 NAS 侧代码新旧，因子输入列都在，Actions 侧
    可用当前代码离线重算，分数才可比。
    """
    d = day_dir(cfg, date)
    os.makedirs(d, exist_ok=True)
    cols = [c for c in history.SNAPSHOT_COLS if c in snapshot.columns]
    snapshot[cols].to_csv(os.path.join(d, "snapshot.csv"), index=False, encoding="utf-8-sig")
    top.to_csv(os.path.join(d, "top.csv"), index=False, encoding="utf-8-sig")
    if deep is not None and not deep.empty:
        deep.to_csv(os.path.join(d, "deep.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(d, "backtest.json"), "w", encoding="utf-8") as f:
        json.dump(backtest, f, ensure_ascii=False, indent=2)
    # 数据质量日报明细（P3-11）：与 meta/backtest 同级，供页面与排查用
    if quality:
        try:
            from . import quality as quality_mod
            quality_mod.save_day(cfg, date, quality)
        except Exception:
            pass
    mark_status(cfg, date, "success", str((meta or {}).get("source") or "eastmoney"),
                meta, (meta or {}).get("universe", ""))


def prune_old(cfg, keep_date: str) -> None:
    """删除当日之外的历史 dailydb 日期目录，防仓库逐年膨胀。
    回测历史在 NAS 本地 data/history（gitignored）积累，Actions 只需当日 dailydb。"""
    import shutil
    base = cfg.dailydb_dir
    if not os.path.isdir(base):
        return
    for name in os.listdir(base):
        p = os.path.join(base, name)
        if name != keep_date and name.isdigit() and os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)


def load_snapshot(cfg, date: str) -> pd.DataFrame:
    """读当日全市场一阶段因子表（snapshot.csv）。不存在/损坏返回空表。"""
    p = os.path.join(day_dir(cfg, date), "snapshot.csv")
    try:
        return pd.read_csv(p, dtype={"code": str})
    except Exception:
        return pd.DataFrame()


def load_day(cfg, date: str) -> dict:
    """分析任务读当日仓库。缺文件返回对应空值（不报错）。"""
    d = day_dir(cfg, date)
    top = pd.DataFrame()
    deep = pd.DataFrame()
    meta, backtest = {}, {}
    p_top = os.path.join(d, "top.csv")
    p_deep = os.path.join(d, "deep.csv")
    p_meta = os.path.join(d, "meta.json")
    p_bt = os.path.join(d, "backtest.json")
    try:
        if os.path.exists(p_top):
            top = pd.read_csv(p_top, dtype={"code": str})
    except Exception:
        top = pd.DataFrame()
    try:
        if os.path.exists(p_deep):
            deep = pd.read_csv(p_deep, dtype={"code": str})
    except Exception:
        deep = pd.DataFrame()
    for p, target in ((p_meta, meta), (p_bt, backtest)):
        try:
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    target.update(json.load(f))
        except Exception:
            pass
    return {"top": top, "deep": deep, "meta": meta, "backtest": backtest}
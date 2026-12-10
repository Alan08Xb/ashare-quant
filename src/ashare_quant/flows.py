"""资金面/筹码面慢变数据源（2026-12 三件套，全部批量、走静态库缓存）。

三个新增信息维度（与价值/质量/动量/低波正交，默认 0 权重先攒 IC）：

1. **财报报告期**（point-in-time 校验用）
   东财业绩报表 RPT_LICO_FN_CPD：一次拿全市场某报告期的 REPORTDATE + NOTICE_DATE。
   快照里的 roe/np_yoy 是 clist 当日值（按披露进度更新），但存档不带报告期——
   回测无法校验「打分日 ≥ 披露日」。落盘后 backtest 做前视检查，报告展示「财务截至」。

2. **股东户数环比**（筹码集中，经典 A 股因子）
   东财 RPT_HOLDERNUM_DET：HOLDER_NUM_RATIO 即较上期变动（%）。户数减少 = 筹码集中
   = 正向；因子取负。季频慢变，缓存 20h 复用。

3. **融资余额 20 日变化**（杠杆资金）
   沪深交易所官方两融明细（东财 datacenter 的报表名已失效）：
     沪 query.sse.com.cn queryMargin.do（pageSize 5000 一页全量，需 Referer）
     深 szse.cn ShowReport CATALOGID=1837_xxpl（20 条/页，需 Referer 与带横线日期）
   每日落一行（date, code, bal 元）到 margin_hist.csv，变化率 = 今日余额/20 个交易日前
   余额 − 1。冷启动期（存档不足 20 日）因子缺失 → 下游归 0 中性。

4. **北向持股（季度披露，深检层）**
   2024-08-19 起北向个股持股改为季度公布，日频「北向净流入」已无官方数据；
   这里不进全市场因子，由 deep.fund_holding 从十大股东里的「香港中央结算」读持股
   比例环比，作为深检层离散加成（hkcc_bonus）。

所有接口失败/缺列 → 返回空，调用方 merge 后因子归 0 中性，绝不阻断主链路。
"""

from __future__ import annotations

import datetime as dt
import sys
import time

import numpy as np
import pandas as pd

from .fetch import UA, _get_json

EM_DC = "https://datacenter-web.eastmoney.com/api/data/v1/get"
SSE_MARGIN = "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do"
SZSE_MARGIN = "https://www.szse.cn/api/report/ShowReport/data"

_SSE_HEADERS = {"User-Agent": UA, "Referer": "https://www.sse.com.cn/"}
_SZSE_HEADERS = {"User-Agent": UA,
                 "Referer": "https://www.szse.cn/disclosure/margin/margin/index.html"}


def report_periods(today: dt.date | None = None) -> list[str]:
    """候选报告期（YYYY-MM-DD，最新在前）。A股披露时滞：一季报≤4/30，中报≤8/31，
    三季报≤10/31，年报≤次年4/30。与 baostock_src._report_candidates 同口径。"""
    y = (today or dt.date.today()).year
    q = ((today or dt.date.today()).month - 1) // 3 + 1

    def p(yy: int, qq: int) -> str:
        return {1: f"{yy}-03-31", 2: f"{yy}-06-30",
                3: f"{yy}-09-30", 4: f"{yy}-12-31"}[qq]

    if q == 1:
        return [p(y - 1, 3), p(y - 1, 4), p(y - 1, 2)]
    if q == 2:
        return [p(y, 1), p(y - 1, 4), p(y - 1, 3)]
    if q == 3:
        return [p(y, 1), p(y, 2), p(y - 1, 4)]
    return [p(y, 3), p(y, 2), p(y, 1)]


def _dc_pages(report_name: str, columns: str, flt: str,
              page_size: int = 500, max_pages: int = 60,
              deadline: float = 90.0, sort_columns: str = "SECURITY_CODE") -> list[dict]:
    """东财 datacenter 报表分页拉全量。返回 data 行列表（失败返回已拿到的部分）。

    排序必须用唯一键（SECURITY_CODE/SECUCODE）升序：按 UPDATE_DATE/END_DATE 这类
    大量并列的列分页，翻页边界会抖动 → 页与页重叠、去重后少拿 20%+（实测 3369/5854）。
    """
    rows: list[dict] = []
    total = None
    t0 = time.time()
    page = 1
    while page <= max_pages:
        if time.time() - t0 > deadline:
            print(f"      !! {report_name} 拉取超过 {deadline:.0f}s，已拿 {len(rows)} 行",
                  file=sys.stderr)
            break
        try:
            payload = _get_json(EM_DC, {
                "sortColumns": sort_columns,
                "sortTypes": "1", "pageSize": page_size, "pageNumber": page,
                "reportName": report_name, "columns": columns,
                "filter": flt, "source": "WEB", "client": "WEB",
            }, retries=3, deadline=min(40.0, deadline))
        except Exception as e:
            print(f"      !! {report_name} 第 {page} 页失败（{type(e).__name__}: {e}）",
                  file=sys.stderr)
            break
        res = payload.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        total = res.get("count", total)
        rows.extend(data)
        if total is not None and len(rows) >= int(total):
            break
        page += 1
    return rows


def _d2s(v) -> str | None:
    """'2026-09-30 00:00:00' / '20260930' → 'YYYY-MM-DD'；解析失败返回 None。"""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip().replace("-", "")[:8]
    if len(s) != 8 or not s.isdigit():
        return None
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def fetch_report_dates(periods: int = 2, deadline: float = 90.0) -> dict[str, dict]:
    """全市场最新报告期与披露日 → {code: {"report_date","notice_date"}}。

    按 report_periods() 由新到旧拉，同 code 只保留最新一期（首次出现即最新）。
    """
    out: dict[str, dict] = {}
    for period in report_periods()[:max(1, periods)]:
        rows = _dc_pages(
            "RPT_LICO_FN_CPD",
            "SECURITY_CODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE",
            f"(REPORTDATE='{period}')", deadline=deadline)
        for r in rows:
            code = str(r.get("SECURITY_CODE") or "").strip()
            if not code.isdigit():
                continue
            code = code.zfill(6)
            if code in out:
                continue
            rd = _d2s(r.get("REPORTDATE")) or period
            nd = _d2s(r.get("NOTICE_DATE"))
            out[code] = {"report_date": rd, "notice_date": nd}
        if out:
            break          # 最新一期拿到即可；整期为空说明还没披露，试上一期
    return out


def fetch_holder_ratios(deadline: float = 90.0) -> dict[str, dict]:
    """全市场股东户数环比 → {code: {"holder_num","holder_chg"}}（holder_chg 单位 %）。

    取最新一期 END_DATE；HOLDER_NUM_RATIO 为东财官方的较上期变动百分比。
    """
    out: dict[str, dict] = {}
    for period in report_periods()[:2]:
        rows = _dc_pages(
            "RPT_HOLDERNUM_DET",
            "SECUCODE,SECURITY_CODE,END_DATE,HOLDER_NUM,HOLDER_NUM_RATIO",
            f"(END_DATE='{period}')", deadline=deadline, sort_columns="SECUCODE")
        for r in rows:
            code = str(r.get("SECURITY_CODE") or "").strip()
            if not code.isdigit():
                continue
            code = code.zfill(6)
            if code in out:
                continue
            num = pd.to_numeric(r.get("HOLDER_NUM"), errors="coerce")
            chg = pd.to_numeric(r.get("HOLDER_NUM_RATIO"), errors="coerce")
            out[code] = {"holder_num": float(num) if pd.notna(num) else None,
                         "holder_chg": float(chg) if pd.notna(chg) else None}
        if out:
            break
    return out


def _margin_date_candidates(n: int = 5) -> list[dt.date]:
    """近 n 个自然日（含今日）逐日回退——两融明细通常在收盘后才公布。"""
    today = dt.date.today()
    return [today - dt.timedelta(days=i) for i in range(n)]


def _fetch_sse_margin(day: str) -> list[dict]:
    """沪市两融明细（含 ETF，调用方按代码过滤）。返回 [{code, bal(元)}]。"""
    try:
        j = _get_json(SSE_MARGIN, {
            "isPagination": "true", "tabType": "mxtype", "detailsDate": day,
            "stockCode": "", "beginDate": "", "endDate": "",
            "pageHelp.pageSize": "5000", "pageHelp.pageCount": "50",
            "pageHelp.pageNo": "1", "pageHelp.beginPage": "1",
            "pageHelp.cacheSize": "1", "pageHelp.endPage": "21",
        }, retries=2, deadline=40, headers=_SSE_HEADERS)
    except Exception:
        return []
    data = (j.get("pageHelp") or {}).get("data") or []
    out = []
    for it in data:
        code = str(it.get("stockCode") or "").strip()
        bal = pd.to_numeric(it.get("rzye"), errors="coerce")
        if code.isdigit() and len(code) == 6 and pd.notna(bal) and code[0] in "036":
            out.append({"code": code, "bal": float(bal)})
    return out


def _fetch_szse_margin(day: str, concurrency: int = 4,
                       deadline: float = 90.0) -> list[dict]:
    """深市两融明细：固定 20 条/页，并发翻页（总数 2000+ → 100+ 页）。"""
    import concurrent.futures as cf

    first = _get_json(SZSE_MARGIN, {
        "SHOWTYPE": "JSON", "CATALOGID": "1837_xxpl", "txtDate": day,
        "tab2PAGENO": "1", "random": "0.24", "TABKEY": "tab2",
    }, retries=2, deadline=40, headers=_SZSE_HEADERS)
    if not isinstance(first, list) or not first:
        return []
    meta = first[0].get("metadata") or {}
    page_count = int(meta.get("pagecount") or 1)
    rows = list(first[0].get("data") or [])
    if page_count <= 1:
        return [{"code": r["zqdm"], "bal": float(str(r["jrrzye"]).replace(",", "")) * 1e8}
                for r in rows if str(r.get("zqdm", "")).isdigit()
                and pd.notna(pd.to_numeric(str(r.get("jrrzye", "")).replace(",", ""),
                                            errors="coerce"))]
    out: list[dict] = []
    got: dict[int, list] = {}

    def _page(pno: int):
        try:
            j = _get_json(SZSE_MARGIN, {
                "SHOWTYPE": "JSON", "CATALOGID": "1837_xxpl", "txtDate": day,
                "tab2PAGENO": str(pno), "random": "0.24", "TABKEY": "tab2",
            }, retries=1, deadline=25, headers=_SZSE_HEADERS)
            return (j[0].get("data") or []) if isinstance(j, list) and j else []
        except Exception:
            return []

    t0 = time.time()
    ex = cf.ThreadPoolExecutor(max_workers=concurrency)
    try:
        fut = {ex.submit(_page, p): p for p in range(2, page_count + 1)}
        for f in cf.as_completed(fut, timeout=max(1, deadline - (time.time() - t0))):
            pno = fut[f]
            got[pno] = f.result() or []
            if time.time() - t0 > deadline:
                break
    except cf.TimeoutError:
        print(f"      !! 深市两融翻页超过 {deadline:.0f}s，已拿 {len(got)}/{page_count - 1} 页",
              file=sys.stderr)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    # 空页重试一次：深交所对连续翻页会限流，部分页返回空包；第二轮串行重试补回，
    # 12-10 实测单轮只覆盖 1501/2118（71%），空页多半是限流不是数据缺失。
    missing = [p for p in range(2, page_count + 1) if not got.get(p)]
    if missing and (time.time() - t0) < deadline - 10:
        time.sleep(0.5)
        for pno in missing:
            if time.time() - t0 > deadline:
                break
            got[pno] = _page(pno)
            time.sleep(0.05)
    for pno in got:
        rows.extend(got[pno])
    for r in rows:
        code = str(r.get("zqdm") or "").strip()
        bal = pd.to_numeric(str(r.get("jrrzye") or "").replace(",", ""), errors="coerce")
        if code.isdigit() and len(code) == 6 and pd.notna(bal) and code[0] in "03":
            out.append({"code": code, "bal": float(bal) * 1e8})   # jrrzye 单位亿元
    return out


def fetch_margin_balances(deadline: float = 150.0) -> tuple[pd.DataFrame, str]:
    """沪深两融融资余额全量 → (DataFrame[date, code, bal], 实际交易日 YYYYMMDD)。

    逐日回退近 5 个自然日，取两市都非空（或至少沪市非空）的首日。失败返回空表。
    """
    for d in _margin_date_candidates():
        day8 = d.strftime("%Y%m%d")
        day10 = d.strftime("%Y-%m-%d")
        sse = _fetch_sse_margin(day8)
        if not sse:
            continue
        szse = _fetch_szse_margin(day10, deadline=max(30, deadline * 0.6))
        rows = sse + szse
        if not rows:
            continue
        df = pd.DataFrame(rows).drop_duplicates(subset=["code"], keep="first")
        df["date"] = day8
        if len(szse) == 0:
            print(f"      !! 深市两融为空（{day10}），仅沪深完整度不足", file=sys.stderr)
        return df[["date", "code", "bal"]], day8
    return pd.DataFrame(), ""


def compute_margin_change(hist: pd.DataFrame, window: int = 20) -> dict[str, float]:
    """每只股票融资余额相对 window 个交易日前的变化率（%）。历史不足 → 缺席。"""
    if hist is None or hist.empty:
        return {}
    h = hist.copy()
    h["bal"] = pd.to_numeric(h["bal"], errors="coerce")
    h = h.dropna(subset=["bal"])
    out: dict[str, float] = {}
    for code, g in h.sort_values(["code", "date"]).groupby("code"):
        g = g.drop_duplicates(subset=["date"], keep="last")
        if len(g) <= window:
            continue
        base = g["bal"].iloc[-1 - window]
        if base and base > 0:
            out[str(code).zfill(6)] = float(g["bal"].iloc[-1] / base - 1.0)
    return out


def refresh_aux(cfg) -> dict:
    """NAS 拉取任务用：网络刷新报告期/股东户数/两融，落盘静态库，返回合并用 dict。"""
    from . import staticdb

    report: dict = {}
    holders: dict = {}
    try:
        report = fetch_report_dates()
        print(f"      财报报告期覆盖 {len(report)} 只")
    except Exception as e:
        print(f"      !! 财报报告期失败（{type(e).__name__}: {e}），本轮跳过",
              file=sys.stderr)
    try:
        holders = fetch_holder_ratios()
        print(f"      股东户数覆盖 {len(holders)} 只")
    except Exception as e:
        print(f"      !! 股东户数失败（{type(e).__name__}: {e}），本轮跳过",
              file=sys.stderr)
    margin_df, trade_day = pd.DataFrame(), ""
    try:
        margin_df, trade_day = fetch_margin_balances()
        if not margin_df.empty:
            staticdb.save_margin_day(cfg, margin_df)
            print(f"      两融余额覆盖 {len(margin_df)} 只（{trade_day}）")
    except Exception as e:
        print(f"      !! 两融余额失败（{type(e).__name__}: {e}），本轮跳过",
              file=sys.stderr)
    try:
        staticdb.save_aux(cfg, report, holders)
    except Exception as e:
        print(f"      !! 静态库写入失败（{type(e).__name__}: {e}），忽略",
              file=sys.stderr)
    hist = staticdb.load_margin_hist(cfg)
    return {"report_dates": report, "holders": holders,
            "margin_chg20": compute_margin_change(hist, cfg.margin_window)}


def load_aux_cached(cfg) -> dict:
    """分析任务用：只读静态库（零网络），返回合并用 dict。"""
    from . import staticdb

    report, holders = staticdb.load_aux(cfg)
    hist = staticdb.load_margin_hist(cfg)
    return {"report_dates": report, "holders": holders,
            "margin_chg20": compute_margin_change(hist, cfg.margin_window)}

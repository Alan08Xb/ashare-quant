"""数据抓取：东方财富公开接口（无需 token）。"""

from __future__ import annotations

import random
import sys
import time
import datetime as dt
from typing import Any

import pandas as pd
import numpy as np
import requests

# 全市场快照（clist）：一次调用可拉全市场所有字段
CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
# 镜像（延迟行情）：主站突发 502 时的回退，盘后收市价一致
CLIST_URL_ALT = "https://push2delay.eastmoney.com/api/qt/clist/get"
# 东财 clist 有一组编号镜像（1.push2 / 22.push2 / 48.push2 …），对同一请求的
# 连接重置是**按主机名分别发生**的：实测某台 8 次全断时另一台能 4/8 成功。
# 因此翻页抓取时轮流换主机，不要死磕单一域名。
CLIST_HOST_IDS = (1, 7, 13, 22, 29, 48, 64, 82, 99)
CLIST_MIRRORS = [f"https://{n}.push2.eastmoney.com/api/qt/clist/get" for n in CLIST_HOST_IDS]
# 个股历史 K 线（push2his）同一套编号镜像：实测编号主机解析到不同的真实 IP
#（7/13/29→103.220.167.80，22→101.226.30.206，64/82/99→117.184.38.143，
#  1/48→61.129.129.199），连接重置按主机/IP 分别发生，逐只 K 线也轮流换镜像。
KLINE_HOST_IDS = (1, 7, 13, 22, 29, 48, 64, 82, 99)
KLINE_MIRRORS = [f"https://{n}.push2his.eastmoney.com/api/qt/stock/kline/get"
                 for n in KLINE_HOST_IDS]
# 新浪全市场行情备用源：东财常屏蔽 GitHub Actions 机房 IP，此时换新浪（不挑机房 IP）
SINA_URL = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            "Market_Center.getHQNodeData")
# 个股历史 K 线（push2his）：供“组合历史净值”参考用
KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
# 个股财务指标（datacenter，F10）
F10_URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# 字段 -> 友好列名
FIELD_MAP = {
    "f2": "price",          # 最新价
    "f3": "pct",            # 涨跌幅 %
    "f6": "amount",         # 成交额(元)
    "f7": "amplitude",      # 振幅 %
    "f8": "turnover",       # 换手率 %
    "f9": "pe",             # 市盈率(动态)
    "f10": "vol_ratio",     # 量比
    "f12": "code",          # 代码
    "f14": "name",          # 名称
    "f18": "prev_close",    # 昨收
    "f20": "mktcap",        # 总市值(元)
    "f21": "floatcap",      # 流通市值(元)
    "f23": "pb",            # 市净率
    "f24": "ret_60",        # 60日涨跌幅 %
    "f25": "ret_ytd",       # 年初至今涨跌幅 %
    "f26": "ipo_date",      # 上市日期 YYYYMMDD
    "f37": "roe",           # 净资产收益率(加权) %
    "f40": "revenue",       # 营业收入(元)
    "f41": "revenue_yoy",   # 营业收入同比 %（最近季度，probe 确认）
    "f45": "net_profit",    # 净利润(元)
    "f46": "np_yoy",        # 净利润同比 %
    "f49": "gross_margin",  # 销售毛利率 %
    "f50": "total_assets",  # 总资产(元)
    "f57": "debt",          # 资产负债率 %（最近季度，probe 确认）
    "f100": "industry",     # 所属行业
}


def _get_json(url: str, params: dict, retries: int = 4,
              alt_url: str | None = None,
              alt_urls: list[str] | None = None,
              deadline: float | None = None,
              headers: dict | None = None) -> dict[str, Any]:
    """带退避重试的 GET，可轮流在多个镜像主机上重试。

    这台 NAS 的外连 TCP 会被间歇性重置（RemoteDisconnected），且**按主机名
    分别发生**：同一时刻 A 主机连续失败、B 主机正常。所以一次调用失败后
    不是简单等一会儿再打同一台，而是换下一台镜像；超过 deadline 秒放弃，
    交给外层整体重试。
    """
    candidates: list[str] = []
    for u in [url] + ([alt_url] if alt_url else []) + list(alt_urls or []):
        if u and u not in candidates:
            candidates.append(u)
    attempts = max(1, retries) * len(candidates)
    t0 = time.time()
    last: Exception | None = None
    for i in range(attempts):
        base = candidates[i % len(candidates)]
        try:
            r = requests.get(base, params=params,
                             headers=headers or {"User-Agent": UA}, timeout=20)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            last = e
            code = getattr(e.response, "status_code", None)
            if code == 429 or (code and 500 <= code <= 599):
                wait = min(1.5 ** (i + 1), 6.0)
            elif code and 400 <= code < 500:
                wait = 1.0
            else:
                wait = 1.0
        except requests.exceptions.RequestException as e:
            last = e
            wait = min(1.5 * (i + 1), 6.0)
        if deadline is not None and time.time() - t0 > deadline:
            break
        if i < attempts - 1:
            time.sleep(wait + random.uniform(0, 1.0))   # 加抖动，避免与东财限流同频撞击
    if last is not None:
        raise last
    raise RuntimeError("unreachable")


def fetch_snapshot(fs: str, fields: list[str]) -> pd.DataFrame:
    """拉取全市场当日快照，返回已重命名的 DataFrame（未清洗）。"""
    fld = ",".join(fields)
    rows: list[dict] = []
    page = 1
    per_page = 100   # 东财 clist 每页最多返回 100 条，pz 再大也被截断
    total = None
    while True:
        try:
            payload = _get_json(CLIST_URL, {
                "pn": page, "pz": per_page, "po": 1, "np": 1, "fltt": 2, "invt": 2,
                "fid": "f3", "fs": fs, "fields": fld,
            }, retries=8, alt_urls=CLIST_MIRRORS + [CLIST_URL_ALT], deadline=90)
        except Exception as e:
            raise RuntimeError(f"快照第 {page} 页抓取失败：{type(e).__name__}: {e}") from e
        data = payload.get("data")
        if not data:
            break
        total = data.get("total", total)
        diff = data.get("diff") or []
        if not diff:
            break
        rows.extend(diff)
        if total is not None and len(rows) >= total:
            break
        page += 1
        time.sleep(0.3)   # 东财对高频翻页会 502
    # 完整性校验：拿到 total 却只收到一部分 = 中间丢页，宁可当失败重试，
    # 也不要把残缺快照当成功落库（那会污染当日因子表）。
    if total and len(rows) < total * 0.99:
        raise RuntimeError(f"快照不完整：仅 {len(rows)}/{total} 条")
    df = pd.DataFrame(rows)
    df = df.rename(columns={k: v for k, v in FIELD_MAP.items() if k in df.columns})
    return df


# 东财有、新浪缺失的字段（置 NaN 占位，相关因子自动归 0）
_SINA_MISSING = ["vol_ratio", "ret_60", "ret_ytd", "ipo_date", "roe", "revenue",
                 "net_profit", "np_yoy", "gross_margin", "total_assets", "industry"]


def fetch_snapshot_sina() -> pd.DataFrame:
    """新浪全市场快照（备用源，不挑机房 IP）。列名与东财对齐，缺失字段置 NaN。

    东财 push2 常对 GitHub Actions 的云端 IP 限流返回 502，此时快照换新浪。
    新浪缺质量/动量/行业类字段（ROE/净利/行业/60日涨幅等），打分时对应因子归 0。
    """
    rows: list[dict] = []
    page, num = 1, 100
    while True:
        data = _get_json(SINA_URL, {"page": page, "num": num, "sort": "symbol",
                                    "asc": 1, "node": "hs_a"}, retries=3)
        if not data:
            break
        rows.extend(data)
        if len(data) < num:
            break
        page += 1
        time.sleep(0.3)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[~df["symbol"].astype(str).str.startswith("bj")]   # 滤掉北交所
    out = pd.DataFrame({
        "code": df["code"].astype(str).str.zfill(6),
        "name": df["name"].astype(str),
        "price": pd.to_numeric(df["trade"], errors="coerce"),
        "pct": pd.to_numeric(df["changepercent"], errors="coerce"),
        "amount": pd.to_numeric(df["amount"], errors="coerce"),
        "prev_close": pd.to_numeric(df["settlement"], errors="coerce"),
        "pe": pd.to_numeric(df["per"], errors="coerce"),
        "pb": pd.to_numeric(df["pb"], errors="coerce"),
        "mktcap": pd.to_numeric(df["mktcap"], errors="coerce") * 1e4,
        "floatcap": pd.to_numeric(df["nmc"], errors="coerce") * 1e4,
        "turnover": pd.to_numeric(df["turnoverratio"], errors="coerce"),
    })
    hi = pd.to_numeric(df["high"], errors="coerce")
    lo = pd.to_numeric(df["low"], errors="coerce")
    prev = pd.to_numeric(df["settlement"], errors="coerce")
    out["amplitude"] = ((hi - lo) / prev * 100.0).replace([np.inf, -np.inf], np.nan)
    for c in _SINA_MISSING:
        out[c] = np.nan
    return out


def fetch_market_snapshot(fs: str, fields: list[str]) -> tuple[pd.DataFrame, str]:
    """全市场快照：优先东财，失败自动回退新浪。

    东财对 GitHub Actions 机房 IP 常持续 502（重试无用），此时用新浪兜底，
    保证每天至少能出榜单，而不是整日失败。

    返回 (DataFrame, source)：source 为 "eastmoney"（字段齐全）或 "sina"
    （缺质量/动量/行业字段，调用方应走 baostock 二次筛选路径补齐）。
    """
    try:
        return fetch_snapshot(fs, fields), "eastmoney"
    except Exception as e:
        print(f"  东财快照失败（{type(e).__name__}: {e}），回退新浪源…", file=sys.stderr)
        snap = fetch_snapshot_sina()
        if snap.empty:
            raise RuntimeError("东财与新浪快照均失败") from e
        print(f"  已用新浪快照（{len(snap)} 只；缺质量/动量/行业字段，"
              f"将 baostock 二次筛选补齐）", file=sys.stderr)
        return snap, "sina"


def fetch_kline(code: str, beg: str, end: str, market: str = None) -> pd.DataFrame:
    """拉取单只个股日 K 线（前复权）。beg/end 格式 YYYYMMDD。"""
    if market is None:
        market = "1" if code.startswith(("6", "9")) else "0"
    secid = f"{market}.{code}"
    data = _get_json(KLINE_URL, {
        "secid": secid, "klt": 101, "fqt": 1, "beg": beg, "end": end,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
    }, alt_urls=KLINE_MIRRORS).get("data")
    if not data or not data.get("klines"):
        return pd.DataFrame()
    cols = ["date", "open", "close", "high", "low", "volume", "amount",
            "amplitude", "pct", "chg", "turnover"]
    recs = [dict(zip(cols, k.split(","))) for k in data["klines"]]
    out = pd.DataFrame(recs)
    out["date"] = pd.to_datetime(out["date"])
    for c in ["open", "close", "high", "low", "volume", "amount", "amplitude", "pct", "turnover"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def secu_code(code: str) -> str:
    """600519 -> 600519.SH（用于 datacenter 过滤条件）。"""
    return f"{code}.{'SH' if code.startswith(('6', '9')) else 'SZ'}"


def _f10_finance(report_name: str, code: str, columns: str, size: int) -> pd.DataFrame:
    data = _get_json(F10_URL, {
        "reportName": report_name, "columns": columns,
        "filter": f'(SECUCODE="{secu_code(code)}")',
        "pageNumber": 1, "pageSize": size,
        "sortTypes": "-1", "sortColumns": "REPORT_DATE",
        "source": "HSF10", "client": "PC",
    }).get("result")
    rows = (data or {}).get("data") or []
    return pd.DataFrame(rows)


def fetch_main_finance(code: str, size: int = 16) -> pd.DataFrame:
    """主要财务指标（季频）：ROE、毛利率、营收/净利同比、经营现金、负债率、应收占比。"""
    cols = ("SECUCODE,REPORT_DATE,REPORT_YEAR,REPORT_TYPE,ROEJQ,ROEKCJQ,XSMLL,XSJLL,"
            "PARENTNETPROFIT,PARENTNETPROFITTZ,TOTALOPERATEREVE,TOTALOPERATEREVETZ,"
            "MGJYXJJE,EPSJB,ZCFZL,YSZKYYSR,BPS")
    df = _f10_finance("RPT_F10_FINANCE_MAINFINADATA", code, cols, size)
    for c in ["ROEJQ", "ROEKCJQ", "XSMLL", "XSJLL", "PARENTNETPROFIT", "PARENTNETPROFITTZ",
              "TOTALOPERATEREVE", "TOTALOPERATEREVETZ", "MGJYXJJE", "EPSJB", "ZCFZL",
              "YSZKYYSR", "BPS"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_balance(code: str, size: int = 4) -> pd.DataFrame:
    """资产负债表（季频）：商誉、货币资金、短期借款、总资产、负债、应收、存货。"""
    cols = ("SECUCODE,REPORT_DATE,GOODWILL,MONETARYFUNDS,SHORT_LOAN,TOTAL_ASSETS,"
            "TOTAL_LIABILITIES,ACCOUNTS_RECE,NOTE_RECE,OTHER_RECE,INVENTORY,"
            "TOTAL_CURRENT_ASSETS,TOTAL_PARENT_EQUITY")
    df = _f10_finance("RPT_F10_FINANCE_GBALANCE", code, cols, size)
    for c in ["GOODWILL", "MONETARYFUNDS", "SHORT_LOAN", "TOTAL_ASSETS", "TOTAL_LIABILITIES",
              "ACCOUNTS_RECE", "NOTE_RECE", "OTHER_RECE", "INVENTORY", "TOTAL_CURRENT_ASSETS",
              "TOTAL_PARENT_EQUITY"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_income(code: str, size: int = 4) -> pd.DataFrame:
    """利润表（季频，累计口径）：归母/扣非归母、扣非同比、投资收益、公允价值变动。

    这两个字段是识别「利润不是主营来的」唯一官方口径：
    归母同比会被低基数/一次性损益放大（歌华有线归母 +7146%，投资收益 1.33 亿 > 归母 1.24 亿）。
    只看同比/ROE 的阈值规则永远发现不了这种口径失效，必须把扣非和投资口径喂给判断层。
    """
    cols = ("SECUCODE,REPORT_DATE,REPORT_TYPE,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,"
            "DEDUCT_PARENT_NETPROFIT,DEDUCT_PARENT_NETPROFIT_YOY,INVEST_INCOME,"
            "FAIRVALUE_CHANGE_INCOME")
    df = _f10_finance("RPT_F10_FINANCE_GINCOME", code, cols, size)
    for c in ["TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT",
              "DEDUCT_PARENT_NETPROFIT_YOY", "INVEST_INCOME", "FAIRVALUE_CHANGE_INCOME"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_kline_close(code: str, beg: str, end: str) -> pd.Series:
    """拉单只个股日线收盘价（前复权，只取日期+收盘，轻量）。返回 index=date 的 close Series。"""
    market = "1" if code.startswith(("6", "9")) else "0"
    data = _get_json(KLINE_URL, {
        "secid": f"{market}.{code}", "klt": 101, "fqt": 1, "beg": beg, "end": end,
        "fields1": "f1,f2,f3,f4,f5,f6", "fields2": "f51,f53",
    }, alt_urls=KLINE_MIRRORS).get("data")
    if not data or not data.get("klines"):
        return pd.Series(dtype=float)
    rows = [k.split(",") for k in data["klines"]]
    s = pd.Series({r[0]: float(r[1]) for r in rows})
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def fetch_pool_closes(codes: list[str], beg: str, end: str,
                      concurrency: int = 8, deadline: float | None = 240.0) -> dict[str, pd.Series]:
    """并发抓取一批股票的历史收盘价。返回 {code: close_Series}，失败/退市股缺席。

    deadline: 整体耗时熔断（秒）。东财 push2his 故障时单只 20s 超时×4 次重试，
    全市场 3500+ 只逐只磨会卡数小时。到点立即停止，用已抓到的部分返回
    （未启动的任务取消），其余低波因子在 compute_factors 里自动回退当日振幅代理。
    """
    import concurrent.futures as cf
    out: dict[str, pd.Series] = {}
    ex = cf.ThreadPoolExecutor(max_workers=concurrency)
    try:
        fut = {ex.submit(fetch_kline_close, c, beg, end): c for c in codes}
        t0 = time.time()
        # 带超时的 as_completed：到点立刻熔断，不等 in-flight 请求超时。
        # timeout=None 会被最慢的 future 拖住，熔断永不触发（对应下方 TimeoutError 兜底）。
        remaining = (deadline - (time.time() - t0)) if deadline is not None else None
        for f in cf.as_completed(fut, timeout=remaining):
            c = fut[f]
            try:
                s = f.result()
                if not s.empty:
                    out[c] = s
            except Exception:
                pass
            if deadline is not None and (time.time() - t0) > deadline:
                print(f"[kline] 已达 {deadline:.0f}s 整体熔断，覆盖 {len(out)}/{len(codes)} 只，"
                      f"其余走当日振幅代理…", file=sys.stderr)
                break
    except cf.TimeoutError:
        # 兜底：理论上上面的 deadline 会先触发
        print(f"[kline] 熔断，覆盖 {len(out)}/{len(codes)} 只…", file=sys.stderr)
    finally:
        # 取消排队中未启动的任务；in-flight 的在进程退出时由 Python 兜底 join
        ex.shutdown(wait=False, cancel_futures=True)
    return out


def fetch_pool_turnovers(codes: list[str], beg: str, end: str,
                         concurrency: int = 8, deadline: float | None = 240.0,
                         window: int = 20) -> dict[str, float]:
    """并发抓取一批股票的历史换手率 N 日均值。返回 {code: turnover_mean_pct}。

    东财日 K 线 fields2 含 f61(换手率%)。与 fetch_pool_closes 同模式：
    deadline 整体熔断、未启动任务取消、失败/退市股缺席（缺失 code 的流动性
    因子在 compute_factors 里回退当日换手，再缺归 0 中性）。
    """
    import concurrent.futures as cf
    out: dict[str, float] = {}
    ex = cf.ThreadPoolExecutor(max_workers=concurrency)
    try:
        fut = {ex.submit(fetch_kline, c, beg, end): c for c in codes}
        t0 = time.time()
        remaining = (deadline - (time.time() - t0)) if deadline is not None else None
        for f in cf.as_completed(fut, timeout=remaining):
            c = fut[f]
            try:
                k = f.result()
                if not k.empty and "turnover" in k.columns:
                    s = pd.to_numeric(k["turnover"], errors="coerce").dropna().tail(window)
                    if len(s) >= 5:
                        out[c] = float(s.mean())
            except Exception:
                pass
            if deadline is not None and (time.time() - t0) > deadline:
                print(f"[turnover] 已达 {deadline:.0f}s 整体熔断，覆盖 {len(out)}/{len(codes)} 只，"
                      f"其余走当日换手代理…", file=sys.stderr)
                break
    except cf.TimeoutError:
        print(f"[turnover] 熔断，覆盖 {len(out)}/{len(codes)} 只…", file=sys.stderr)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return out


def fetch_pool_kline_stats(codes: list[str], beg: str, end: str,
                           concurrency: int = 8, deadline: float | None = 240.0,
                           window: int = 20) -> dict[str, dict]:
    """一次抓取同时得到收盘价序列与 N 日换手均值：{code: {"close": Series, "turnover20": float}}。

    为什么合并：波动率因子要 close、流动性因子要 turnover20，两者来自同一个 K 线接口。
    旧实现调两次（fetch_pool_closes + fetch_pool_turnovers）= 全市场请求数翻倍、两套
    deadline 各自熔断，还会出现"波动率全覆盖但换手率只覆盖一半"的半残状态。

    容错沿用：整体 deadline 熔断（带 timeout 的 as_completed）、未启动任务取消、
    单只失败只丢这一只；缺失 code 的因子在 factors.standardize 里归 0（中性）。
    """
    import concurrent.futures as cf
    out: dict[str, dict] = {}

    def _parse(k: pd.DataFrame | None) -> dict | None:
        """单只 K 线 → {close, turnover20, turnover5, amt20, absr20}；坏数据返回 None。"""
        try:
            if k is None or k.empty or "close" not in k.columns:
                return None
            close = pd.to_numeric(k["close"], errors="coerce")
            close.index = pd.to_datetime(k["date"], errors="coerce")
            close = close.dropna()
            kf = pd.to_numeric(k.get("turnover"), errors="coerce").dropna()
            rec: dict = {"close": close.sort_index()}
            # 换手率 20 日均值（流动性约束）+ 5 日均值（热度信号）；≥5 根才算
            if len(kf) >= 5:
                rec["turnover20"] = float(kf.tail(window).mean())
                rec["turnover5"] = float(kf.tail(5).mean())
            # 20 日均成交额（元）：结构化流动性口径，权威门槛用（min_amount）。
            # 盘中 K 线最后一根是"今日部分成交"，计入会系统性低估 → 剔除当日 bar；
            # 新股历史不足 5 根不给值（下游视为未知→保留，不用盘中速率猜）。
            amt = pd.to_numeric(k.get("amount"), errors="coerce")
            if amt is not None and amt.notna().sum() >= 5:
                days = pd.to_datetime(k["date"], errors="coerce").dt.date
                today = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).date()
                hist = amt[amt.notna().values & (days < today).values]
                if len(hist) >= 5:
                    rec["amt20"] = float(hist.tail(window).mean())
            # 20 日日均|日收益|（%）：暴涨暴跌剔除（InStock 低ATR成长口径）
            r = close.pct_change().dropna().abs() * 100.0
            if len(r) >= 10:
                rec["absr20"] = float(r.tail(window).mean())
            return rec
        except Exception:
            return None

    ex = cf.ThreadPoolExecutor(max_workers=concurrency)
    t0 = time.time()
    try:
        fut = {ex.submit(fetch_kline, c, beg, end): c for c in codes}
        remaining = (deadline - (time.time() - t0)) if deadline is not None else None
        for f in cf.as_completed(fut, timeout=remaining):
            c = fut[f]
            rec = _parse(f.result() if not f.exception() else None)
            if rec:
                out[c] = rec
            if deadline is not None and (time.time() - t0) > deadline:
                print(f"[kline] 已达 {deadline:.0f}s 整体熔断，覆盖 {len(out)}/{len(codes)} 只，"
                      f"其余走缺失中性…", file=sys.stderr)
                break
    except cf.TimeoutError:
        print(f"[kline] 熔断，覆盖 {len(out)}/{len(codes)} 只…", file=sys.stderr)
    finally:
        # 取消排队中未启动的任务；in-flight 的在进程退出时由 Python 兜底 join
        ex.shutdown(wait=False, cancel_futures=True)
    # 补一轮（2026-12 附加①）：主循环跑完（或整体熔断）后，对缺失的票再抓一次。
    # 东财连接重置按主机分别发生，第二轮换个时间点常能补上；12-10 实测单轮覆盖 72%→89%，
    # 28% 的票 turnover20/ret_120 缺失会让流动性约束与 12-1 动量静默失效。
    # 补抓有独立预算（不要求主循环还有剩余时间）——熔断往往正是因为有票卡住，
    # 若只在"还有余量"时才补，恰恰是覆盖率最低的时候补不上。
    missing = [c for c in codes if c not in out]
    for rnd in (1, 2):
        if not missing:
            break
        retry_budget = max(150.0, (deadline or 0) * 0.6)
        print(f"[kline] 补抓第 {rnd} 轮：缺口 {len(missing)} 只（预算 {retry_budget:.0f}s）…",
              file=sys.stderr)
        ex2 = cf.ThreadPoolExecutor(max_workers=max(4, int(concurrency * 0.8)))
        try:
            fut2 = {ex2.submit(fetch_kline, c, beg, end): c for c in missing}
            for f in cf.as_completed(fut2, timeout=retry_budget):
                try:
                    rec = _parse(f.result())
                except Exception:
                    rec = None
                if rec:
                    out[fut2[f]] = rec
        except cf.TimeoutError:
            pass
        finally:
            ex2.shutdown(wait=False, cancel_futures=True)
        still = [c for c in missing if c not in out]
        print(f"[kline] 补抓第 {rnd} 轮后覆盖 {len(out)}/{len(codes)} 只", file=sys.stderr)
        if len(still) >= len(missing):   # 一轮没补上任何票 → 源在挂，别再耗
            break
        missing = still
    return out


def fetch_top_holders(code: str, size: int = 20) -> pd.DataFrame:
    """十大股东（含是否新进 HOLDER_NEW）。取多期用于比较新增。"""
    data = _get_json(F10_URL, {
        "reportName": "RPT_F10_EH_HOLDERS", "columns": "ALL",
        "filter": f'(SECUCODE="{secu_code(code)}")',
        "pageNumber": 1, "pageSize": size,
        "sortTypes": "-1", "sortColumns": "END_DATE",
        "source": "HSF10", "client": "PC",
    }).get("result")
    rows = (data or {}).get("data") or []
    return pd.DataFrame(rows)
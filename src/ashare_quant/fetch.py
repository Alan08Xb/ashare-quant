"""数据抓取：东方财富公开接口（无需 token）。"""

from __future__ import annotations

import os
import random
import re
import sys
import threading
import time
import datetime as dt
from http.client import RemoteDisconnected
from typing import Any
from urllib.parse import urlsplit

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
# 腾讯前复权日线（K 线备用源；东财限封家用 IP 时兜底，只需 close/volume）
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
# 个股财务指标（datacenter，F10）
F10_URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# ---- 东财 push2 系接口的 IP 级限流（2026-12-27 实测；akshare 2026-10-30 同款记录）----
# push2 / push2his / push2delay / push2ex 及 N.push2 编号镜像：短时间请求略多就
# 直接掐断 TCP（RemoteDisconnected / curl 000）。社区实测「翻页约 5 页即被封」，
# 首次约 5 分钟恢复，反复触发后 40 分钟以上；**等待期间重试只会延长封禁**。
# 因此三件事：① 识别到就抛 Push2RateLimitError，不重试、不换镜像；
# ② 所有请求过全局限速闸（HTTP_MIN_INTERVAL，默认 0.3s 间隔）；
# ③ 外层（nas_cron.sh）遇限流冷却 5 分钟 / 30 分钟后再试，别 45s 硬撞。
PUSH2_HOST_RE = re.compile(r"^(?:\d+\.)?push2(?:his|ex|delay)?\.eastmoney\.com$")
RATE_LIMIT_MSG = (
    "东财 push2 行情接口限流（IP 级反爬：服务端直接断开连接）。等待期间重试只会延长封禁；"
    "首次约 5 分钟恢复，反复触发后需 40 分钟以上。"
)


class Push2RateLimitError(RuntimeError):
    """东财 push2 系接口把当前 IP 限流了（不是瞬时网络抖动，重试只会更糟）。"""


def _host_of(url: str) -> str:
    try:
        return urlsplit(url).hostname or ""
    except Exception:
        return ""


def _closed_without_response(exc: BaseException) -> bool:
    """异常链里是否有「服务端没响应就断连」：RemoteDisconnected / ConnectionResetError。"""
    stack, seen = [exc], set()
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, (RemoteDisconnected, ConnectionResetError)):
            return True
        stack.extend(a for a in getattr(e, "args", ()) if isinstance(a, BaseException))
        for x in (getattr(e, "__cause__", None), getattr(e, "__context__", None)):
            if x is not None:
                stack.append(x)
    return False


# 全局限速闸：任意两个外部请求之间至少间隔 HTTP_MIN_INTERVAL 秒（默认 0.3s≈3.3 req/s）。
_LIMIT_LOCK = threading.Lock()
_LIMIT_LAST = 0.0


def _min_interval() -> float:
    try:
        return max(0.0, float(os.environ.get("HTTP_MIN_INTERVAL", "0.3")))
    except ValueError:
        return 0.3


def _throttle() -> None:
    global _LIMIT_LAST
    gap = _min_interval()
    if gap <= 0:
        return
    with _LIMIT_LOCK:
        wait = _LIMIT_LAST + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _LIMIT_LAST = time.time()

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
        _throttle()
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
            # 东财 push2 系「服务端没响应就断连」= IP 被限流（不是瞬时抖动）：
            # 立刻抛出、不重试不换镜像——重试只会延长封禁。
            if PUSH2_HOST_RE.match(_host_of(base)) and _closed_without_response(e):
                raise Push2RateLimitError(f"{RATE_LIMIT_MSG}（{_host_of(base)}）") from e
            last = e
            wait = min(1.5 * (i + 1), 6.0)
        if deadline is not None and time.time() - t0 > deadline:
            break
        if i < attempts - 1:
            time.sleep(wait + random.uniform(0, 1.0))   # 加抖动，避免与东财限流同频撞击
    if last is not None:
        raise last
    raise RuntimeError("unreachable")


def fetch_snapshot(fs: str, fields: list[str], page_size: int = 500,
                   page_delay: float | None = None) -> pd.DataFrame:
    """拉取全市场当日快照，返回已重命名的 DataFrame（未清洗）。

    2026-12-27 东财 push2 限流改造（见 Push2RateLimitError）：
      ① 页大小 100 → page_size（默认 500；服务端若把 pz 截断，按实际返回条数当页大小继续翻页）
         ——翻页数 56 → ≤12，请求数直接降一个量级；
      ② 翻页间隔 page_delay（默认 SNAPSHOT_PAGE_DELAY=1.0s，旧 0.3s）；
      ③ 每页重试 8 次 × 10 镜像 → 3 次（限流会立刻抛、根本不进重试）。
    """
    fld = ",".join(fields)
    rows: list[dict] = []
    page = 1
    per_page = max(1, int(page_size))
    if page_delay is None:
        try:
            page_delay = max(0.0, float(os.environ.get("SNAPSHOT_PAGE_DELAY", "1.0")))
        except ValueError:
            page_delay = 1.0
    total = None
    while True:
        try:
            payload = _get_json(CLIST_URL, {
                "pn": page, "pz": per_page, "po": 1, "np": 1, "fltt": 2, "invt": 2,
                "fid": "f3", "fs": fs, "fields": fld,
            }, retries=3, alt_urls=CLIST_MIRRORS + [CLIST_URL_ALT], deadline=90)
        except Push2RateLimitError:
            raise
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
        if page == 1 and len(diff) < per_page and (total is None or total > len(diff)):
            per_page = len(diff)   # 服务端把 pz 截断了（实测上限 100）
        if total is not None and len(rows) >= total:
            break
        page += 1
        if page_delay:
            time.sleep(page_delay)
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


def fetch_kline(code: str, beg: str, end: str, market: str = None,
                deadline: float | None = None, retries: int = 1) -> pd.DataFrame:
    """拉取单只个股日 K 线（前复权）。beg/end 格式 YYYYMMDD。

    2026-12-19：必须带 deadline 与 retries=1（逐镜像各试一次）。
    旧实现 retries=4 × 10 个镜像 = 40 次尝试、每次 timeout=20s + 退避 → 单只失败票
    最坏十几分钟，10 个抓取线程被死票占死，全市场覆盖卡在 65%、pull 拖到 23~43 分钟。
    """
    if market is None:
        market = "1" if code.startswith(("6", "9")) else "0"
    secid = f"{market}.{code}"
    data = _get_json(KLINE_URL, {
        "secid": secid, "klt": 101, "fqt": 1, "beg": beg, "end": end,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
    }, retries=retries, alt_urls=KLINE_MIRRORS, deadline=deadline).get("data")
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


def _rec_stats(close: pd.Series, turnover: pd.Series | None = None,
               amount: pd.Series | None = None, window: int = 20) -> dict | None:
    """同一套前复权日线（index=交易日 Timestamp）→ K 线统计记录。

    {close: Series, turnover20, turnover5, amt20, absr20}；数据不足返回 None。
    东财 / baostock / 腾讯 三个源都统一走这里，保证口径一致：
      - turnover20/5：≥5 根才算；amt20 剔除当日 bar（盘中当日 K 线是部分成交会低估）；
      - absr20：20 日日均|日收益|（%），≥10 根才算。
    """
    try:
        close = pd.to_numeric(pd.Series(close), errors="coerce")
        close = close[close.notna() & close.index.notna()]
        if close.empty:
            return None
        rec: dict = {"close": close.sort_index()}
        if turnover is not None:
            kf = pd.to_numeric(pd.Series(turnover), errors="coerce").dropna()
            if len(kf) >= 5:
                rec["turnover20"] = float(kf.tail(window).mean())
                rec["turnover5"] = float(kf.tail(5).mean())
        if amount is not None:
            amt = pd.to_numeric(pd.Series(amount), errors="coerce").dropna()
            if len(amt) >= 5:
                today = pd.Timestamp(dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).date())
                hist = amt[amt.index < today]
                if len(hist) >= 5:
                    rec["amt20"] = float(hist.tail(window).mean())
        r = rec["close"].pct_change().dropna().abs() * 100.0
        if len(r) >= 10:
            rec["absr20"] = float(r.tail(window).mean())
        return rec
    except Exception:
        return None


def _bs_symbol(code: str) -> str:
    """baostock 代码前缀：6/9→sh，4/8→bj，其余→sz。"""
    c = str(code).zfill(6)
    if c.startswith(("6", "9")):
        return "sh." + c
    if c.startswith(("4", "8")):
        return "bj." + c
    return "sz." + c


def fetch_bs_kline_stats(code: str, beg: str, end: str, window: int = 20) -> dict | None:
    """备用 K 线源①baostock（前复权日线含 turn/amount → 换手/amt20 精确）。

    登录失败/无数据/异常一律返回 None（绝不外抛）。串行 ~0.23 s/只。
    """
    try:
        from . import baostock_src as bsrc
        bs = bsrc._session()
        b = dt.datetime.strptime(str(beg), "%Y%m%d").strftime("%Y-%m-%d")
        e = dt.datetime.strptime(str(end), "%Y%m%d").strftime("%Y-%m-%d")
        rs = bs.query_history_k_data_plus(
            _bs_symbol(code), "date,close,amount,turn",
            start_date=b, end_date=e, frequency="d", adjustflag="2")
        rows = bsrc._iter_rows(rs)
        if not rows:
            return None
        df = pd.DataFrame(rows)
        idx = pd.to_datetime(df["date"], errors="coerce")
        return _rec_stats(
            pd.Series(pd.to_numeric(df["close"], errors="coerce").values, index=idx),
            pd.Series(pd.to_numeric(df["turn"], errors="coerce").values, index=idx),
            pd.Series(pd.to_numeric(df["amount"], errors="coerce").values, index=idx),
            window)
    except Exception:
        return None


def fetch_tencent_kline(code: str, beg: str, end: str, timeout: float = 8.0) -> pd.DataFrame:
    """备用 K 线源②腾讯前复权日线（快，仅 close/volume；无换手/成交额）。

    返回列 date/open/close/high/low/volume(手)，只保留 [beg, end] 内；失败返回空表。
    腾讯 qfqday 行顺序：date, open, close, high, low, volume（已实测与 baostock 对得上）。
    """
    c = str(code).zfill(6)
    sym = (("sh" if c.startswith(("6", "9")) else ("bj" if c.startswith(("4", "8")) else "sz")) + c)
    try:
        r = requests.get(TENCENT_KLINE_URL, params={"param": f"{sym},day,,,330,qfq"},
                         headers={"User-Agent": UA}, timeout=timeout)
        r.raise_for_status()
        d = (r.json().get("data") or {}).get(sym) or {}
        rows = d.get("qfqday") or d.get("day") or []
        lo = pd.to_datetime(str(beg), format="%Y%m%d", errors="coerce")
        hi = pd.to_datetime(str(end), format="%Y%m%d", errors="coerce")
        recs = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
            t = pd.to_datetime(row[0], errors="coerce")
            if pd.isna(t) or (pd.notna(lo) and t < lo) or (pd.notna(hi) and t > hi):
                continue
            recs.append({"date": t, "open": row[1], "close": row[2], "high": row[3],
                         "low": row[4], "volume": row[5]})
        if not recs:
            return pd.DataFrame()
        out = pd.DataFrame(recs)
        for col in ("open", "close", "high", "low", "volume"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        return out.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def fetch_pool_kline_stats(codes: list[str], beg: str, end: str,
                           concurrency: int = 8, deadline: float | None = 240.0,
                           window: int = 20,
                           call_deadline: float | None = 8.0,
                           bs_budget: float = 300.0,
                           use_fallback: bool = True,
                           info: dict | None = None) -> dict[str, dict]:
    """一次抓取同时得到收盘价序列与 N 日换手均值：{code: {"close": Series, "turnover20": float}}。

    K 线源链（2026-12-19 起）：东财（主，镜像轮换）→ baostock（换手/amt20 精确，串行
    ~0.23s/只，受 bs_budget 整体预算约束）→ 腾讯前复权日线（快，只有 close/volume →
    波动率/动量/absr20 可用，换手/amt20 仍缺）。东财对家用出口 IP 会阵发限封（全镜像
    0.1s RST），单源覆盖曾掉到 20%~65%，必须多源兜底。
    每只东财请求带 call_deadline（默认 8s，逐镜像各试 1 次）——旧实现无 deadline、
    40 次重试，单只死票能卡十几分钟，把整轮抓取拖死。

    info（可选 dict）：回填 {"by_source": {eastmoney/baostock/tencent: n},
    "covered": n, "total": n, "elapsed_s": 秒}，供 meta 记录与报告披露。
    """
    import concurrent.futures as cf
    out: dict[str, dict] = {}
    src: dict[str, str] = {}
    t0 = time.time()

    def _parse(k: pd.DataFrame | None) -> dict | None:
        """东财 K 线 DataFrame → _rec_stats。坏数据返回 None。"""
        try:
            if k is None or k.empty or "close" not in k.columns:
                return None
            idx = pd.to_datetime(k["date"], errors="coerce")
            turn = pd.to_numeric(k.get("turnover"), errors="coerce") if "turnover" in k.columns else None
            amt = pd.to_numeric(k.get("amount"), errors="coerce") if "amount" in k.columns else None
            close = pd.Series(pd.to_numeric(k["close"], errors="coerce").values, index=idx)
            if turn is not None:
                turn = pd.Series(turn.values, index=idx)
            if amt is not None:
                amt = pd.Series(amt.values, index=idx)
            return _rec_stats(close, turn, amt, window)
        except Exception:
            return None

    def _add(c: str, rec: dict | None, s: str) -> None:
        if rec and c not in out:
            out[c] = rec
            src[c] = s

    ex = cf.ThreadPoolExecutor(max_workers=concurrency)
    try:
        fut = {ex.submit(fetch_kline, c, beg, end, None, call_deadline, 1): c for c in codes}
        remaining = (deadline - (time.time() - t0)) if deadline is not None else None
        n_fail = 0
        n_rl = 0
        # 东财整片限封时每只票要耗满 call_deadline（8s）才判死：前 20 只全失败即可判
        # "源头被限封"，提前退出主循环（不然 2955 只白耗 360s 才熔断，挤占备用源预算）。
        abort_after = max(20, int(concurrency) * 2)
        rl_abort = max(4, int(concurrency))
        for f in cf.as_completed(fut, timeout=remaining):
            c = fut[f]
            try:
                ex_ = f.exception() if f.done() else None
            except Exception:
                ex_ = None
            try:
                rec = _parse(f.result() if ex_ is None else None)
            except Exception:
                rec = None
            _add(c, rec, "eastmoney")
            if isinstance(ex_, Push2RateLimitError):
                # 限流不是抖动：别把剩余几千只挨个撞一遍（每只都要过限速闸），
                # 直接停手交备用源。
                n_rl += 1
                if n_rl >= rl_abort:
                    print(f"[kline] 东财 push2 限流（连续 {n_rl} 只）→ 停止主循环，"
                          f"已覆盖 {len(out)}/{len(codes)}，转备用源…", flush=True)
                    break
            if not rec:
                n_fail += 1
            if not out and n_fail >= abort_after:
                print(f"[kline] 东财前 {n_fail} 只全失败 → 判为限封，提前结束主循环，"
                      f"转备用源…", flush=True)
                break
            if deadline is not None and (time.time() - t0) > deadline:
                print(f"[kline] 已达 {deadline:.0f}s 整体熔断，覆盖 {len(out)}/{len(codes)} 只，"
                      f"其余走备用源/缺失中性…", flush=True)
                break
    except cf.TimeoutError:
        print(f"[kline] 熔断，覆盖 {len(out)}/{len(codes)} 只…", flush=True)
    finally:
        # 取消排队中未启动的任务；in-flight 的在进程退出时由 Python 兜底 join
        ex.shutdown(wait=False, cancel_futures=True)

    # 补一轮：东财连接重置按主机分别发生，换个时间点常能补上一部分。
    # 2026-12-19：主循环一只都没成功 = 源头整片被限封 → 不再空跑两轮补抓（白耗 7 分钟）。
    missing = [c for c in codes if c not in out]
    if missing and out:
        for rnd in (1, 2):
            if not missing:
                break
            retry_budget = max(150.0, (deadline or 0) * 0.6)
            print(f"[kline] 补抓第 {rnd} 轮：缺口 {len(missing)} 只（预算 {retry_budget:.0f}s）…",
                  flush=True)
            ex2 = cf.ThreadPoolExecutor(max_workers=max(4, int(concurrency * 0.8)))
            try:
                fut2 = {ex2.submit(fetch_kline, c, beg, end, None, call_deadline, 1): c for c in missing}
                for f in cf.as_completed(fut2, timeout=retry_budget):
                    c2 = fut2[f]
                    try:
                        rec = _parse(f.result())
                    except Exception:
                        rec = None
                    _add(c2, rec, "eastmoney")
            except cf.TimeoutError:
                pass
            finally:
                ex2.shutdown(wait=False, cancel_futures=True)
            still = [c for c in missing if c not in out]
            print(f"[kline] 补抓第 {rnd} 轮后覆盖 {len(out)}/{len(codes)} 只", flush=True)
            if len(still) >= len(missing):   # 一轮没补上任何票 → 源在挂，别再耗
                break
            missing = still

    # ---- 备用源① baostock：换手/amt20 精确；串行，受整体预算约束 ----
    missing = [c for c in codes if c not in out]
    if missing and use_fallback:
        from . import baostock_src as _bsrc
        t_bs = time.time()
        n_bs0 = len(out)
        if getattr(_bsrc, "_login_failed", None):
            print(f"[kline] baostock 登录此前已失败（{_bsrc._login_failed}），跳过", flush=True)
        elif bs_budget and bs_budget > 0:
            print(f"[kline] baostock 补抓 {len(missing)} 只（预算 {bs_budget:.0f}s，串行）…", flush=True)
            for c in missing:
                if (time.time() - t_bs) > bs_budget:
                    print(f"[kline] baostock 达预算，已补 {len(out) - n_bs0} 只", flush=True)
                    break
                if getattr(_bsrc, "_login_failed", None):
                    break
                _add(c, fetch_bs_kline_stats(c, beg, end, window), "baostock")
        missing = [c for c in codes if c not in out]
        print(f"[kline] baostock 后覆盖 {len(out)}/{len(codes)} 只（补上 {len(out) - n_bs0} 只）",
              flush=True)

    # ---- 备用源② 腾讯：快，只有 close/volume → 波动率/动量/absr20 ----
    if missing and use_fallback:
        n_tx0 = len(out)
        ex3 = cf.ThreadPoolExecutor(max_workers=max(4, int(concurrency * 0.8)))
        try:
            fut3 = {ex3.submit(fetch_tencent_kline, c, beg, end): c for c in missing}
            try:
                for f in cf.as_completed(fut3, timeout=120):
                    c = fut3[f]
                    try:
                        k = f.result()
                    except Exception:
                        k = None
                    if k is None or k.empty:
                        continue
                    kk = k.set_index("date")
                    _add(c, _rec_stats(kk["close"], None, None, window), "tencent")
            except cf.TimeoutError:
                pass
        finally:
            ex3.shutdown(wait=False, cancel_futures=True)
        print(f"[kline] 腾讯后覆盖 {len(out)}/{len(codes)} 只（补上 {len(out) - n_tx0} 只）",
              flush=True)

    elapsed = time.time() - t0
    by_src = {"eastmoney": sum(1 for v in src.values() if v == "eastmoney"),
              "baostock": sum(1 for v in src.values() if v == "baostock"),
              "tencent": sum(1 for v in src.values() if v == "tencent")}
    print(f"[kline] 完成 覆盖 {len(out)}/{len(codes)} 只 · 东财 {by_src['eastmoney']} / "
          f"baostock {by_src['baostock']} / 腾讯 {by_src['tencent']} · 用时 {elapsed:.0f}s", flush=True)
    if len(out) < 0.9 * len(codes):
        print(f"[kline] !! 覆盖 {len(out) / max(1, len(codes)):.0%} < 90%：缺 K 线的票 "
              f"turnover20/ret_120 缺失（见 KLINE_REQUIRED / 报告红条）", flush=True)
    if info is not None:
        info.clear()
        info.update({"by_source": by_src, "covered": len(out), "total": len(codes),
                     "elapsed_s": round(elapsed, 1)})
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
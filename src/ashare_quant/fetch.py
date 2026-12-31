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
# 腾讯前复权日线（旧接口，只有 close/volume；保留给 fetch_tencent_kline 用）
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
# 腾讯新 K 线接口（2026-12-28 实测）：行 = [date, open, close, high, low, volume(手),
# {}, turnover%, amount(万元)]，换手与成交额都在，可完全替代东财 push2his。
# 两个域名行为一致、WAF 计数各自独立：web.ifzq.gtimg.cn 8 线程连发 ~60 发后被
# 腾讯 WAF 打 501（JS challenge，>10 分钟不放），同一时刻 proxy.finance.qq.com 仍 200。
# → 必须双域名轮换 + 节流（默认 0.25s/发 ≈4 req/s），命中 501 把该域名拉黑冷却。
TENCENT_NEWKLINE_URLS = (
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
    "https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get",
)
# 腾讯批量实时行情（2026-12-28 实测：5585 只 19 请求 8.1s，无需 Referer/cookie，GBK）
TENCENT_QUOTE_URL = "https://qt.gtimg.cn/q="
# 新浪日 K 线（K 线第二源）：只有 day/open/high/low/close/volume(股) —— 换手用
# volume/流通股本 算（实测 000001 12-25 0.4128% vs baostock 0.4127%），成交额用
# volume×close 近似；实测 8 线程 160 只 6.9s 全 200（~23 req/s）。
SINA_KLINE_URL = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
                  "CN_MarketData.getKLineData")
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


# ====================== 腾讯 + 东财 datacenter 拼装快照（2026-12-28） ======================
# 背景：NAS 家宽出口被东财 push2 系 IP 级限流（12-24 起每天失败）。clist 需要的
# 实时行情字段改从腾讯批量行情拿，行业/估值从 datacenter RPT_VALUEANALYSIS_DET 拿
# （实测 BOARD_NAME 与 clist f100 2473/2473 完全一致），财务从 pit 面板（CPD+BALANCE）
# 拿，上市日从 RPT_F10_ORG_BASICINFO 拿（只拉近 400 天新股，1 页）。
# 全程 0 次 push2 请求。字段名/量纲与 fetch_snapshot(clist) 完全对齐，下游零改动。


class SourceBlockedError(RuntimeError):
    """数据源被反爬/WAF 拦截（不是瞬时抖动，重试只会更糟）。"""


def tencent_symbol(code: str) -> str:
    """6 位代码 → 腾讯符号：920xxx/4/8 开头=北交所(bj)，6/9=沪(sh)，其余=深(sz)。"""
    c = str(code).zfill(6)
    if c.startswith("920") or c.startswith(("4", "8")):
        return "bj" + c
    if c.startswith(("6", "9")):
        return "sh" + c
    return "sz" + c


def _is_a_code(code: str, incl_bj: bool = False) -> bool:
    """沪深 A 股代码（0/3/6 开头）；incl_bj 时含北交所（4/8/920 开头）。"""
    c = str(code)
    if not (len(c) == 6 and c.isdigit()):
        return False
    if c[0] in "036":
        return True
    return bool(incl_bj) and (c.startswith("920") or c[0] in "48")


# 腾讯行情字段下标（qt.gtimg.cn 的 ~ 分隔串，88 段）
_TX_Q = {"name": 1, "code": 2, "price": 3, "prev_close": 4, "time": 30, "pct": 32,
         "high": 33, "low": 34, "volume": 36, "amount_wan": 37, "turnover": 38,
         "pe_ttm": 39, "amplitude": 43, "floatcap_yi": 44, "mktcap_yi": 45,
         "pb": 46, "pe_dyn": 52}


def parse_tencent_quote(text: str) -> pd.DataFrame:
    """解析 qt.gtimg.cn 批量行情文本 → DataFrame（列名/量纲对齐 clist）。"""
    recs: list[dict] = []
    for line in str(text).split(";"):
        if '="' not in line:
            continue
        raw = line.split('="', 1)[1].strip().strip('"')
        v = raw.split("~")
        if len(v) < 54:
            continue
        g = _TX_Q
        recs.append({
            "code": str(v[g["code"]]).zfill(6),
            "name": str(v[g["name"]]).strip(),
            "price": v[g["price"]],
            "prev_close": v[g["prev_close"]],
            "pct": v[g["pct"]],
            "amplitude": v[g["amplitude"]],
            "turnover": v[g["turnover"]],
            "pe": v[g["pe_dyn"]],                 # 东财 f9 同为「市盈率(动态)」
            "vol_ratio": v[g["volume"]],          # 占位，下面用 49 段覆盖
            "pb": v[g["pb"]],
            "mktcap": v[g["mktcap_yi"]],
            "floatcap": v[g["floatcap_yi"]],
            "amount": v[g["amount_wan"]],
            "_vr": v[49] if len(v) > 49 else "",
        })
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame(recs)
    for c in ("price", "prev_close", "pct", "amplitude", "turnover", "pe", "pb", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["vol_ratio"] = pd.to_numeric(df["_vr"], errors="coerce")
    df["mktcap"] = pd.to_numeric(df["mktcap"], errors="coerce") * 1e8     # 亿 → 元
    df["floatcap"] = pd.to_numeric(df["floatcap"], errors="coerce") * 1e8  # 亿 → 元
    df["amount"] = df["amount"] * 1e4                                    # 万元 → 元
    df = df.drop(columns=["_vr"])
    return df


def fetch_quote_tencent(codes: list[str], batch: int = 300, timeout: float = 20.0,
                        pause: float = 0.15) -> pd.DataFrame:
    """腾讯批量实时行情（300 只/次，无需 cookie）。5585 只 ≈ 19 请求 / 8s。"""
    out: list[pd.DataFrame] = []
    batch = max(1, int(batch))
    for i in range(0, len(codes), batch):
        chunk = [str(c).zfill(6) for c in codes[i:i + batch]]
        url = TENCENT_QUOTE_URL + ",".join(tencent_symbol(c) for c in chunk)
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
            r.raise_for_status()
            txt = r.content.decode("gbk", "ignore")
        except Exception as e:
            print(f"  !! 腾讯行情批次 {i // batch + 1} 失败（{type(e).__name__}: {e}）",
                  file=sys.stderr)
            continue
        df = parse_tencent_quote(txt)
        if not df.empty:
            out.append(df)
        if pause:
            time.sleep(pause)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True).drop_duplicates("code", keep="last")


_EMDC_VAL_COLS = ("SECURITY_CODE,SECURITY_NAME_ABBR,BOARD_NAME,CLOSE_PRICE,TRADE_DATE,"
                  "TOTAL_MARKET_CAP,NOTLIMITED_MARKETCAP_A,FREE_SHARES_A,PE_TTM,PB_MRQ")


def fetch_emdc_valuation(lookback: int = 12, deadline: float = 90.0,
                         total_deadline: float = 300.0) -> pd.DataFrame:
    """东财 datacenter 全市场每日估值/行业表（RPT_VALUEANALYSIS_DET），取最近交易日。

    实测：按 TRADE_DATE 过滤 5585 行 / 12 页 × 500（2026-12-25）；BOARD_NAME 与 clist
    f100 行业 2473/2473 完全一致（含『银行Ⅱ』写法，不要 strip Ⅱ）。盘中没有当日行 →
    从今天往前逐日探测，直到某天 ≥1000 行。不用 push2，不会被 IP 级限流。
    """
    from .flows import _dc_pages
    today = dt.date.today()
    t0 = time.time()
    for off in range(max(1, int(lookback))):
        if time.time() - t0 > total_deadline:     # 整表预算：datacenter 挂了别一天天磨
            break
        day = today - dt.timedelta(days=off)
        ds = day.isoformat()
        try:
            rows = _dc_pages("RPT_VALUEANALYSIS_DET", _EMDC_VAL_COLS,
                             f"(TRADE_DATE='{ds}')", deadline=min(90.0, deadline))
        except Exception as e:
            print(f"  !! datacenter 估值表 {ds} 失败（{type(e).__name__}: {e}）", file=sys.stderr)
            continue
        if len(rows) >= 1000:
            df = pd.DataFrame(rows)
            df["trade_date"] = ds
            print(f"  估值/行业表：交易日 {ds}，{len(df)} 行", file=sys.stderr)
            return df
    return pd.DataFrame()


def fetch_emdc_recent_ipos(days: int = 400, deadline: float = 60.0) -> dict[str, str]:
    """近 days 天新上市的股票 → {code: YYYYMMDD}（RPT_F10_ORG_BASICINFO，1 页）。

    只需要覆盖 min_listing_days(180) 门槛内的次新；老股不返回 → ipo_date 留 NaN
    （clean_universe: NaN 视为非次新放行，与 clist 缺 f26 时行为一致）。
    实测 LISTING_DATE>='2026-03-01' → 347 行 1 页。
    """
    from .flows import _dc_pages, _d2s
    since = (dt.date.today() - dt.timedelta(days=int(days))).isoformat()
    try:
        rows = _dc_pages("RPT_F10_ORG_BASICINFO",
                         "SECURITY_CODE,LISTING_DATE",
                         f"(LISTING_DATE>='{since}')", max_pages=6,
                         deadline=min(60.0, deadline))
    except Exception as e:
        print(f"  !! datacenter 上市日表失败（{type(e).__name__}: {e}），ipo_date 留空",
              file=sys.stderr)
        return {}
    out: dict[str, str] = {}
    for r in rows or []:
        c = str(r.get("SECURITY_CODE") or "").strip()
        d = _d2s(r.get("LISTING_DATE"))
        if c and d:
            out[c.zfill(6)] = d.replace("-", "")
    return out


def _fundamentals_asof(cfg, day: str | None = None) -> pd.DataFrame:
    """PIT 财务面板 → 每只票最新一期（报告期 ≤ day）的 roe/净利/负债等（列名对齐 clist）。"""
    from . import pit
    fin = pit.load_fin_hist(cfg)
    if fin is None or fin.empty or "code" not in fin.columns:
        return pd.DataFrame()
    f = fin.copy()
    f["code"] = f["code"].astype(str).str.zfill(6)
    f["report_date"] = pd.to_datetime(f.get("report_date"), errors="coerce")
    if day:
        cut = pd.to_datetime(str(day), format="%Y%m%d", errors="coerce")
        if pd.notna(cut):
            f = f[f["report_date"].isna() | (f["report_date"] <= cut)]
    f = f.sort_values(["code", "report_date"]).groupby("code").tail(1)
    keep = [c for c in ("code", "roe", "np_yoy", "revenue_yoy", "gross_margin",
                        "net_profit", "revenue", "debt", "total_assets")
            if c in f.columns]
    out = f[keep].copy()
    for c in keep[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def fetch_snapshot_composite(cfg, day: str | None = None,
                             fast: bool = False) -> pd.DataFrame:
    """不碰 push2 的全市场快照：腾讯实时行情 + datacenter 行业 + PIT 财务 + 上市日。

    返回列与 fetch_snapshot(clist) 一一对应（量纲一致）：
      行情  price pct amount(元) amplitude turnover pe vol_ratio prev_close
            mktcap(元) floatcap(元) pb name
      行业  industry（RPT_VALUEANALYSIS_DET.BOARD_NAME）
      财务  roe np_yoy revenue_yoy gross_margin net_profit revenue debt total_assets
      其它  ret_60/ret_ytd 置 NaN（pull 侧用 K 线收盘序列补 ret_60）、ipo_date
    额外附带 float_shares（流通股本，供新浪 K 线算换手用）——下游不认识会忽略。
    """
    val = fetch_emdc_valuation(lookback=(4 if fast else 12),
                               deadline=(45.0 if fast else 90.0),
                               total_deadline=(90.0 if fast else 300.0))
    if val.empty or len(val) < 1000:
        raise RuntimeError("datacenter 估值/行业表为空（RPT_VALUEANALYSIS_DET 拿不到）")
    v = pd.DataFrame({
        "code": val["SECURITY_CODE"].astype(str).str.zfill(6),
        "val_name": val.get("SECURITY_NAME_ABBR", pd.Series(dtype=str)).astype(str),
        "industry": val.get("BOARD_NAME", pd.Series(dtype=str)).astype(str).str.strip(),
        "float_shares": pd.to_numeric(val.get("FREE_SHARES_A"), errors="coerce"),
    })
    v = v[v["code"].map(lambda c: _is_a_code(c, getattr(cfg, "incl_bj", False)))]
    v = v.drop_duplicates("code")
    print(f"  拼装快照：估值/行业池 {len(v)} 只，拉腾讯批量行情…", file=sys.stderr)
    q = fetch_quote_tencent(v["code"].tolist())
    if q.empty:
        raise RuntimeError("腾讯批量行情为空（qt.gtimg.cn 不通？）")
    m = v.merge(q, on="code", how="inner", suffixes=("_val", ""))
    # 名称用行情的（最新简称，含 ST/*ST 前缀，clean_universe 靠它剔 ST）
    m["name"] = m["name"].where(m["name"].notna() & (m["name"].astype(str) != ""),
                                m["val_name"])
    fin = _fundamentals_asof(cfg, day)
    if not fin.empty:
        m = m.merge(fin, on="code", how="left")
    for c in ("roe", "np_yoy", "revenue_yoy", "gross_margin", "net_profit", "revenue",
              "debt", "total_assets"):
        if c not in m.columns:
            m[c] = np.nan
    ipos = fetch_emdc_recent_ipos()
    m["ipo_date"] = m["code"].map(ipos) if ipos else np.nan
    m["ret_60"] = np.nan
    m["ret_ytd"] = np.nan
    cols = ["code", "name", "price", "pct", "amount", "amplitude", "turnover", "pe",
            "vol_ratio", "pb", "mktcap", "floatcap", "prev_close", "industry",
            "roe", "np_yoy", "revenue_yoy", "gross_margin", "net_profit", "revenue",
            "debt", "total_assets", "ret_60", "ret_ytd", "ipo_date", "float_shares"]
    out = m[cols].copy()
    out["code"] = out["code"].astype(str).str.zfill(6)
    print(f"  拼装快照完成：{len(out)} 只（无 push2 请求）", file=sys.stderr)
    return out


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


# ---------- 腾讯 newfqkline / 新浪日 K（2026-12-28 起 K 线主源，push2his 降为末位） ----------

_TX_HOST_BLOCKED: dict[str, float] = {}
_TX_WAF_LOCK = threading.Lock()
_KLINE_LOCK = threading.Lock()
_KLINE_LAST: dict[str, float] = {}


def _kline_gap(name: str) -> float:
    """各 K 线源的最小请求间隔（秒）：腾讯默认 0.25s≈4 req/s（WAF 阈值未知，保守）；
    新浪默认 0.04s（实测 8 线程 23 req/s 无封）。"""
    spec = {"tencent": ("KLINE_TX_MIN_INTERVAL", 0.25),
            "sina": ("KLINE_SINA_MIN_INTERVAL", 0.04)}.get(name)
    if not spec:
        return 0.0
    try:
        return max(0.0, float(os.environ.get(spec[0], spec[1])))
    except ValueError:
        return float(spec[1])


def _kline_throttle(name: str) -> None:
    gap = _kline_gap(name)
    if gap <= 0:
        return
    with _KLINE_LOCK:
        wait = _KLINE_LAST.get(name, 0.0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _KLINE_LAST[name] = time.time()


def _tx_waf_cooldown() -> float:
    try:
        return max(30.0, float(os.environ.get("TENCENT_WAF_COOLDOWN", "900")))
    except ValueError:
        return 900.0


def _tx_newkline_host() -> str | None:
    """挑一个不在 WAF 冷却期的腾讯 K 线域名；全在冷却 → None。"""
    now = time.time()
    with _TX_WAF_LOCK:
        for host in TENCENT_NEWKLINE_URLS:
            if _TX_HOST_BLOCKED.get(host, 0.0) <= now:
                return host
    return None


def _parse_tencent_kline_rows(rows, beg: str, end: str) -> pd.DataFrame:
    """腾讯 newfqkline 行 → DataFrame(date/open/close/high/low/volume/turnover/amount/...)。

    行 = [date, open, close, high, low, volume(手), {除权信息}, turnover%, amount(万元)]，
    第 6 段是 dict（不是数字）、老行可能只有 6 段 → 换手/成交额缺失置 NaN。
    """
    lo = pd.to_datetime(str(beg), format="%Y%m%d", errors="coerce")
    hi = pd.to_datetime(str(end), format="%Y%m%d", errors="coerce")
    recs = []
    for row in rows or []:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        t = pd.to_datetime(row[0], errors="coerce")
        if pd.isna(t) or (pd.notna(lo) and t < lo) or (pd.notna(hi) and t > hi):
            continue
        turn = row[7] if len(row) > 7 and not isinstance(row[7], dict) else np.nan
        amt = row[8] if len(row) > 8 and not isinstance(row[8], dict) else np.nan
        recs.append({"date": t, "open": row[1], "close": row[2], "high": row[3],
                     "low": row[4], "volume": row[5], "turnover": turn, "amount": amt})
    if not recs:
        return pd.DataFrame()
    out = pd.DataFrame(recs)
    for c in ("open", "close", "high", "low", "volume", "turnover", "amount"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["amount"] = out["amount"] * 1e4          # 万元 → 元
    out = out.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    prev = out["close"].shift(1)
    out["chg"] = out["close"] - prev
    out["pct"] = (out["close"] / prev - 1.0) * 100.0
    out["amplitude"] = (out["high"] - out["low"]) / prev * 100.0
    return out


def fetch_kline_tencent_new(code: str, beg: str, end: str, bars: int = 330,
                            timeout: float = 8.0, sym: str | None = None) -> pd.DataFrame:
    """腾讯 newfqkline 前复权日线（含换手%/成交额）。列名对齐东财 fetch_kline 的 11 列。

    双域名轮换；命中 WAF(501/403) 把该域名拉黑 TENCENT_WAF_COOLDOWN 秒并抛
    SourceBlockedError（调用方据此熔断该源）。全部失败返回空表。
    """
    sym = sym or tencent_symbol(code)
    last: Exception | None = None
    tried = 0
    host_n = len(TENCENT_NEWKLINE_URLS)
    while tried < host_n + 1:
        host = _tx_newkline_host()
        if host is None:
            if tried == 0:
                raise SourceBlockedError("腾讯 K 线域名全部处于 WAF 冷却期")
            break
        tried += 1
        _kline_throttle("tencent")
        try:
            r = requests.get(host, params={"param": f"{sym},day,,,{int(bars)},qfq"},
                             headers={"User-Agent": UA}, timeout=timeout)
        except Exception as e:
            last = e
            continue
        body = (r.text or "")[:400]
        if r.status_code in (403, 501) or "waf.tencent.com" in body:
            with _TX_WAF_LOCK:
                _TX_HOST_BLOCKED[host] = time.time() + _tx_waf_cooldown()
            last = SourceBlockedError(
                f"腾讯 K 线 WAF 拦截 {_host_of(host)}（HTTP {r.status_code}），"
                f"冷却 {_tx_waf_cooldown():.0f}s")
            continue
        if r.status_code != 200:
            last = RuntimeError(f"腾讯 K 线 HTTP {r.status_code}")
            continue
        try:
            j = r.json()
        except Exception as e:
            last = e
            continue
        d = (j.get("data") or {}).get(sym) or {}
        rows = d.get("qfqday") or d.get("day") or []
        return _parse_tencent_kline_rows(rows, beg, end)
    if isinstance(last, SourceBlockedError):
        raise last
    if last is not None:
        print(f"  !! 腾讯 K 线 {code} 失败（{type(last).__name__}: {last}）", file=sys.stderr)
    return pd.DataFrame()


def _kline_df_to_rec(k: pd.DataFrame | None, window: int = 20) -> dict | None:
    """任意来源 K 线 DataFrame（date/close/[turnover]/[amount]）→ _rec_stats 记录。"""
    try:
        if k is None or k.empty or "close" not in k.columns:
            return None
        idx = pd.to_datetime(k["date"], errors="coerce")
        close = pd.Series(pd.to_numeric(k["close"], errors="coerce").values, index=idx)
        turn = None
        if "turnover" in k.columns:
            turn = pd.Series(pd.to_numeric(k["turnover"], errors="coerce").values, index=idx)
        amt = None
        if "amount" in k.columns:
            amt = pd.Series(pd.to_numeric(k["amount"], errors="coerce").values, index=idx)
        return _rec_stats(close, turn, amt, window)
    except Exception:
        return None


def fetch_tencent_kline_stats(code: str, beg: str, end: str, window: int = 20) -> dict | None:
    """腾讯 newfqkline → _rec_stats（换手/amt20 精确）。被 WAF 拦时抛 SourceBlockedError。"""
    try:
        k = fetch_kline_tencent_new(code, beg, end, bars=330)
    except SourceBlockedError:
        raise
    except Exception:
        return None
    return _kline_df_to_rec(k, window)


def fetch_kline_sina(code: str, beg: str, end: str, datalen: int = 400,
                     timeout: float = 8.0) -> pd.DataFrame:
    """新浪日 K（只有 date/open/high/low/close/volume(股)）；失败返回空表。"""
    sym = tencent_symbol(code)
    try:
        r = requests.get(SINA_KLINE_URL, params={"symbol": sym, "scale": 240, "ma": "no",
                                                 "datalen": int(datalen)},
                         headers={"User-Agent": UA}, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return pd.DataFrame()
    if not data:
        return pd.DataFrame()
    try:
        out = pd.DataFrame(data).rename(columns={"day": "date"})
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        for c in ("open", "high", "low", "close", "volume"):
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
        lo = pd.to_datetime(str(beg), format="%Y%m%d", errors="coerce")
        hi = pd.to_datetime(str(end), format="%Y%m%d", errors="coerce")
        if pd.notna(lo):
            out = out[out["date"] >= lo]
        if pd.notna(hi):
            out = out[out["date"] <= hi]
        return out.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def fetch_sina_kline_stats(code: str, beg: str, end: str, window: int = 20,
                           shares: float | None = None) -> dict | None:
    """新浪日 K → _rec_stats：换手=volume(股)/流通股本*100；成交额≈volume×close。

    实测 000001 2026-12-25：volume/流通股本 = 0.4128% vs baostock 0.4127%；
    成交额是估值（VWAP≈close 偏差 ~1%），amt20 只看量级，不影响门槛判定。
    """
    try:
        k = fetch_kline_sina(code, beg, end)
        if k is None or k.empty:
            return None
        idx = k["date"]
        vol = pd.to_numeric(k["volume"], errors="coerce")
        close = pd.to_numeric(k["close"], errors="coerce")
        turn = None
        try:
            sh = float(shares) if shares is not None else 0.0
        except (TypeError, ValueError):
            sh = 0.0
        if sh > 0:
            turn = pd.Series((vol / sh * 100.0).values, index=idx)
        amt = pd.Series((vol * close).values, index=idx)
        return _rec_stats(pd.Series(close.values, index=idx), turn, amt, window)
    except Exception:
        return None


def fetch_eastmoney_kline_stats(code: str, beg: str, end: str, window: int = 20,
                                deadline: float = 8.0) -> dict | None:
    """东财 push2his → _rec_stats（末位源；限流时抛 Push2RateLimitError）。"""
    k = fetch_kline(code, beg, end, None, deadline, 1)
    return _kline_df_to_rec(k, window)


def fetch_kline_auto(code: str, beg: str, end: str, bars: int = 600,
                     timeout: float = 8.0) -> pd.DataFrame:
    """深检/单只 K 线：腾讯 newfqkline 优先 → 东财 push2his 兜底（列对齐 11 列）。"""
    try:
        k = fetch_kline_tencent_new(code, beg, end, bars=bars, timeout=timeout)
        if k is not None and not k.empty:
            return k
    except SourceBlockedError:
        pass
    except Exception:
        pass
    try:
        return fetch_kline(code, beg, end, deadline=timeout, retries=1)
    except Exception:
        return pd.DataFrame()


def fetch_pool_kline_stats(codes: list[str], beg: str, end: str,
                           concurrency: int = 8, deadline: float | None = 240.0,
                           window: int = 20,
                           call_deadline: float | None = 8.0,
                           bs_budget: float = 300.0,
                           use_fallback: bool = True,
                           info: dict | None = None,
                           src_order: list[str] | str | None = None,
                           shares: dict | None = None) -> dict[str, dict]:
    """一次抓取同时得到收盘价序列与 N 日换手均值：{code: {"close": Series, "turnover20": float}}。

    K 线源链（2026-12-28 起首批：不再依赖 push2；可用 KLINE_SRC_ORDER 覆盖顺序）：
      ① 腾讯 newfqkline：close/turnover/amount 都有，双域名轮换 + 4 req/s 节流（WAF 熔断）
      ② 新浪日 K：close+volume(股) → 换手=volume/流通股本、成交额≈volume×close
      ③ baostock：精确但串行 0.3s/只（并发会被拒登 → 只能兜底）
      ④ 东财 push2his：家用出口 IP 已被 IP 级限流，只放末位
    每源失败连续 N 只 / 达本段预算 / 命中 WAF/限流 → 立即切下一个源。
    shares: {code: 流通股本}（新浪算换手用，来自 datacenter 估值表 FREE_SHARES_A）。

    info（可选 dict）：回填 {"by_source": {tencent/sina/baostock/eastmoney: n},
    "covered": n, "total": n, "elapsed_s": 秒}，供 meta 记录与报告披露。
    """
    import concurrent.futures as cf
    out: dict[str, dict] = {}
    src: dict[str, str] = {}
    t0 = time.time()
    if isinstance(src_order, str):
        order = [s.strip().lower() for s in src_order.split(",") if s.strip()]
    elif src_order:
        order = [str(s).strip().lower() for s in src_order if str(s).strip()]
    else:
        order = [s.strip().lower() for s in
                 (os.environ.get("KLINE_SRC_ORDER")
                  or "tencent,sina,baostock,eastmoney").split(",") if s.strip()]
    if not use_fallback:
        order = order[:1]
    conc = max(1, int(concurrency))
    cd = 8.0 if call_deadline is None else float(call_deadline)

    def _add(c: str, rec: dict | None, s: str) -> None:
        if rec and c not in out:
            out[c] = rec
            src[c] = s

    def _missing() -> list[str]:
        return [c for c in codes if c not in out]

    def _left() -> float | None:
        return None if deadline is None else max(0.0, deadline - (time.time() - t0))

    def _phase(name: str, fn, budget: float | None, abort_fails: int = 0,
               workers: int | None = None) -> None:
        miss = _missing()
        if not miss:
            return
        t_ph = time.time()
        n0 = len(out)
        consec = 0
        ex = cf.ThreadPoolExecutor(max_workers=max(1, int(workers or conc)))
        try:
            fut = {ex.submit(fn, c): c for c in miss}
            try:
                for f in cf.as_completed(fut, timeout=budget):
                    c = fut[f]
                    rec = None
                    exc: Exception | None = None
                    try:
                        rec = f.result()
                    except Exception as e:
                        exc = e
                    if isinstance(exc, (SourceBlockedError, Push2RateLimitError)):
                        print(f"[kline] {name} 被拦截（{exc}）→ 停用该源，"
                              f"已覆盖 {len(out)}/{len(codes)}", flush=True)
                        break
                    _add(c, rec, name)
                    if rec:
                        consec = 0
                    else:
                        consec += 1
                        if abort_fails and consec >= abort_fails and len(out) == n0:
                            print(f"[kline] {name} 连续 {consec} 只失败 → 提前结束该源，"
                                  f"已覆盖 {len(out)}/{len(codes)}", flush=True)
                            break
                    if budget is not None and (time.time() - t_ph) > budget:
                        print(f"[kline] {name} 达本段预算 {budget:.0f}s，"
                              f"已覆盖 {len(out)}/{len(codes)}", flush=True)
                        break
            except cf.TimeoutError:
                print(f"[kline] {name} 超时（预算 {budget:.0f}s），"
                      f"已覆盖 {len(out)}/{len(codes)}", flush=True)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    abort_n = max(20, conc * 3)
    sh_map = shares or {}
    for name in order:
        miss = _missing()
        if not miss:
            break
        left = _left()
        if left is not None and left <= 5:
            print(f"[kline] 整体预算耗尽（{deadline:.0f}s），停止后续源", flush=True)
            break
        if name == "tencent":
            # 实测吞吐 ~2.5-3 只/s（0.25s 节流 + 腾讯并发限速，并发 4→8 不增反降），
            # 3506 只需 ~1200s → 给整段预算的 85%，剩下的才交给新浪
            budget = None if left is None else left * 0.85
            _phase("tencent",
                   lambda c: fetch_tencent_kline_stats(c, beg, end, window),
                   budget, abort_fails=abort_n)
        elif name == "sina":
            budget = None if left is None else left * 0.7
            _phase("sina",
                   lambda c: fetch_sina_kline_stats(c, beg, end, window, sh_map.get(c)),
                   budget, abort_fails=abort_n)
        elif name == "baostock":
            from . import baostock_src as _bsrc
            if getattr(_bsrc, "_login_failed", None):
                print(f"[kline] baostock 登录此前已失败（{_bsrc._login_failed}），跳过",
                      flush=True)
                continue
            if not bs_budget or bs_budget <= 0:
                continue
            print(f"[kline] baostock 补抓 {len(miss)} 只（预算 {bs_budget:.0f}s，串行）…",
                  flush=True)
            t_bs = time.time()
            n_bs0 = len(out)
            for c in miss:
                if (time.time() - t_bs) > bs_budget:
                    print(f"[kline] baostock 达预算，已补 {len(out) - n_bs0} 只", flush=True)
                    break
                if getattr(_bsrc, "_login_failed", None):
                    break
                _add(c, fetch_bs_kline_stats(c, beg, end, window), "baostock")
            print(f"[kline] baostock 后覆盖 {len(out)}/{len(codes)} 只"
                  f"（补上 {len(out) - n_bs0} 只）", flush=True)
        elif name == "eastmoney":
            budget = left if left is not None else 300.0
            _phase("eastmoney",
                   lambda c: fetch_eastmoney_kline_stats(c, beg, end, window, cd),
                   budget, abort_fails=max(20, conc * 2))
        else:
            print(f"[kline] 未知源 '{name}'，跳过", flush=True)

    elapsed = time.time() - t0
    by_src = {n: sum(1 for v in src.values() if v == n)
              for n in ("tencent", "sina", "baostock", "eastmoney")}
    print(f"[kline] 完成 覆盖 {len(out)}/{len(codes)} 只 · 腾讯 {by_src['tencent']} / "
          f"新浪 {by_src['sina']} / baostock {by_src['baostock']} / "
          f"东财 {by_src['eastmoney']} · 用时 {elapsed:.0f}s", flush=True)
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
"""P5（2026-12-27）：东财 push2 系 IP 级限流（RemoteDisconnected）识别 + 全局限速 + --day。

背景：12-24/25 起东财快照全失败（RemoteDisconnected）；实测重启路由器换出口 IP 后
东财立刻 200，跑一次 56 页快照（每页重试 8×10 镜像）后又被封。akshare 2026-10-30 笔记：
「翻页约 5 页即被封，首封约 5 分钟恢复，反复触发 40 分钟以上；等待期间重试只会延长
封禁」。故：① push2 断连=限流 → 立刻抛 Push2RateLimitError、不重试不换镜像；
② 全局限速 HTTP_MIN_INTERVAL；③ 快照页大小 100→500、翻页间隔 1s、重试 3；
④ pull 支持 --day。
"""

from __future__ import annotations

import time
from http.client import RemoteDisconnected

import pytest
import requests
from urllib3.exceptions import ProtocolError

from ashare_quant import fetch, pull
from ashare_quant.config import Config


def _aborted() -> requests.exceptions.ConnectionError:
    return requests.exceptions.ConnectionError(
        ProtocolError("Connection aborted.",
                      RemoteDisconnected("Remote end closed connection without response")))


def test_closed_without_response_detects_wrapped():
    assert fetch._closed_without_response(_aborted()) is True
    assert fetch._closed_without_response(requests.exceptions.ConnectTimeout("t")) is False


def test_push2_disconnect_raises_ratelimit_without_retry(monkeypatch):
    """push2 主机断连 = 限流：只请求 1 次就抛 Push2RateLimitError，绝不换镜像重试。"""
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise _aborted()

    monkeypatch.setattr(fetch.requests, "get", boom)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(fetch.Push2RateLimitError):
        fetch._get_json("https://push2.eastmoney.com/api/qt/clist/get",
                        {"pn": 1}, retries=4,
                        alt_urls=["https://1.push2.eastmoney.com/api/qt/clist/get"], deadline=90)
    assert calls["n"] == 1


def test_non_push2_disconnect_still_retries(monkeypatch):
    """非 push2 主机（如 datacenter）的连接失败仍按重试处理（las 一次异常抛出）。"""
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise _aborted()

    monkeypatch.setattr(fetch.requests, "get", boom)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(requests.exceptions.ConnectionError):
        fetch._get_json("https://datacenter.eastmoney.com/x", {"a": 1}, retries=2)
    assert calls["n"] == 2


def test_throttle_enforces_min_interval(monkeypatch):
    monkeypatch.setenv("HTTP_MIN_INTERVAL", "0.08")
    fetch._LIMIT_LAST = 0.0
    t0 = time.time()
    fetch._throttle()
    fetch._throttle()
    assert time.time() - t0 >= 0.07


def test_snapshot_page_size_and_cap_fallback(monkeypatch):
    """页大小请求 500；服务端截断到 100 条时按真实条数继续翻页，总行数不丢。"""
    monkeypatch.setenv("HTTP_MIN_INTERVAL", "0")
    seen = []

    def fake_get_json(url, params, **kw):
        seen.append(params["pz"])
        pn, pz = params["pn"], params["pz"]
        eff = min(pz, 100)      # 模拟服务端 pz 上限 100
        total = 250
        start = (pn - 1) * eff
        n = max(0, min(eff, total - start))
        diff = [{"f12": f"{start + i:06d}", "f14": "x"} for i in range(n)]
        return {"data": {"total": total, "diff": diff}}

    monkeypatch.setattr(fetch, "_get_json", fake_get_json)
    df = fetch.fetch_snapshot("m:0+t:6", ["f12", "f14"], page_size=500, page_delay=0)
    assert len(df) == 250
    assert seen == [500, 100, 100]     # 第 1 页被截断成 100 → 后续按 100 翻


def test_snapshot_propagates_ratelimit(monkeypatch):
    monkeypatch.setenv("HTTP_MIN_INTERVAL", "0")

    def boom(url, params, **kw):
        raise fetch.Push2RateLimitError("limit")

    monkeypatch.setattr(fetch, "_get_json", boom)
    with pytest.raises(fetch.Push2RateLimitError):
        fetch.fetch_snapshot("m:0+t:6", ["f12"], page_delay=0)


def test_eastmoney_snapshot_no_retry_on_ratelimit(monkeypatch):
    cfg = Config()
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise fetch.Push2RateLimitError("limit")

    monkeypatch.setattr(pull, "fetch_snapshot", boom)
    with pytest.raises(fetch.Push2RateLimitError):
        pull._eastmoney_snapshot(cfg)
    assert calls["n"] == 1          # 旧实现会 4 次重试 × 45s


def test_pull_bad_day_returns_2(capsys):
    cfg = Config()
    assert pull.pull(cfg, day="2026-12-25") == 2
    assert "格式错误" in capsys.readouterr().err


def test_pull_accepts_day_param():
    import inspect
    sig = inspect.signature(pull.pull)
    assert "day" in sig.parameters and sig.parameters["day"].default is None

"""推送每日选股结果到飞书（自定义机器人 Webhook）。

飞书卡片 markdown 元素**不支持表格语法**（`| a | b |` 会按普通文本错行）。
所以这里用飞书卡片的原生结构化组件排版：
  - `table`       渲染 Top 股票表格（列对齐、不换行、可横向滚动）
  - `column_set`  把深度校验买点排成多列网格
  - AI 解读等自由文本用 `markdown` 组件
  - 注意：标题/表格各字段内容里**不要带换行**，否则仍会错行。

用法：
  1. 飞书群 设置→群机器人→自定义机器人，复制 Webhook
  2. 设环境变量 FEISHU_WEBHOOK（GitHub Actions 里放 Secret）
  3. python -m ashare_quant feishu
"""

from __future__ import annotations

import json
import os
import sys
import time

import requests

from .config import Config

# ---- 选股结果表 ----
# 排名 | 代码 | 名称 | 行业 | 现价 | 今涨跌 | 60日涨幅 | ROE% | 净利同比 | 毛利率 | PE | PB | 流通市值 | 换手 | 精调分 | 因子分
_SEL_COLUMNS = [
    {"name": "rank", "display_name": "排名", "width": "auto", "data_type": "text"},
    {"name": "code", "display_name": "代码", "width": "auto", "data_type": "text"},
    {"name": "name", "display_name": "名称", "width": "auto", "data_type": "text"},
    {"name": "industry", "display_name": "行业", "width": "auto", "data_type": "text"},
    {"name": "price", "display_name": "现价", "width": "auto", "data_type": "text"},
    {"name": "pct", "display_name": "今涨跌", "width": "auto", "data_type": "text"},
    {"name": "ret_60", "display_name": "60日涨幅", "width": "auto", "data_type": "text"},
    {"name": "roe", "display_name": "ROE%", "width": "auto", "data_type": "text"},
    {"name": "np_yoy", "display_name": "净利同比", "width": "auto", "data_type": "text"},
    {"name": "gross_margin", "display_name": "毛利率", "width": "auto", "data_type": "text"},
    {"name": "pe", "display_name": "PE", "width": "auto", "data_type": "text"},
    {"name": "pb", "display_name": "PB", "width": "auto", "data_type": "text"},
    {"name": "floatcap", "display_name": "流通市值", "width": "auto", "data_type": "text"},
    {"name": "turnover", "display_name": "换手", "width": "auto", "data_type": "text"},
    # 行序按 score_adj（精调分）排，纯因子分 score 同时展示，避免“排名1 综合分比排名3 还低”的观感矛盾
    {"name": "score_adj", "display_name": "精调分", "width": "auto", "data_type": "text"},
    {"name": "score", "display_name": "因子分", "width": "auto", "data_type": "text"},
]
_SEL_KEYS = ["rank", "code", "name", "industry", "price", "pct", "ret_60", "roe",
             "np_yoy", "gross_margin", "pe", "pb", "floatcap", "turnover",
             "score_adj", "score"]

# ---- 深度校验表 ----
# 代码 | 名称 | 建议买入 | 止损参考 | 20日线 | 30日主力成本 | 筹码调整 | 规则建议 | 信号徽章
_DEEP_COLUMNS = [
    {"name": "code", "display_name": "代码", "width": "auto", "data_type": "text"},
    {"name": "name", "display_name": "名称", "width": "auto", "data_type": "text"},
    {"name": "buy", "display_name": "建议买入", "width": "auto", "data_type": "text"},
    {"name": "stop", "display_name": "止损参考", "width": "auto", "data_type": "text"},
    {"name": "ma20", "display_name": "20日线", "width": "auto", "data_type": "text"},
    {"name": "main_cost", "display_name": "30日主力成本", "width": "auto", "data_type": "text"},
    {"name": "chip_adj", "display_name": "筹码调整", "width": "auto", "data_type": "text"},
    {"name": "rec", "display_name": "规则建议", "width": "auto", "data_type": "text"},
    {"name": "badges", "display_name": "信号徽章", "width": "auto", "data_type": "text"},
]
_DEEP_KEYS = ["code", "name", "buy", "stop", "ma20", "main_cost", "chip_adj", "rec", "badges"]


def _num(v, fmt="{:.1f}"):
    """把值格式化成字符串；None/NaN → '—'。"""
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f != f:  # NaN
        return "—"
    return fmt.format(f)


def _fmt_pct(v):
    """涨幅格式：正负号 + 保留两位。"""
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f != f:
        return "—"
    return f"{f:+.2f}%"


def _fmt_sel(t: dict, key: str) -> str:
    """选股结果表单元格格式化。"""
    if key == "rank":
        return _num(t.get("rank"), "{:.0f}")
    if key in ("pct", "ret_60", "np_yoy"):
        return _fmt_pct(t.get(key))
    if key == "price":
        return _num(t.get(key), "{:.2f}")
    if key == "pb":
        return _num(t.get(key), "{:.2f}")
    if key in ("roe", "gross_margin", "turnover"):
        return _num(t.get(key), "{:.1f}")
    if key == "floatcap":
        fc = t.get("floatcap")
        return _num((fc / 1e8) if fc else None, "{:.0f}亿")
    if key in ("pe", "score", "score_adj"):
        return _num(t.get(key), "{:.2f}" if key in ("score", "score_adj") else "{:.1f}")
    return str(t.get(key, "") or "")


def _badges_short(badges: str, max_len: int = 72) -> str:
    """精简信号徽章：保留头 2 个 + 尾 2 个，中间用 … 概括（徽章多且长，飞书窄屏易换行）。"""
    if not badges:
        return "—"
    parts = [p.strip() for p in badges.split("|") if p.strip()]
    if not parts:
        return "—"
    if len(parts) <= 3:
        return "、".join(parts)
    head, tail = parts[:2], parts[-2:]
    joined = "、".join(head + ["…"] + tail)
    return joined if len(joined) <= max_len else "、".join(head + tail)


def _fmt_deep(d: dict) -> dict:
    """深度校验表单元格格式化。"""
    return {
        "code": str(d.get("code", "")),
        "name": str(d.get("name", "")),
        "buy": _num(d.get("buy"), "{:.2f}"),
        "stop": _num(d.get("stop"), "{:.2f}"),
        "ma20": _num(d.get("ma20"), "{:.2f}"),
        "main_cost": _num(d.get("main_cost"), "{:.2f}"),
        "chip_adj": _num(d.get("chip_adj"), "{:+.2f}"),
        "rec": str(d.get("rec", "")),
        "badges": _badges_short(str(d.get("badges", ""))),
    }


def build_card(top: list[dict], meta: dict, backtest: dict, deep: list[dict],
               ai_text: str = "", page_url: str = "", n: int = 30) -> list:
    """构造飞书卡片 elements 列表。"""
    bt = backtest or {}

    # ---- 顶部：股票池 + 自我检验摘要 ----
    lines = [f"**股票池**：{meta.get('universe', '—')}"]
    if meta.get("degraded"):
        lines.append("⚠️ **今日东财接口异常，数据已降级**（新浪源）：行业/动量等字段缺失，"
                     "综合分不具可比性，深度校验可能缺失。仅供参考。")
    if bt.get("ok"):
        lines.append(
            f"**自我检验**：分组差 {_num(bt.get('spread_mean'), '{:.2%}')} · "
            f"RankIC {_num(bt.get('ic_mean'), '{:.3f}')} · ICIR "
            f"{_num(bt.get('icir'), '{:.2f}')} · 多头占优 {_num(bt.get('hit_rate'), '{:.0%}')}")
    elif bt.get("days"):
        lines.append(f"**自我检验**：历史快照 {int(bt['days'])} 个交易日，继续积累中…")
    elements = [{"tag": "markdown", "content": "\n".join(lines)}]

    # ---- 选股结果表 ----
    sel_rows = [{k: _fmt_sel(t, k) for k in _SEL_KEYS} for t in top[:n]]
    elements.append({
        "tag": "table",
        "page_size": 10,
        "row_height": "low",
        "columns": _SEL_COLUMNS,
        "rows": sel_rows,
    })

    # ---- 深度校验表 ----
    deep_map = {str(d.get("code")): d for d in deep if d} if deep else {}
    deep_rows = []
    for t in top[:n]:
        d = deep_map.get(str(t.get("code")))
        if d:
            deep_rows.append(_fmt_deep(d))
    if deep_rows:
        elements.append({"tag": "markdown",
                         "content": "**深度校验（买入 / 止损 / 筹码 / 建议 / 信号）**"})
        elements.append({
            "tag": "table",
            "page_size": 10,
            "row_height": "low",
            "columns": _DEEP_COLUMNS,
            "rows": deep_rows,
        })

    # ---- AI 解读（自由文本，markdown 即可） ----
    if ai_text:
        elements.append({"tag": "markdown",
                         "content": f"**AI 解读**\n{ai_text.strip()}"})

    # ---- 底部：报告链接 + 免责 ----
    if page_url:
        elements.append({"tag": "markdown", "content": f"📄 完整网页报告：{page_url}"})
    elements.append({"tag": "note", "elements": [{"tag": "plain_text",
                    "content": "数据来自东方财富公开接口，仅供研究参考，不构成投资建议。"}]})
    return elements


# 飞书自定义机器人卡片整包 JSON 上限 100KB（超了报 code 11246
# "card content size is over limit, the mas size is 100kb"），一次超限整条推送全丢。
# 2026-12-07 事故就是 AI 三段解读吃满 max_tokens（中文约 70KB）+ 两张表 30KB > 100KB。
# 对策：选股表与 AI 解读**分成两张卡片**发，各自单独算限额，AI 全文不再被截断。
CARD_MAX_BYTES = 95 * 1024
# 单张 AI 卡正文字符上限：中文 3 字节/字，12000 字 ≈ 35KB，远低于 100KB。
# 超过就按行拆成「AI 解读 1/2、2/2」多条，保证全文都能看到。
AI_CARD_CHARS = 12000
# 多张卡之间的间隔（秒）：同步顺序发送，群消息顺序稳定；飞书限流 100 条/分钟，2-3 条无压力。
CARD_GAP_SECONDS = 0.6


def _split_text(text: str, limit: int) -> list[str]:
    """按行把长文本切成每段 ≤ limit 字符（超长单行硬切），避免整段丢失。"""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    cur: list[str] = []
    size = 0
    for ln in text.splitlines(keepends=True):
        while len(ln) > limit:          # 极端情况：单行本身就超限，硬切
            if cur:
                parts.append("".join(cur))
                cur, size = [], 0
            parts.append(ln[:limit])
            ln = ln[limit:]
        if size + len(ln) > limit and cur:
            parts.append("".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln)
    if cur:
        parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def build_ai_card(text: str, idx: int = 1, total: int = 1) -> list:
    """AI 解读卡片的 elements（飞书 markdown 组件：标题/粗体/列表都支持）。"""
    head = "**AI 解读**" + (f"（{idx}/{total}）" if total > 1 else "")
    return [
        {"tag": "markdown", "content": head + "\n" + (text or "").strip()},
        {"tag": "note", "elements": [{"tag": "plain_text",
                                      "content": "AI 生成内容，仅供研究参考，不构成投资建议。"}]},
    ]


def build_payload(elements: list, title: str = "A股多因子选股 · 每日推送",
                  template: str = "blue") -> dict:
    """把 elements 包成 webhook 请求体。"""
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": template,
            },
            "elements": elements,
        },
    }


def payload_bytes(payload: dict) -> int:
    """请求体的 UTF-8 字节数（飞书按整包大小算限额）。"""
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def send_card(webhook: str, title: str, elements: list, template: str = "blue") -> int:
    """发一张卡片。成功返回 0，失败返回非 0。"""
    payload = build_payload(elements, title, template)
    size = payload_bytes(payload)
    if size > 100 * 1024:   # 飞书硬限，发了也是 11246，直接判失败留日志
        print(f"飞书推送跳过（{title}）：{size / 1024:.1f}KB 超过 100KB 硬限",
              file=sys.stderr)
        return 1
    try:
        r = requests.post(webhook, json=payload, timeout=30)
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        print(f"飞书推送失败（{title}）：{e}", file=sys.stderr)
        return 1
    if r.status_code == 200 and data.get("code") == 0:
        print(f"[feishu] 已发送 {title}（{size / 1024:.1f}KB）")
        return 0
    print(f"飞书推送失败（{title}）：HTTP {r.status_code} {data}", file=sys.stderr)
    return 1


def send_webhook(webhook: str, elements: list) -> int:
    """单卡发送（兼容旧调用）。"""
    return send_card(webhook, "A股多因子选股 · 每日推送", elements)


def push_latest(cfg: Config) -> int:
    webhook = os.environ.get("FEISHU_WEBHOOK", "").strip()
    if not webhook:
        print("未配置 FEISHU_WEBHOOK。请把飞书机器人 Webhook 地址设为该环境变量。",
              file=sys.stderr)
        return 3
    json_path = os.path.join(cfg.report_dir, "latest.json")
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"未找到 {json_path}，请先运行 python -m ashare_quant run。", file=sys.stderr)
        return 3

    top = data.get("top", [])
    deep = data.get("deep", [])
    meta = dict(data.get("meta", {}))
    meta["generated_date"] = (data.get("generated") or "")[:10]
    ai_text = data.get("ai", "") or ""

    # 可选：GitHub Pages 报告地址。整段 URL 建议在 GitHub Secret/变量里配置，避免手贴被转义。
    page_url = os.environ.get("PAGE_URL", "").strip()
    # 推送宽度（默认 50 = top_n）：选股表推 TOP50；深检表对 top[:n] 里 code 有 deep
    # 记录的取行（DEEP_TOP=100 全覆盖，前 50 只全有）→ TOP50 榜单 + TOP50 深检明细。
    n = int(os.environ.get("FEISHU_TOP", "50"))

    bt = data.get("backtest", {})
    rc = 0

    # 卡片 1：选股榜 + 深检明细 + 报告链接。AI 解读另起卡片，
    # 单张卡片各自 ≤ 100KB 硬限，避免再被 AI 长文拖累整条推送失败。
    card = None
    for rows in (n, min(n, 30), min(n, 20), min(n, 10)):
        els = build_card(top, meta, bt, deep, "", page_url, rows)
        size = payload_bytes(build_payload(els))
        if size <= CARD_MAX_BYTES:
            card = els
            print(f"[feishu] 选股卡 {size / 1024:.1f}KB（表格 {rows} 行）")
            break
        print(f"[feishu] 选股卡超限跳过 n={rows}：{size / 1024:.1f}KB "
              f"> {CARD_MAX_BYTES / 1024:.0f}KB", file=sys.stderr)
    if card is None:   # 极端：全都不达标就用最窄的一张
        card = build_card(top, meta, bt, deep, "", page_url, min(n, 10))
    rc |= send_card(webhook, "A股多因子选股 · 每日推送", card)

    # 卡片 2..k：AI 解读全文。按 AI_CARD_CHARS 切段（超了就 1/2、2/2），
    # 所以长文不再被截断，也不用挤进表格卡。
    if ai_text.strip():
        chunks = _split_text(ai_text, AI_CARD_CHARS)
        total = len(chunks)
        print(f"[feishu] AI 解读 {len(ai_text)} 字 → {total} 张卡片")
        for i, ch in enumerate(chunks, 1):
            if i > 1:
                time.sleep(CARD_GAP_SECONDS)
            title = "A股多因子选股 · AI 解读" + (f"（{i}/{total}）" if total > 1 else "")
            rc |= send_card(webhook, title, build_ai_card(ch, i, total),
                            template="turquoise")
    return rc


def run_cli(cfg: Config) -> None:
    sys.exit(push_latest(cfg))
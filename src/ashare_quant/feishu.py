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

from .config import Config, health_label, weights_label
from .report import universe_line

# ---- 选股结果表 ----
# 排名 | 代码 | 名称 | 行业 | 现价 | 今涨跌 | 60日涨幅 | ROE% | 净利同比 | 毛利率 | PE | PB | 流通市值 | 换手 | 精调分 | 因子分
_SEL_COLUMNS = [
    {"name": "rank", "display_name": "排名", "width": "auto", "data_type": "text"},
    {"name": "code", "display_name": "代码", "width": "auto", "data_type": "text"},
    {"name": "name", "display_name": "名称", "width": "auto", "data_type": "text"},
    {"name": "industry", "display_name": "行业", "width": "auto", "data_type": "text"},
    {"name": "price", "display_name": "现价", "width": "auto", "data_type": "text"},
    {"name": "pct", "display_name": "今涨跌", "width": "auto", "data_type": "text"},
    {"name": "limit_up", "display_name": "涨停", "width": "auto", "data_type": "text"},
    {"name": "heat", "display_name": "热度", "width": "auto", "data_type": "text"},
    {"name": "ret_60", "display_name": "60日涨幅", "width": "auto", "data_type": "text"},
    {"name": "roe", "display_name": "ROE%", "width": "auto", "data_type": "text"},
    {"name": "np_yoy", "display_name": "净利同比", "width": "auto", "data_type": "text"},
    {"name": "gross_margin", "display_name": "毛利率", "width": "auto", "data_type": "text"},
    {"name": "pe", "display_name": "PE", "width": "auto", "data_type": "text"},
    {"name": "pb", "display_name": "PB", "width": "auto", "data_type": "text"},
    {"name": "floatcap", "display_name": "流通市值", "width": "auto", "data_type": "text"},
    {"name": "turnover", "display_name": "换手", "width": "auto", "data_type": "text"},
    # 行序按 score_adj（精调分）排；展示层用 0-100 相对强度分（write_reports 生成
    # score_adj_pct/score_pct），避免"排名1 综合分比排名3 还低"的观感矛盾。
    # 旧 latest.json 无 pct 列 → _fmt_sel 回退原始 score_adj/score。
    {"name": "score_adj_pct", "display_name": "精调分(0-100)", "width": "auto", "data_type": "text"},
    {"name": "score_pct", "display_name": "因子分(0-100)", "width": "auto", "data_type": "text"},
]
_SEL_KEYS = ["rank", "code", "name", "industry", "price", "pct", "limit_up", "heat", "ret_60", "roe",
             "np_yoy", "gross_margin", "pe", "pb", "floatcap", "turnover",
             "score_adj_pct", "score_pct"]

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
    if key in ("pe", "score", "score_adj", "score_pct", "score_adj_pct"):
        # 0-100 相对强度分显示整数；旧 JSON 缺 pct 列时回退原始 z 分
        if key.endswith("_pct"):
            v = t.get(key, t.get(key[:-4]))
            return _num(v, "{:.0f}")
        return _num(t.get(key), "{:.1f}")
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
               ai_text: str = "", page_url: str = "", n: int = 30,
               *, header: bool = True, sel_table: bool = True,
               deep_table: bool = True, footer: bool = True) -> list:
    """构造飞书卡片 elements 列表。

    header/sel_table/deep_table/footer 四个开关用于「超 30KB 时拆卡」：
    选股卡 = header+sel_table+footer，深检卡 = deep_table+footer（见 plan_selection_cards）。
    """
    bt = backtest or {}
    elements: list = []

    # ---- 顶部：股票池 + 权重 + 自我检验摘要 + 健康度闸门 ----
    lines: list[str] = []
    if header:
        lines = [f"**股票池**：{universe_line(meta)}",
                 f"**因子权重**（目标方差占比）：{weights_label(meta)}"]
        if meta.get("degraded"):
            lines.append("⚠️ **今日东财接口异常，数据已降级**（新浪源）：行业/动量等字段缺失，"
                         "综合分不具可比性，深度校验可能缺失。仅供参考。")
        if bt.get("ok"):
            status, reason = health_label(bt)
            if status == "fail":
                lines.append(f"🚨 **因子方向存疑**：{reason}")
            elif status == "warn":
                lines.append(f"⚠️ **因子在拖后腿**：{reason}")
            elif status == "review":
                lines.append(f"ℹ️ {reason}")
            cmp_txt = "／".join(f"{k} {v:+.2%}" for k, v in (bt.get("cmp_excess") or {}).items()
                                if isinstance(v, (int, float)) and v == v)
            lines.append(
                f"**自我检验**：多头超额 {_num(bt.get('excess_mean'), '{:+.2%}')} "
                f"(vs {bt.get('benchmark_label') or '指数'}) · RankIC {_num(bt.get('ic_mean'), '{:+.3f}')} · "
                f"ICIR(非重叠) {_num((bt.get('horizons') or {}).get(str(bt.get('main_horizon')), {}).get('icir_nonoverlap'), '{:+.2f}')} · 多头占优 "
                f"{_num(bt.get('hit_rate'), '{:.0%}')} · 换手 {_num((bt.get('horizons') or {}).get(str(bt.get('main_horizon')), {}).get('turnover'), '{:.0%}')}"
                + (f" · 对照 {cmp_txt}" if cmp_txt else ""))
        elif bt.get("days"):
            lines.append(f"**自我检验**：历史快照 {int(bt['days'])} 个交易日，继续积累中…")
        # 成本口径 + 样本外台账：各一行（30KB 卡片上限，只放结论不放明细）
        c = bt.get("cost") or {}
        if c and isinstance(c.get("rt_bp"), (int, float)) and c["rt_bp"] == c["rt_bp"]:
            cap = c.get("capacity_10adv")
            cap_s = f" · 容量 {cap / 1e8:.2f}亿" if isinstance(cap, (int, float)) and cap == cap else ""
            lines.append(f"**成本**：往返 {c['rt_bp']:.1f}bp（资金 {c.get('aum', 0) / 1e4:.0f}万 · "
                         f"费用 {c.get('fee_rt_bp', float('nan')):.1f} + 冲击 "
                         f"{c.get('impact_rt_bp', float('nan')):.1f}）{cap_s}")
        ps = meta.get("paper") or {}
        if ps:
            if ps.get("ok"):
                t = ps.get("excess_t")
                t_s = f"{float(t):+.2f}" if isinstance(t, (int, float)) and t == t else "—"
                lines.append(f"**样本外台账**：{ps.get('settled_days')} 批已结算 · 平均超额 "
                             f"{_num(ps.get('excess_mean'), '{:+.2%}')} · 胜率 "
                             f"{_num(ps.get('excess_hit'), '{:.0%}')} · t={t_s}")
            elif ps.get("recorded_days"):
                lines.append(f"**样本外台账**：已入账 {int(ps['recorded_days'])} 批，"
                             f"满 {int(ps.get('horizon') or 0)} 个交易日后结算"
                             f"（下一结算日 {ps.get('next_settle') or '—'}）")
        elements.append({"tag": "markdown", "content": "\n".join(lines)})

    # ---- 选股结果表 ----
    if sel_table:
        sel_rows = [{k: _fmt_sel(t, k) for k in _SEL_KEYS} for t in top[:n]]
        elements.append({
            "tag": "table",
            "page_size": 10,
            "row_height": "low",
            "columns": _SEL_COLUMNS,
            "rows": sel_rows,
        })

    # ---- 深度校验表 ----
    if deep_table:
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
    if footer:
        if page_url:
            elements.append({"tag": "markdown", "content": f"📄 完整网页报告：{page_url}"})
        elements.append({"tag": "note", "elements": [{"tag": "plain_text",
                        "content": "数据来自东方财富公开接口，仅供研究参考，不构成投资建议。"}]})
    return elements


def plan_selection_cards(top: list[dict], meta: dict, backtest: dict, deep: list[dict],
                         page_url: str, n: int,
                         title: str = "A股多因子选股 · 每日推送") -> list[tuple[str, list]]:
    """选股卡计划（飞书 30KB/张）：能塞进一张就一张；塞不进保行数拆卡。

    12-31 起 50 行「选股表+深检表」整包约 32KB > 30KB，旧逻辑只能把行数减半
    （缩成 25 行）发出去。现在先试拆成「选股卡（头部+选股表+页脚）+ 深检卡（深检表+页脚）」，
    两张都不超限就按两张发（50 行都在）；拆完仍超/没有深检表才回退单卡，由调用方减行。
    """
    els = build_card(top, meta, backtest, deep, "", page_url, n)
    if payload_bytes(build_payload(els, title)) <= CARD_MAX_BYTES:
        return [(title, els)]
    if deep:
        sel_els = build_card(top, meta, backtest, [], "", page_url, n, deep_table=False)
        deep_els = build_card(top, meta, backtest, deep, "", page_url, n,
                              header=False, sel_table=False)
        deep_title = f"{title} · 深度校验"
        if (payload_bytes(build_payload(sel_els, title)) <= CARD_MAX_BYTES
                and payload_bytes(build_payload(deep_els, deep_title)) <= CARD_MAX_BYTES):
            return [(title, sel_els), (deep_title, deep_els)]
    return [(title, els)]


# 飞书自定义机器人卡片（v1 interactive 格式）实测整包上限 ≈30KB，
# 注意：飞书报错文案写的是 "the mas size is 100kb"，**不可信**——
# 实测 29.7KB 的选股卡发送成功、34.4KB 的 AI 卡被 11246 拒绝，
# 真实阈值就在 30KB 附近。教训：别用文档/报错里的数字推算预算，用实测点。
CARD_MAX_BYTES = 30 * 1024
# 单张 AI 卡正文的字节预算（飞书按 UTF-8/JSON 字节算，不是字数）。
# 取 24KB 给卡片框架与 JSON 转义留余量：中文 3 字节/字、数字标点 1 字节，
# 中文约 8000 字、纯数字表能放更多。段数由总字节决定，各段长度均分，
# 避免出现“12728 字切成 6000/6000/728，最后一张只有 2KB”的难看切法。
AI_CARD_BYTES = 24 * 1024
# 多张卡之间的间隔（秒）：同步顺序发送，群消息顺序稳定；飞书限流 100 条/分钟，2-3 条无压力。
CARD_GAP_SECONDS = 0.6


def _utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _cut_bytes(s: str, budget: int) -> tuple[str, str]:
    """从 s 头部切出 ≤ budget 字节的一段（按字符边界），返回 (头, 尾)。"""
    head: list[str] = []
    used = 0
    for ch in s:
        w = _utf8_len(ch)
        if used + w > budget:
            break
        head.append(ch)
        used += w
    return "".join(head), s[len(head):]


def _split_text(text: str, budget: int) -> list[str]:
    """按 UTF-8 字节把长文本切成段数最少、长度尽量均匀的若干段（每段 ≤ budget）。

    段数 = ceil(总字节/budget)，切点优先落在换行处并在接近均分值时就断，
    因此不会出现“最后一段只有几百字节”的碎片卡。
    """
    text = (text or "").strip()
    if not text:
        return []
    total = _utf8_len(text)
    if total <= budget:
        return [text]
    n = -(-total // budget)
    target = total / n            # 各段目标字节
    parts: list[str] = []
    cur: list[str] = []
    size = 0
    for ln in text.splitlines(keepends=True):
        while _utf8_len(ln) > budget:          # 病态超长单行：先按预算硬切
            if cur:
                parts.append("".join(cur))
                cur, size = [], 0
            head, ln = _cut_bytes(ln, budget)
            parts.append(head)
        w = _utf8_len(ln)
        if size and (size + w > budget or size + w / 2 > target):
            parts.append("".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += w
    if cur:
        parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def build_ai_card(text: str, idx: int = 1, total: int = 1) -> list:
    """AI 判断卡片的 elements（飞书 markdown 组件：标题/粗体/列表都支持）。"""
    head = "**AI 判断**（程序给事实 · AI 给判断）" + (f"　{idx}/{total}" if total > 1 else "")
    return [
        {"tag": "markdown", "content": head + "\n" + (text or "").strip()},
        {"tag": "note", "elements": [{"tag": "plain_text",
                                      "content": "档位与数字由程序计算，判断由 AI 生成，仅供研究参考，不构成投资建议。"}]},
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


def _post_card(webhook: str, title: str, elements: list,
               template: str = "blue") -> tuple[bool, dict]:
    """发一张卡，返回 (成功?, 飞书返回体)。11246 = 大小超限。"""
    payload = build_payload(elements, title, template)
    size = payload_bytes(payload)
    if size > CARD_MAX_BYTES:
        print(f"[feishu] 跳过 {title}：本地预算 {size / 1024:.1f}KB "
              f"> {CARD_MAX_BYTES / 1024:.0f}KB", file=sys.stderr)
        return False, {"code": 11246, "msg": f"local budget {size} bytes"}
    try:
        r = requests.post(webhook, json=payload, timeout=30)
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        print(f"飞书推送失败（{title}）：{e}", file=sys.stderr)
        return False, {"code": -1, "msg": str(e)}
    if r.status_code == 200 and data.get("code") == 0:
        print(f"[feishu] 已发送 {title}（{size / 1024:.1f}KB）")
        return True, data
    print(f"飞书推送失败（{title}）：HTTP {r.status_code} {data}", file=sys.stderr)
    return False, data


def send_card(webhook: str, title: str, elements: list, template: str = "blue") -> int:
    """发一张卡片。成功返回 0，失败返回非 0。"""
    ok, _ = _post_card(webhook, title, elements, template)
    return 0 if ok else 1


def send_webhook(webhook: str, elements: list) -> int:
    """单卡发送（兼容旧调用）。"""
    return send_card(webhook, "A股多因子选股 · 每日推送", elements)


def push_ai_cards(webhook: str, text: str) -> int:
    """AI 解读按段发卡；某段仍被飞书判超限就对半再切重发（最多 4 轮）。"""
    queue = _split_text(text, AI_CARD_BYTES)
    if not queue:
        return 0
    total = len(queue)
    print(f"[feishu] AI 解读 {len(text)} 字 / {_utf8_len(text)} 字节 → {total} 张卡片")
    rc, i, rounds, sent = 0, 0, 0, 0
    while i < len(queue):
        ch = queue[i]
        i += 1
        if sent:
            time.sleep(CARD_GAP_SECONDS)
        idx = f"（{i}/{total}）" if total > 1 else ""
        ok, data = _post_card(webhook, "A股多因子选股 · AI 判断" + idx,
                              build_ai_card(ch, i, total), "turquoise")
        if ok:
            sent += 1
            continue
        rc = 1
        if data.get("code") == 11246 and _utf8_len(ch) > 2400 and rounds < 4:
            subs = _split_text(ch, max(1200, _utf8_len(ch) // 2))
            queue[i - 1:i] = subs
            total += len(subs) - 1
            i -= 1
            rounds += 1
            print(f"[feishu] AI 卡仍超限，再切 {len(subs)} 段重发（第 {rounds} 轮）",
                  file=sys.stderr)
    return rc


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

    # 卡片 1（可能拆 2 张）：选股榜 + 深检明细 + 报告链接。
    # plan_selection_cards：整包 ≤30KB 发一张；超了先拆「选股卡 + 深检卡」保 50 行；
    # 拆完还超（或无深检/无表可拆）才按旧逻辑把行数减半（25 → 10）重发。
    # 飞书返回 11246 也按减半处理（本地已按 30KB 预算预检，正常走不到）。
    title = "A股多因子选股 · 每日推送"
    rows = n
    rc = 0
    while True:
        cards = plan_selection_cards(top, meta, bt, deep, page_url, rows, title)
        failed = None
        sent = 0
        rc = 0
        for i, (t, els) in enumerate(cards):
            if i:
                time.sleep(CARD_GAP_SECONDS)
            ok, data_rc = _post_card(webhook, t, els)
            if not ok:
                rc = 1
                failed = data_rc
                break
            sent += 1
        # 第一张就没发出去且是超限 → 减行重发（已经发出去第一张再减行会让群里出现重复卡）
        if failed is not None and failed.get("code") == 11246 and sent == 0 and rows > 10:
            rows = max(10, rows // 2)
            print(f"[feishu] 选股卡超限，减到 {rows} 行重发", file=sys.stderr)
            continue
        break

    # 卡片 2..k：AI 解读全文，独立限额，长文自动分段（1/2、2/2…）
    if ai_text.strip():
        rc |= push_ai_cards(webhook, ai_text)
    return rc


def run_cli(cfg: Config) -> None:
    sys.exit(push_latest(cfg))
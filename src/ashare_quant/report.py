"""报告输出：Markdown + 自包含 HTML（供 GitHub Pages）。"""

from __future__ import annotations

import datetime as dt
import html as _html
import json
import numbers
import os
import re

import numpy as np
import pandas as pd

from .config import Config, health_label, weights_label

FMT = {
    "rank": "int",
    "price": "{:.2f}",
    "pct": "{:+.2f}%",
    "ret_60": "{:+.1f}%",
    "pe": "{:.1f}",
    "pb": "{:.2f}",
    "roe": "{:.1f}%",
    "np_yoy": "{:+.0f}%",
    "gross_margin": "{:.0f}%",
    "mktcap": "{:.0f}亿",
    "floatcap": "{:.0f}亿",
    "turnover": "{:.1f}%",
    "score": "{:.2f}",
    "score_adj": "{:.2f}",
    # 0-100 相对强度分（2026-12）：展示层用，替代原始 z 分观感
    "score_pct": "{:.1f}",
    "score_adj_pct": "{:.1f}",
    "weight": "{:.1%}",
}


def norm_score(s: pd.Series, clip_sigma: float = 2.5) -> pd.Series:
    """0-100 相对强度分：截尾（±2.5σ）后 min-max 归一化（保留分差信息）。

    z 分加权和的绝对值没有业务含义（均值 0），用户看 2~6 的小数会误以为"分数变低"。
    归一化到 0-100 后"分数"变成**榜内相对强度**——第一名恒为 100、榜末接近 0，
    分差 = z 差在榜内极差上的等比拉伸，不是"绝对质量分"。

    为什么先截尾：min-max 对单个异常值敏感。2026-12-09 实测旧模型 top1 7.70 vs
    top2 6.21（一次性损益票把质量因子顶到 +4.4σ），直接 min-max 显示 100 vs 64.6，
    观感像"断崖"。截尾把上界压到 mean+2.5σ（超出部分钳回上界，恒 ≤100），
    同时上界不得低于第二名（保序：显示分不出现"第 1 名 < 第 2 名"的倒挂）。
    """
    s = pd.to_numeric(s, errors="coerce")
    m, sd = s.mean(), s.std(ddof=0)
    lo, hi = s.min(), s.max()
    if pd.notna(sd) and sd > 0 and clip_sigma > 0:
        hi = min(hi, m + clip_sigma * sd)
        second = s.nlargest(2).iloc[1] if s.notna().sum() >= 2 else lo
        hi = max(hi, second)          # 保序：截尾后上界不低于第二名
    if pd.isna(lo) or not (hi > lo):
        return pd.Series(0.0, index=s.index)
    s = s.clip(lo, hi)                # 超出 [lo, hi] 的钳回边界，保证输出恒在 0-100
    return (s - lo) / (hi - lo) * 100.0


def _fmt_series(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # 代码恒为 6 位字符串，绝不做数值化（否则 000498 → "498" 丢前导零）
    if "code" in out.columns:
        out["code"] = out["code"].astype(str).str.zfill(6)
    for c, f in FMT.items():
        if c in out.columns:
            s = pd.to_numeric(out[c], errors="coerce")
            if f == "int":
                out[c] = s.round(0).astype("Int64")
            elif f == "{:.0f}亿":
                out[c] = (s / 1e8).map(lambda x: f"{x:.0f}" if pd.notna(x) else "—")
            else:
                out[c] = s.map(lambda x: f.format(x) if pd.notna(x) else "—")
    return out


def _cell(v) -> str:
    """deep 表单元格：None/NaN → '—'（此前直接 str() 会渲染成 'nan'/'None'）。"""
    if v is None:
        return "—"
    try:
        f = float(v)
        if f != f:
            return "—"
    except (TypeError, ValueError):
        pass
    return str(v)


_ATTR_NAMES = {"f_value": "价值", "f_quality": "质量", "f_momentum": "动量",
               "f_lowvol": "低波", "f_margin": "两融", "f_holder": "户数"}


def _attr_line(meta: dict) -> str:
    """实测方差占比 vs 目标（标定纪律展示；只列进打分的因子）。"""
    va = meta.get("var_attr") or {}
    tgt = meta.get("target") or {}
    parts = []
    for k, v in va.items():
        if k not in _ATTR_NAMES:
            continue
        t = tgt.get(k)
        seg = f"{_ATTR_NAMES[k]}{float(v) * 100:.0f}%"
        if isinstance(t, (int, float)) and t > 0:
            seg += f"/目标{float(t) * 100:.0f}%"
        parts.append(seg)
    return "·".join(parts)


def _max_weight(meta: dict) -> float:
    """单票上限展示值：新 meta 有就用，旧产物（无此字段）按默认 3% 展示。"""
    v = meta.get("max_weight")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.03


def _bench_label(meta: dict, backtest: dict | None = None) -> str:
    """基准展示名（新产物写在 meta/bt；旧产物按 meta.benchmark 键回退，再退默认基准）。"""
    from .benchmark import BENCHMARKS, DEFAULT_BENCHMARK
    bt = backtest or {}
    key = str(meta.get("benchmark") or "").strip().lower()
    fallback = BENCHMARKS.get(key, BENCHMARKS[DEFAULT_BENCHMARK])[0]
    return str(bt.get("benchmark_label") or meta.get("benchmark_label") or fallback)


def cmp_line(meta: dict, backtest: dict | None = None) -> str:
    """对照基准一行：同一组合、同一批日，只换基准（沪深300/中证1000/中证全指）。"""
    bt = backtest or {}
    hz = bt.get("horizons") or {}
    p = hz.get(str(bt.get("main_horizon"))) or {}
    cmp = p.get("cmp_excess") or bt.get("cmp_excess") or {}
    if not isinstance(cmp, dict) or not cmp:
        return ""
    parts = [f"{k} {v:+.2%}" for k, v in cmp.items()
             if isinstance(v, (int, float)) and v == v]
    return "／".join(parts)


def _pit_line(meta: dict, backtest: dict | None = None) -> str:
    """PIT 财务对齐口径展示：覆盖/回溯比例，未启用时明确告警。"""
    p = (backtest or {}).get("pit") or meta.get("pit") or {}
    if p.get("enabled"):
        return (f"财务口径：point-in-time（as-of 覆盖 {float(p.get('coverage') or 0):.0%}，"
                f"回溯上一期 {float(p.get('backfilled') or 0):.0%}）")
    return "财务口径：未做 as-of 对齐（回测质量/价值因子可能前视）"


def _data_quality_warn(meta: dict, backtest: dict | None = None) -> str:
    """数据完整度提示：K线覆盖不足 / 标定偏离 / 复用稍早快照（报告红条用）。"""
    msgs = []
    if meta.get("stale_db"):
        msgs.append(f"复用当日 {str(meta.get('data_time') or '')[:16].replace('T', ' ')} 落库的东财快照"
                    f"（云端重拉受限），价格与换手非最新盘中值")
    cov = meta.get("kline_coverage")
    if isinstance(cov, (int, float)) and cov < 0.9:
        msgs.append(f"K 线覆盖 {float(cov) * 100:.0f}%（<90%）：turnover20/ret_120 缺失部分按中性处理，"
                    f"流动性约束与动量因子不完整")
    warn = meta.get("var_attr_warn") or []
    if warn:
        names = "、".join(_ATTR_NAMES.get(k, k) for k in warn)
        msgs.append(f"因子标定偏离目标（>1.5× 或 <0.5×）：{names}，见下方实测方差占比")
    p = (backtest or {}).get("pit") or meta.get("pit") or {}
    if (backtest or {}).get("ok") and not p.get("enabled"):
        msgs.append("回测未启用 PIT 财务对齐：历史快照的财务字段是当前值，"
                    "质量/价值因子 IC 可能含前视偏差，超额参考价值有限")
    return "；".join(msgs)


def render_markdown(top: pd.DataFrame, meta: dict, backtest: dict, deep: pd.DataFrame | None = None) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    bt = backtest or {}
    lines = [
        f"# A股多因子选股 · {now}",
        "",
        f"> **股票池**：{meta.get('universe','')}  ",
        f"> **因子权重**（目标方差占比）：{weights_label(meta)}  ",
        f"> **0-100 分为榜内相对强度**（第一名恒 100，非绝对质量分；已按 ±2.5σ 截尾）  ",
        f"> **数据快照**：{meta.get('data_time','—')}（盘中每次跑榜会刷新，与上一榜的数字可能不同）  ",
        f"> **市值中性化**：{'开' if meta.get('size_neutral') else '关'} · **行业上限**："
        f"{meta.get('industry_cap') or 0:.0%} · **单票上限**：{_max_weight(meta):.0%}  "
        f"  ",
        f"> **基准**：{_bench_label(meta, backtest)}（价格指数，不含分红）  ",
        f"> **财务数据截至**：{meta.get('report_period', '—')}"
        f"（披露 {meta.get('notice_date_max', '—')}） · {_pit_line(meta, backtest)}"
        + (f" · **实测方差占比**：{_attr_line(meta)}" if _attr_line(meta) else ""),
        "",
    ]
    if _data_quality_warn(meta, backtest):
        lines += [f"> ⚠️ {_data_quality_warn(meta, backtest)}", ""]
    if meta.get("degraded"):
        lines += [
            "> ⚠️ **今日东财接口异常，数据已降级（新浪源）**：行业/动量等字段缺失，",
            "> 综合分不具可比性，深度校验可能缺失。仅供参考。",
            "",
        ]
    if bt.get("ok"):
        status, reason = health_label(bt)
        mark = {"fail": "🚨 因子方向存疑", "warn": "⚠️ 因子在拖后腿",
                "review": "ℹ️ 样本不足", "ok": "✅ 因子方向正常"}.get(status, "")
        if status != "ok":
            lines += [f"> {mark}：{reason}", ""]
        lines += [
            "## 自我检验（基于已积累历史快照）",
            "",
            f"| 周期 | 组合超额(vs {_bench_label(meta, backtest)}) | 分组差(最高分-最低分) | RankIC | ICIR(非重叠) | 组合超额胜率 | 换手 |",
            "|---|---|---|---|---|---|---|",
        ]
        hz = bt.get("horizons", {})
        for n in sorted(hz, key=int):
            p = hz[n]
            lines.append(f"| {n}日 | {p.get('excess_mean', float('nan')):+.2%} | "
                         f"{p['spread_mean']:.2%} | {p['ic_mean']:.3f} | "
                         f"{p.get('icir_nonoverlap', float('nan')):+.2f} | "
                         f"{p.get('port_hit', p['hit_rate']):.0%} | {p.get('turnover', float('nan')):.0%} |")
        lines += [
            "",
            f"> 前向收益从**全市场收盘价面板**取（无幸存者偏差）；ICIR 用步长=周期 的非重叠采样，"
            f"避免重叠窗口虚高；**组合超额 = 行业上限 {meta.get('industry_cap') or 0:.0%} + 单票 3% "
            f"约束的等权组合收益 − {_bench_label(meta, backtest)}**（A股不能做空，这个才是能落地的口径）；"
            f"财务字段按披露日 as-of 对齐，晚于快照日自动回溯上一期。主周期 {bt.get('main_horizon')}日（持仓周期）；"
            f"历史天数越少越不具统计意义（健康度要求 ≥{bt.get('health_min_days', 20)} 天）。",
            "",
        ]
        cmp_txt = cmp_line(meta, backtest)
        if cmp_txt:
            lines += [
                f"> **对照（同一组合只换基准，主周期 {bt.get('main_horizon')}日）**：{cmp_txt}",
                "> ",
                "> 三个对照固定披露、不随行情挑选：打赢**沪深300**才算跑赢机构标准；"
                "输给**中证1000**说明超额只是小盘 beta（本榜单多为中小盘，这条最该盯）；"
                "**中证全指**是原口径，可和历史报告对比。",
                "",
            ]
    else:
        lines += [
            "## 自我检验",
            "",
            f"> 历史快照尚不足（{bt.get('days',0)} 个交易日），继续运行会自动积累。",
            "",
        ]

    lines += ["## Top 组合", ""]
    cols = [c for c in ["rank", "code", "name", "industry", "price", "pct", "limit_up", "heat",
                        "ret_60", "roe", "np_yoy", "gross_margin", "pe", "pb",
                        "floatcap", "turnover", "weight", "score_adj_pct", "score_pct"] if c in top.columns]
    disp = _fmt_series(top[cols].copy())
    header = "| " + " | ".join({"rank": "排名", "code": "代码", "name": "名称", "industry": "行业",
                                "price": "现价", "pct": "今涨跌", "limit_up": "涨停", "heat": "热度",
                                "ret_60": "60日涨幅",
                                "roe": "ROE%", "np_yoy": "净利同比", "gross_margin": "毛利率",
                                "pe": "PE", "pb": "PB", "floatcap": "流通市值",
                                "turnover": "换手", "weight": "仓位",
                                "score_adj_pct": "精调分(0-100)",
                                "score_pct": "因子分(0-100)"}.get(c, c) for c in cols) + " |"
    sep = "|" + "---|" * len(cols)
    rows = [header, sep]
    for _, r in disp.iterrows():
        rows.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    lines += rows
    if "industry" in top.columns:
        vc = top["industry"].value_counts().head(8)
        if not vc.empty:
            lines += ["", "### Top 行业分布", "",
                      "> " + " · ".join(f"{k} ×{v}" for k, v in vc.items()),
                      ""]
    lines += ["", "### 深度校验（基本面 / 技术面 / 雷区）", "",
              "> 建议标签是规则化归类，不是荐股；雷区类需自行再核对数据。", ""]
    if deep is not None and not deep.empty:
        dcols = [c for c in ["code", "name", "buy", "stop", "ma20", "main_cost", "conc90", "chip_adj", "pattern_adj", "rec", "badges"] if c in deep.columns]
        if dcols:
            dhead = {"code": "代码", "name": "名称", "buy": "建议买入", "stop": "止损参考",
                     "ma20": "20日线", "main_cost": "30日主力成本", "conc90": "90%筹码集中度",
                     "chip_adj": "筹码调整", "pattern_adj": "形态加分", "rec": "规则建议", "badges": "信号徽章"}
            lines.append("| " + " | ".join(dhead[c] for c in dcols) + " |")
            lines.append("|" + "---|" * len(dcols))
            for _, r in deep[dcols].iterrows():
                lines.append("| " + " | ".join(_cell(r[c]) for c in dcols) + " |")
            lines.append("")
    lines += ["",
        "---",
        "*仅供研究参考，不构成投资建议。工具会随运行自动积累历史并回测自身有效性。*",
        "",
    ]
    return "\n".join(lines)


def _md_to_html(text: str) -> str:
    """AI 输出的极简 markdown → HTML（标题/列表/粗体/行内代码/段落）。

    不引第三方依赖：AI 文本只用于网页报告展示，够看即可。
    """
    out: list[str] = []
    state = {"ul": False, "ol": False}

    def close_list() -> None:
        if state["ul"]:
            out.append("</ul>")
            state["ul"] = False
        if state["ol"]:
            out.append("</ol>")
            state["ol"] = False

    def inline(s: str) -> str:
        s = _html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return s

    for raw in text.splitlines():
        t = raw.strip()
        if not t:
            close_list()
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", t)
        if m:
            close_list()
            lvl = min(6, len(m.group(1)) + 2)  # AI 的 # 从 h3 起，避免盖过页面 h1
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
            continue
        m = re.match(r"^[-*+]\s+(.*)$", t)
        if m:
            if state["ol"]:
                close_list()
            if not state["ul"]:
                out.append("<ul>")
                state["ul"] = True
            out.append(f"<li>{inline(m.group(1))}</li>")
            continue
        m = re.match(r"^\d+[.)]\s+(.*)$", t)
        if m:
            if state["ul"]:
                close_list()
            if not state["ol"]:
                out.append("<ol>")
                state["ol"] = True
            out.append(f"<li>{inline(m.group(1))}</li>")
            continue
        close_list()
        out.append(f"<p>{inline(t)}</p>")
    close_list()
    return "\n".join(out)


def _health_html(bt: dict) -> str:
    """策略健康度闸门的 HTML 提示条（fail/warn/review 才显示）。"""
    status, reason = health_label(bt)
    if status == "ok" or status == "unknown":
        return ""
    color = {"fail": "#e05b5b", "warn": "#e8c766", "review": "#9aa0ad"}.get(status, "#b58900")
    mark = {"fail": "🚨 因子方向存疑", "warn": "⚠️ 因子在拖后腿",
            "review": "ℹ️ 样本不足"}.get(status, "")
    return (f'<div style="margin:10px 0;padding:10px 14px;border:1px solid {color};'
            f'border-radius:10px;color:{color};font-size:13px;background:rgba(0,0,0,.15)">'
            f"<b>{mark}</b>：{reason}</div>")


def render_html(top: pd.DataFrame, meta: dict, backtest: dict, deep: pd.DataFrame | None = None,
                ai_text: str = "") -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    bt = backtest or {}
    cmp_txt = cmp_line(meta, backtest)
    cmp_html = ""
    if cmp_txt:
        cmp_html = (f'<p class="hint"><b>对照（同一组合只换基准，主周期 '
                    f'{bt.get("main_horizon")}日）：</b>{cmp_txt}<br>'
                    f'三个对照固定披露、不随行情挑选：打赢沪深300才算跑赢机构标准；'
                    f'输给中证1000说明超额只是小盘 beta（本榜单多为中小盘，这条最该盯）；'
                    f'中证全指为原口径，可与历史报告对比。</p>')
    bt_html = ""
    if bt.get("ok"):
            hz = bt.get("horizons", {})
            rows = []
            for n in sorted(hz, key=int):
                p = hz[n]
                rows.append(f"<tr><td>{n}日</td><td class=\"big\">{p.get('excess_mean', float('nan')):+.2%}</td>"
                            f"<td>{p['spread_mean']:.2%}</td><td>{p['ic_mean']:.3f}</td>"
                            f"<td>{p.get('icir_nonoverlap', float('nan')):+.2f}</td>"
                            f"<td>{p.get('port_hit', p['hit_rate']):.0%}</td><td>{p.get('turnover', float('nan')):.0%}</td>"
                            f"<td>{p['valid_days']}天</td></tr>")
            bt_html = f"""
            <div class="card">
              <h3>自我检验 <span class="tag">历史 {bt.get('days')} 个交易日 · 主周期 {bt.get('main_horizon')}日 · 前向收益取价格面板</span></h3>
              <table class="bt">
                <tr><th>周期</th><th>组合超额(vs {_bench_label(meta, backtest)})</th><th>分组差</th><th>RankIC</th><th>ICIR(非重叠)</th><th>组合超额胜率</th><th>换手</th><th>样本</th></tr>
                {''.join(rows)}
              </table>
              <p class="hint">组合超额 = 行业上限约束 + 单票 3% 的等权组合收益 − {_bench_label(meta, backtest)}（A股不能做空，看这个不看多空差）；
              财务字段按披露日 as-of 对齐（晚于快照日回溯上一期）；ICIR 非重叠采样防重叠窗口虚高。积累 60 个交易日后才有统计意义。</p>
              {cmp_html}
            </div>"""
    else:
        bt_html = f"""
        <div class="card"><h3>自我检验</h3>
        <p class="hint">历史快照尚不足（{bt.get('days',0)} 个交易日），继续每日运行会自动积累后开始回测。</p></div>"""

    cols = [c for c in ["rank", "code", "name", "industry", "price", "pct", "limit_up", "heat",
                        "ret_60", "roe", "np_yoy", "gross_margin", "pe", "pb",
                        "floatcap", "turnover", "weight", "score_adj_pct", "score_pct"] if c in top.columns]
    disp = _fmt_series(top[cols].copy())
    heads = {"rank": "排名", "code": "代码", "name": "名称", "industry": "行业",
             "price": "现价", "pct": "今涨跌", "limit_up": "涨停", "heat": "热度", "ret_60": "60日涨幅", "roe": "ROE%",
             "np_yoy": "净利同比", "gross_margin": "毛利率", "pe": "PE", "pb": "PB",
             "floatcap": "流通市值", "turnover": "换手", "weight": "仓位",
             "score_adj_pct": "精调分(0-100)",
             "score_pct": "因子分(0-100)"}
    thead = "".join(f"<th>{heads.get(c, c)}</th>" for c in cols)
    trs = []
    for _, r in disp.iterrows():
        tds = "".join(f"<td>{r[c]}</td>" for c in cols)
        trs.append(f"<tr>{tds}</tr>")
    tbody = "\n        ".join(trs)

    # 深度校验卡片
    deep_html = ""
    if deep is not None and not deep.empty:
        deep_p = deep.copy()
        for c in ("deduct_ratio", "invest_ratio"):
            if c in deep_p.columns:
                fmt = (lambda v: "—" if pd.isna(v) else f"{v:+.0%}") if c == "invest_ratio" \
                    else (lambda v: "—" if pd.isna(v) else f"{v:.0%}")
                deep_p[c] = pd.to_numeric(deep_p[c], errors="coerce").map(fmt)
        dcols = [c for c in ["code", "name", "buy", "stop", "ma20", "main_cost", "conc90",
                             "deduct_ratio", "invest_ratio", "chip_adj", "pattern_adj",
                             "rec", "badges"] if c in deep_p.columns]
        if dcols:
            dheads = {"code": "代码", "name": "名称", "buy": "建议买入", "stop": "止损参考",
                      "ma20": "20日线", "main_cost": "30日主力成本", "conc90": "90%筹码集中度",
                      "deduct_ratio": "扣非/归母", "invest_ratio": "投资+公允/归母",
                      "chip_adj": "筹码调整", "pattern_adj": "形态加分", "rec": "规则建议", "badges": "信号徽章"}
            dthead = "".join(f"<th>{dheads.get(c, c)}</th>" for c in dcols)
            dtrs = []
            for _, r in deep_p[dcols].iterrows():
                dtrs.append("<tr>" + "".join(f"<td>{_cell(r[c])}</td>" for c in dcols) + "</tr>")
            deep_html = f"""
<div class="card">
  <h3>深度校验 <span class="tag">基本面 / 利润质量 / 筹码 / 雷区</span></h3>
  <p class="hint">「扣非/归母」&lt;70% 或「投资+公允/归母」&gt;50% = 利润不是主营来的，分数要打折。
  规则建议标签仅用于归类，非荐股；带 ⚠/❌ 的雷区项请自行核对原始财报。</p>
  <div style="overflow-x:auto"><table><thead><tr>{dthead}</tr></thead>
  <tbody>{chr(10).join(dtrs)}</tbody></table></div>
</div>"""

    # AI 判断卡片（结论先行：放在榜单之前，读者第一眼看到的就是判断）
    ai_html = ""
    if ai_text and ai_text.strip():
        ai_html = f"""
<div class="card">
  <h3>AI 判断 <span class="tag">程序给事实 · AI 给判断 · 请自行核对数据</span></h3>
  <div class="ai">{_md_to_html(ai_text)}</div>
</div>"""

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A股多因子选股 · {now}</title>
<style>
:root{{--bg:#0f1115;--card:#1a1d24;--line:#2a2e38;--tx:#e6e8ee;--mut:#9aa0ad;--acc:#4f8cff;--up:#e05b5b;--down:#3fbf6f}}
*{{box-sizing:border-box}}body{{margin:0;font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;background:var(--bg);color:var(--tx);padding:24px}}
.wrap{{max-width:1080px;margin:0 auto}}
h1{{font-size:22px}}h1 small{{color:var(--mut);font-weight:400;font-size:14px;margin-left:10px}}
h3{{margin:0 0 12px}}p{{color:var(--mut);line-height:1.6;font-size:13px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:18px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}}
th{{color:var(--mut);font-weight:600;position:sticky;top:0;background:var(--card)}}
td.big{{font-size:20px;font-weight:700;color:var(--acc)}}
.tag{{background:#2a2e38;color:var(--mut);font-size:11px;padding:2px 8px;border-radius:20px;font-weight:400}}
.hint{{margin:10px 0 0;font-size:12px}}
.meta{{display:flex;gap:8px;flex-wrap:wrap}}
.meta span{{background:#22262f;border:1px solid var(--line);padding:4px 10px;border-radius:8px;font-size:12px;color:var(--mut)}}
.warn{{margin-top:10px;padding:8px 12px;border:1px solid #b58900;border-radius:8px;background:rgba(181,137,0,.12);color:#e8c766;font-size:12px}}
.disclaimer{{font-size:12px;color:var(--mut);margin-top:20px}}
.ai{{font-size:13px;line-height:1.75}}
.ai h3,.ai h4,.ai h5{{margin:14px 0 6px;font-size:14px;color:var(--acc)}}
.ai p{{color:var(--mut);margin:6px 0}}
.ai ul,.ai ol{{margin:6px 0 6px 20px;color:var(--mut)}}
.ai li{{margin:3px 0}}
.ai code{{background:#22262f;padding:1px 5px;border-radius:4px;font-size:12px}}
</style></head><body><div class="wrap">
<h1>A股多因子选股 <small>更新于 {now}</small></h1>
<div class="meta">
  <span>股票池：{meta.get('universe','')}</span>
  <span>数据快照：{meta.get('data_time','—')}</span>
  <span>0-100分为榜内相对强度（±2.5σ截尾，非绝对分）</span>
  <span>市值中性化：{'开' if meta.get('size_neutral') else '关'}</span>
  <span>权重（目标方差占比）：{weights_label(meta)}</span>
  <span>行业上限：{meta.get('industry_cap') or 0:.0%}</span>
  <span>单票上限：{_max_weight(meta):.0%}</span>
  <span>基准：{_bench_label(meta, backtest)}（价格指数）</span>
  <span>财务数据截至：{meta.get('report_period','—')}（披露 {meta.get('notice_date_max','—')}）</span>
  <span>{_pit_line(meta, backtest)}</span>
  {f'<span>实测方差占比：{_attr_line(meta)}</span>' if _attr_line(meta) else ''}
  {'<div class="warn">⚠️ ' + _data_quality_warn(meta, backtest) + '</div>' if _data_quality_warn(meta, backtest) else ''}
  {'<div class="warn">⚠️ 今日东财接口异常，数据已降级（新浪源）：行业/动量等字段缺失，综合分不具可比性，深度校验可能缺失，仅供参考。</div>' if meta.get('degraded') else ''}
</div>
{bt_html}
{_health_html(bt)}

{ai_html}

<div class="card">
  <h3>Top 组合</h3>
  <div style="overflow-x:auto"><table><thead><tr>{thead}</tr></thead>
  <tbody>{tbody}</tbody></table></div>
</div>
{deep_html}
<p class="disclaimer">仅供研究参考，不构成投资建议。数据来自东方财富公开接口，可能存在缺失或延迟。</p>
</div></body></html>"""


def _sanitize(o):
    """递归把 numpy 标量转成 Python 标量，NaN/Inf 变 None，保证可 json 序列化。"""
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(x) for x in o]
    if isinstance(o, bool) or o is None or isinstance(o, str):
        return o
    if isinstance(o, (int, float)):
        return None if o != o else o
    if hasattr(o, "item"):  # numpy 标量
        try:
            f = float(o)
            return None if f != f else f
        except Exception:
            return str(o)
    return o


def write_reports(top: pd.DataFrame, meta: dict, backtest: dict, cfg: Config,
                  deep: pd.DataFrame | None = None, ai_text: str = "") -> dict[str, str]:
    os.makedirs(cfg.report_dir, exist_ok=True)
    os.makedirs(cfg.docs_dir, exist_ok=True)
    # 0-100 相对强度分（展示层统一口径）：任何入口（run/_run_from_db/旧库缺列）
    # 都先补 pct 列，md/html/飞书/JSON 读同一列，避免各写一套归一化。
    top = top.copy()
    if "score_adj" in top.columns:
        top["score_adj_pct"] = norm_score(top["score_adj"])
    if "score" in top.columns:
        top["score_pct"] = norm_score(top["score"])
    # 涨停标注（不剔除，只提示不可买）：深/沪主板 10%，创业/科创 20%，北交所 30%
    if {"code", "pct"}.issubset(top.columns):
        code = top["code"].astype(str)
        pct = pd.to_numeric(top["pct"], errors="coerce")
        gem_star = code.str.startswith(("300", "301", "688", "689"))
        bj = code.str.match(r"^(43|83|87|92)\d{4}$")
        lim = np.where(gem_star, 19.5, np.where(bj, 29.5, 9.8))
        top["limit_up"] = np.where((lim - pct) <= 0.3, "封板", "")
    # 热度标注：换手率 5/20 抬升 + 量比达标 → 资金关注度抬升（heat_adj 加分）
    if "heat_adj" in top.columns:
        top["heat"] = np.where(pd.to_numeric(top["heat_adj"], errors="coerce") > 0, "放量", "")
    md = render_markdown(top, meta, backtest, deep)
    html = render_html(top, meta, backtest, deep, ai_text)
    md_path = os.path.join(cfg.report_dir, "report.md")
    html_path = os.path.join(cfg.docs_dir, "index.html")
    json_path = os.path.join(cfg.report_dir, "latest.json")
    if ai_text:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("## AI 判断（程序给事实，AI 给判断）\n\n" + ai_text + "\n\n" + md + "\n")
    else:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    payload = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "meta": meta,
        "backtest": {k: (round(float(v), 6) if isinstance(v, numbers.Number) and not isinstance(v, bool) else v) for k, v in (backtest or {}).items()},
        "top": top.to_dict(orient="records"),
        "deep": _sanitize(deep.to_dict(orient="records")) if deep is not None and not deep.empty else [],
        "ai": ai_text,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return {"md": md_path, "html": html_path, "json": json_path}
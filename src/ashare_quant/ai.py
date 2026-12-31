"""可选的 AI 解读 —— 分工是「程序给事实和纪律，AI 给判断」（v7，2026-12-11）。

为什么这样分：
  - 事实（价格/财务/筹码/因子/扣非净利/投资收益）由程序抓、由程序算 → 零误差，
    LLM 复述只会引入错误（曾把 nan 编成具体数字，也曾张冠李戴）。
  - 分类（优质/一般/有雷）由规则判定 → 跨 run 可复现。LLM 判档实测会翻
    （2026-12-09 鸿富诚同一数据判"优质"又判"一般"）。
  - 判断（口径是否失效、谁是真正的机会、什么条件下作废）只能由 AI 做 ——
    阈值规则天生看不见「归母 +7146% 但投资收益 1.33 亿 > 归母 1.24 亿」这类矛盾。

输出形态（AI_STYLE=digest，默认；网页 md 飞书三处同一份文本）：
  结论（档位计数由程序给，AI 写原因）→ 程序 TOP10 逐只解读 → AI 自选补充
  （与程序 TOP10 重合的渲染时去重）→ 回避清单 → 黄金坑 / 价值陷阱 → 数据边界

AI_STYLE=full 保留旧的「基本面 / 技术筹码 / 交易员终审」三节长文，只归档不推送。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import time

import requests

from .config import Config, weights_label

_SYSTEM = (
    "你是写交易备忘录的A股研究员。只能使用我给你的事实包里出现的数字，"
    "不得引入外部新闻、政策、传闻，不得推算事实包没给的比率，不得预测涨跌幅度。"
    "判断要落到可验证的条件上：价格位、财报口径、筹码位置。"
    "文风：结论先行、句子短、只讲有信息量的话，不写『注意风险』『值得关注』这类空话。"
    "所有产出仅供个人研究参考，不构成投资建议。"
)

_DATA_NOTE = (
    "事实包里的财务为最新已披露一期（累计口径），行情为当日快照；"
    "没有的字段显示 —，不要猜测，也不要当作 0。"
)

# 终审阶段的程序兜底文本：AI 漏字段时这三块也必须在（用户要求常驻）。
_DISCIPLINE_DEFAULT = [
    "单票不超一成仓，分批三次建仓",
    "止损设主力成本下3%或破20日线，无条件执行",
    "扣非/归母<70% 或（投资+公允）/归母>50% 不碰",
    "价高于主力成本10%以上不追高，等回踩",
    "单日量比>1且收阴，仓位减半",
    "财报以最新披露一期为准，结论自行核对原始财报",
]

_TRAP_CHECK_DEFAULT = (
    "黄金坑=好基本面(高ROE+现金/净利>1+低负债)+好筹码(获利盘低/价低成本线)+好周期(底部边际改善)，"
    "可分批左侧潜伏并严守止损；"
    "价值陷阱=坏基本面(扣非弱/商誉高/负债高)+坏筹码(获利盘高、主力派发)+坏周期(结构下行)，"
    "无论跌多深不碰。形态像不等于便宜，先核利润质量与筹码再谈位置。"
)

_BLINDSPOTS_DEFAULT = (
    "财务为最新披露一期累计口径，行情为当日快照；覆盖与数据时效见报告表格，"
    "关键结论必须自行核对原始财报。"
)

# 固定判据（用户定稿，必须原样进 prompt；这两条是解读的价值观锚）
_RULES = (
    "【固定判据·黄金坑】好基本面（高ROE+强现金流+低负债）+ 好筹码（主力浮亏吸筹+缩量止跌）"
    "+ 好周期（底部边际改善）→ 分批左侧潜伏，严守止损。\n"
    "【固定判据·价值陷阱】坏基本面（低ROE/假现金流/高负债/高商誉）+ 坏筹码（主力浮盈派发/分散缩量）"
    "+ 坏周期（结构下行）→ 无论跌多深，不碰。\n"
    "【利润质量红线】扣非/归母 <70% 或（投资收益+公允价值变动）/归母 >50% → 利润不是主营来的，"
    "分数再高也要打折，写清是哪一项撑起来的。\n"
    "【高负债要分性质】负债率>70% 但现金/净利>2 且经营现金流为正 → 可能是预收/应付占款，"
    "不能一律判雷，要写明需核查负债结构。\n"
    "【筹码与基本面对立】ROE高但获利盘>90%、价高于主力成本线>10% → 明确写『等回踩不追』。"
)


def _num(v, fmt="{:.2f}") -> str:
    """数值安全格式化：None/NaN/非数值一律显示 —，避免把 nan 喂给 AI。"""
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f != f:          # NaN
        return "—"
    try:
        return fmt.format(f)
    except (ValueError, TypeError):
        return str(v)


def _clip(s, n: int) -> str:
    """截断长文本（AI 单条超长时避免整段爆掉），中文按字符计。"""
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _clip_t(s, n: int) -> str:
    """截断并去掉结尾标点，避免与渲染时的「；」拼接成「。；」。"""
    return re.sub(r"[。；;，,、.\s]+$", "", _clip(s, n))


# ---------------- 规则分档（2026-12-11 修量纲） ----------------

def _fnum(x) -> float | None:
    """宽松数值化：None/NaN/非数值 → None（供规则分档判空，不抛错）。"""
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def grade_stock(row: dict, cfg: Config | None = None) -> str:
    """按深度/快照字段规则分档：优质 / 一般 / 有雷（跨 run 可复现）。

    ⚠ 量纲（2026-12-11 修的 bug）：深检 F10 与快照的 debt 是**百分数**
    （17.2 = 17.2%），旧实现拿 0.70 去比 → 全榜 50 只恒判"有雷"、三档坍缩成一档，
    AI 被迫给 50 只雷票各写理由（12-10 实测 14,228 字）。这里按百分数判，
    并对历史上按小数存的输入（|v|≤1）自动换算，两种口径都能用。
    ROE 取值链 roe → roe_recent → roe_w：深检行只有 roe_recent（旧实现读 roe 恒 None，
    ROE 检查从未生效）。

    雷区优先，命中任一即"有雷"：
      hard_risk(深检硬雷) / ROE<0 / 现金含量<0 / 负债率>70% / 商誉>20% / 净利同比<-20%
    优质需同时满足：
      ROE 达标年数≥2（缺 roe_years 的速览行退而求其次：ROE≥min 且 净利同比≥0）
      + 现金含量≥0.8 + 毛利≥25% + 负债率≤60% + 商誉<10%（缺省不拦）
    其余：一般。
    """
    roe_min = float(getattr(cfg, "roe_min", 15.0) or 15.0)
    roe = _fnum(row.get("roe"))
    if roe is None:
        roe = _fnum(row.get("roe_recent"))
    if roe is None:
        roe = _fnum(row.get("roe_w"))
    # 现金含量用**最新年报口径**（cash_ratio = 每股经营现金流/每股收益）：
    # 三期加权值（cash_ratio_w）对单期波动极敏感，实测艾比森最新年报 3.26 而加权 -1.41，
    # 用加权值会把现金流健康的票判成雷。加权值只作为参考喂给判断层。
    cash = _fnum(row.get("cash_ratio"))
    if cash is None:
        cash = _fnum(row.get("cash_ratio_w"))
    debt = _fnum(row.get("debt"))
    if debt is not None and abs(debt) <= 1.0:      # 兼容小数写法（0.45 = 45%）
        debt *= 100.0
    gw = _fnum(row.get("goodwill_ratio"))
    gm = _fnum(row.get("gross_margin"))
    npy = _fnum(row.get("np_yoy"))
    ry = _fnum(row.get("roe_years"))
    if bool(row.get("hard_risk")):
        return "有雷"
    if roe is not None and roe < 0:
        return "有雷"
    if cash is not None and cash < 0:
        return "有雷"
    if debt is not None and debt > 70:
        return "有雷"
    if gw is not None and gw > 0.20:
        return "有雷"
    if npy is not None and npy < -20:
        return "有雷"
    if ry is not None and ry >= 2:
        ok = ((cash is None or cash >= 0.8) and (gm is None or gm >= 25)
              and (debt is None or debt <= 60) and (gw is None or gw < 0.10))
        return "优质" if ok else "一般"
    if roe is not None and roe >= roe_min and (npy is None or npy >= 0) and (gm is None or gm >= 25):
        return "优质"
    return "一般"


_GRADE_RANK = {"优质": 0, "一般": 1, "有雷": 2}


def _merge_row(t: dict, d: dict) -> dict:
    """合并快照行与深检行：**深检优先**（财务是三期加权口径、筹码/技术更全），
    快照只补深检缺的字段（价格、涨跌、因子分、行业等）。空值不覆盖。"""
    row = dict(t or {})
    for k, v in (d or {}).items():
        if v is None or v == "" or (isinstance(v, float) and v != v):
            continue
        row[k] = v
    return row


def grade_groups(top: list[dict], deep: list[dict],
                 cfg: Config | None = None) -> dict[str, list[tuple[str, str]]]:
    """top/deep → {档位: [(名称, 代码), ...]}。深检行数字最全，优先用。"""
    dmap: dict[str, dict] = {}
    for r in deep:
        c = str(r.get("code", "")).zfill(6)
        dmap.setdefault(c, r)
    groups = {"优质": [], "一般": [], "有雷": []}
    for r in top:
        c = str(r.get("code", "")).zfill(6)
        name = str(r.get("name", ""))
        groups[grade_stock(_merge_row(r, dmap.get(c, {})), cfg)].append((name, c))
    return groups


def program_focus(top: list[dict], deep: list[dict], cfg: Config,
                  n: int | None = None) -> list[dict]:
    """程序侧确定性 TOP N：档位 优质>一般>有雷，同档按精调分降序。

    这是"程序 TOP10"，AI 要逐只解读；AI 另有自己的 TOP10（top_ai）。
    档位优先于分数是刻意的：分数是因子线性加权，识别不了"利润不是主营来的"，
    档位至少把硬雷和亏损挡在后面。
    """
    n = int(n or cfg.ai_focus_n)
    dmap = {str(r.get("code", "")).zfill(6): r for r in deep}
    rows = []
    for t in top:
        c = str(t.get("code", "")).zfill(6)
        d = dmap.get(c, {})
        m = _merge_row(t, d)
        s = _fnum(t.get("score_adj"))
        if s is None:
            s = _fnum(t.get("score"))
        rows.append({"t": t, "d": d, "row": m, "code": c, "grade": grade_stock(m, cfg),
                     "score": s if s is not None else -1e9})
    def _key(r: dict):
        sc = r.get("score")
        return (int(_GRADE_RANK.get(str(r.get("grade")), 3)),
                -float(sc) if isinstance(sc, (int, float)) else 1e9)
    rows.sort(key=_key)
    return rows[:max(1, n)]


def _factor_contrib(t: dict, cfg: Config) -> str:
    """因子分解与主贡献项（程序算，免得 AI 自己乘错）。"""
    w = {"V": float(getattr(cfg, "w_value", 0.3)), "Q": float(getattr(cfg, "w_quality", 0.4)),
         "M": float(getattr(cfg, "w_momentum", 0.15)), "L": float(getattr(cfg, "w_lowvol", 0.15))}
    parts, best = [], None
    for k, col in (("V", "f_value"), ("Q", "f_quality"), ("M", "f_momentum"), ("L", "f_lowvol")):
        z = _fnum(t.get(col))
        if z is None:
            continue
        c = z * w[k]
        parts.append(f"{k}{z:+.2f}×{w[k]:.2f}")
        if best is None or c > best[1]:
            best = (k, c)
    if not parts:
        return ""
    name = {"V": "价值", "Q": "质量", "M": "动量", "L": "低波"}
    tail = f"｜主贡献 {name[best[0]]}{best[1]:+.2f}" if best else ""
    return " ".join(parts) + tail


def _facts_line(i: int, r: dict, cfg: Config) -> str:
    """单只事实（3 行）：所有数字由程序格式化，AI 只能引用这些。"""
    t, d, row = r["t"], r["d"], r["row"]
    code, name = r["code"], str(t.get("name", ""))
    fc = _fnum(t.get("floatcap"))
    fc_s = f"{fc / 1e8:.0f}亿" if fc else "—"
    l1 = (f"{i}. {name}({code}) {t.get('industry', '—')}｜档={r['grade']}"
          f"｜规则建议={d.get('rec', '—')}｜精调分{_num(t.get('score_adj'), '{:.2f}')}"
          f"(榜#{_num(t.get('rank'), '{:.0f}')})｜现价{_num(t.get('price'))} "
          f"今{_num(t.get('pct'), '{:+.2f}%')} 60日{_num(t.get('ret_60'), '{:+.1f}%')} "
          f"PE{_num(t.get('pe'), '{:.1f}')} PB{_num(t.get('pb'))} 流通{fc_s} "
          f"换手20日{_num(t.get('turnover20'), '{:.2f}%')}")
    cash = _fnum(row.get("cash_ratio"))
    cashw = _fnum(row.get("cash_ratio_w"))
    cash_s = _num(cash)
    if cashw is not None and cash is not None:
        cash_s += f"(三期加权{cashw:.2f})"
    l2 = ("  财务: "
          f"ROE最近{_num(row.get('roe_recent'), '{:.1f}')}%"
          f"({_num(row.get('roe_n'), '{:.0f}')}/{_num(row.get('roe_years'), '{:.0f}')}年达标) "
          f"加权{_num(row.get('roe_w'), '{:.1f}')}% 现金/净利{cash_s} "
          f"毛利{_num(row.get('gross_margin'), '{:.1f}')}% 负债{_num(row.get('debt'))}% "
          f"应收/营收{_num(row.get('ar_ratio'), '{:.0%}')} "
          f"商誉/净资产{_num(row.get('goodwill_ratio'), '{:.1%}')}"
          f"｜利润质量: 扣非同比{_num(row.get('deduct_yoy'), '{:+.1f}%')} "
          f"扣非/归母{_num(row.get('deduct_ratio'), '{:.0%}')} "
          f"投资+公允/归母{_num(row.get('invest_ratio'), '{:+.0%}')}")
    pat = [x for f, x in (("pattern_yearly", "回踩年线"), ("pattern_platform", "平台突破")) if d.get(f)]
    l3 = ("  筹码/技术: "
          f"获利盘{_num(d.get('profit'), '{:.0%}')} "
          f"价/成本线{_num(d.get('close_vs_cost'), '{:+.1%}')} "
          f"90%集中{_num(d.get('conc90'), '{:.0%}')} 量比{_num(d.get('vol_ratio'))} "
          f"均线{d.get('ma_state', '—')} 主力成本{_num(d.get('main_cost'))} "
          f"买点{_num(d.get('buy'))}/止损{_num(d.get('stop'))}")
    if pat:
        l3 += " 形态:" + ",".join(pat)
    fac = _factor_contrib(t, cfg)
    if fac:
        l3 += "｜因子 " + fac
    return "\n".join([l1, l2, l3])


def _facts(top: list[dict], deep: list[dict], cfg: Config) -> str:
    """全部候选的事实包（覆盖全榜，AI 才能做横向对比与"规则口径失效"判断）。"""
    dmap = {str(r.get("code", "")).zfill(6): r for r in deep}
    rows = []
    for t in top:
        c = str(t.get("code", "")).zfill(6)
        d = dmap.get(c, {})
        m = _merge_row(t, d)
        s = _fnum(t.get("score_adj"))
        if s is None:
            s = _fnum(t.get("score"))
        rows.append({"t": t, "d": d, "row": m, "code": c,
                     "grade": grade_stock(m, cfg), "score": s if s is not None else -1e9})
    return "\n".join(_facts_line(i, r, cfg) for i, r in enumerate(rows, 1))


def _prev_top_codes(cfg: Config) -> tuple[str, set[str]] | None:
    """前一交易日快照里 rank≤top_n 的代码集合（判"榜单重合"）；返回 (日期, 代码集) 或 None。"""
    import csv as _csv
    import glob
    today = dt.date.today().strftime("%Y%m%d")
    cands = [p for p in glob.glob(os.path.join(getattr(cfg, "history_dir", ""), "*.csv"))
             if re.match(r"^\d{8}\.csv$", os.path.basename(p))]
    prev = [p for p in cands if os.path.basename(p)[:8] < today]
    if not prev:
        return None
    path = sorted(prev)[-1]
    try:
        out = set()
        with open(path, encoding="utf-8-sig") as f:
            for row in _csv.DictReader(f):
                rk = _fnum(row.get("rank"))
                if rk is not None and rk <= float(getattr(cfg, "top_n", 50)):
                    out.add(str(row.get("code", "")).zfill(6))
        return (os.path.basename(path)[:8], out) if out else None
    except Exception:
        return None


def _context(meta: dict, top: list[dict], cfg: Config) -> str:
    """组合层与数据可信度（程序口径，AI 不得改写数字）。"""
    segs = [f"股票池：{meta.get('universe', '—')}",
            f"因子权重(目标方差占比)：{weights_label(meta)}"]
    if meta.get("data_time"):
        segs.append(f"快照时刻：{meta['data_time']}"
                    + ("（复用当日已落库快照，非实时）" if meta.get("stale_db") else ""))
    if meta.get("degraded"):
        segs.append("⚠ 数据已降级（非东财源）：行业/动量/深检可能缺失，综合分不可比")
    cov = _fnum(meta.get("kline_coverage"))
    if cov is not None:
        segs.append(f"K线覆盖 {cov:.0%}"
                    + ("（<90%：动量/流动性/低波对缺失股票静默失效）" if cov < 0.9 else "（完整）"))
    va = meta.get("var_attr") or {}
    tgt = meta.get("target") or {}
    if va and tgt:
        nm = {"f_value": "价值", "f_quality": "质量", "f_momentum": "动量", "f_lowvol": "低波"}
        segs.append("实测方差占比：" + "·".join(
            f"{nm[k]}{float(va[k]):.0%}(目标{float(tgt.get(k, 0)):.0%})"
            for k in nm if k in va))
    if meta.get("var_attr_warn"):
        segs.append("归因偏离告警：" + "、".join(map(str, meta["var_attr_warn"])))
    if meta.get("report_period"):
        segs.append(f"财务截至 {meta['report_period']}（披露 {meta.get('notice_date_max', '—')}）")
    inds: dict[str, int] = {}
    for t in top:
        k = str(t.get("industry") or "—")
        inds[k] = inds.get(k, 0) + 1
    if inds:
        top3 = sorted(inds.items(), key=lambda kv: -kv[1])[:3]
        segs.append(f"榜内行业 {len(inds)} 个，最多：" + "、".join(f"{k}{v}只" for k, v in top3))
    prev = _prev_top_codes(cfg)
    if prev:
        pday, pcodes = prev
        cur = {str(t.get("code", "")).zfill(6) for t in top}
        segs.append(f"与上一存档（{pday}）榜单重合 {len(cur & pcodes)}/{len(cur)} 只"
                    f"（新进 {len(cur - pcodes)} 只）")
    return "\n".join(segs)


# ---------------- AI 调用 ----------------

def _parse_content(data: dict, cfg: Config) -> str:
    """非流式响应 → 正文。保留 v7 的校验与推理模型兜底逻辑。"""
    try:
        choice = data["choices"][0]
        msg = choice["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"响应结构异常: {e} | 响应前300字符: {json.dumps(data, ensure_ascii=False)[:300]}") from e
    # 推理模型（deepseek-reasoner/nemotron-bolt 等）：思考过程在 reasoning_content，正文在 content。
    # content 为 null 常见于 max_tokens 被思考吃光（finish_reason=length）——思考过程不能当解读交付，
    # 默认直接报错并提示调大 AI_MAX_TOKENS；个别把正文放思考字段的服务可开 AI_USE_REASONING_CONTENT=1。
    content = msg.get("content")
    if content is None:
        reason = choice.get("finish_reason")
        if cfg.ai_use_reasoning and msg.get("reasoning_content"):
            content = msg["reasoning_content"]
        elif reason == "length" or msg.get("reasoning_content"):
            raise RuntimeError(
                f"模型只返回了思考过程、正文未生成（finish_reason={reason}，"
                f"max_tokens={cfg.ai_max_tokens}）。调大 AI_MAX_TOKENS，"
                f"或换非推理模型（如 deepseek-chat/gpt-4o-mini）。")
        else:
            raise RuntimeError(
                f"模型返回空 content: finish_reason={reason}, "
                f"message字段={list(msg)}, 响应前300字符: {json.dumps(data, ensure_ascii=False)[:300]}")
    if not content:
        raise RuntimeError(f"模型返回空内容: finish_reason={choice.get('finish_reason')}, message字段={list(msg)}")
    return content.strip()


def _stream_content(r: "requests.Response", deadline: float) -> str:
    """SSE 流式累积 content：每收到一个 chunk 就是一次活跃心跳，
    读超时只按单 chunk 计（15s），总时长由调用方 deadline（=ai_timeout）兜底。
    解决长生成在非流式下 300s 无首字节被整体 Read timed out 的根因。"""
    parts: list[str] = []
    for line in r.iter_lines(decode_unicode=True):
        if time.time() > deadline:
            raise TimeoutError(f"流式生成总时长超过预算（{int(cfg_ai_timeout_budget())}s）")
        if not line:
            continue
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        ch = obj.get("choices") or []
        if not ch:
            continue
        delta = ch[0].get("delta") or {}
        c = delta.get("content")
        if isinstance(c, str) and c:
            parts.append(c)
    return "".join(parts).strip()


_AI_TIMEOUT_BUDGET: int = 300


def cfg_ai_timeout_budget() -> int:
    return _AI_TIMEOUT_BUDGET


def _chat_once(cfg: Config, payload: dict, stream: bool) -> str:
    """单次 POST（流式或非流式）。总预算 = ai_timeout，超时抛 TimeoutError。"""
    url = cfg.ai_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg.ai_api_key}", "Content-Type": "application/json"}
    budget = int(getattr(cfg, "ai_timeout", 90) or 90)
    global _AI_TIMEOUT_BUDGET
    _AI_TIMEOUT_BUDGET = budget
    deadline = time.time() + budget
    if stream:
        payload = dict(payload, stream=True)
        r = requests.post(url, headers=headers, json=payload, stream=True,
                          timeout=(min(30, max(5, budget // 4)), 15))
        r.raise_for_status()
        return _stream_content(r, deadline)
    r = requests.post(url, headers=headers, json=payload, timeout=budget)
    r.raise_for_status()
    return _parse_content(r.json(), cfg)


def _ai_models(cfg: Config) -> list[str]:
    """候选模型（去重保序）：主模型 AI_MODEL → AI_FALLBACK_MODELS。"""
    raw = [getattr(cfg, "ai_model", "") or ""]
    raw += list(getattr(cfg, "ai_fallback_models", None) or [])
    out: list[str] = []
    for m in raw:
        m = str(m).strip()
        if m and m not in out:
            out.append(m)
    return out


# 思考吃光 max_tokens 时同模型翻倍重试的上限（不再往上加，超时风险交给 ai_timeout 判断）。
_MAX_TOKENS_CAP = 65536


def _call(cfg: Config, prompt: str, start: int = 0) -> str:
    """调用模型。主模型失败（超时/4xx/5xx/空内容）→ 按 AI_FALLBACK_MODELS 顺序兜底。

    start: 从候选列表第几个模型开始（_call_json 第二次尝试时用来直接换下一个模型）。
    """
    stream = bool(getattr(cfg, "ai_stream", True))
    models = _ai_models(cfg)
    if not models:
        raise RuntimeError("未配置 AI_MODEL")
    start = max(0, min(int(start), len(models) - 1))
    last: Exception | None = None
    timeout_s = float(getattr(cfg, "ai_timeout", 90) or 90)
    for idx in range(start, len(models)):
        model = models[idx]
        mt = int(cfg.ai_max_tokens or 8192)
        payload = {"model": model,
                   "messages": [{"role": "system", "content": _SYSTEM},
                                {"role": "user", "content": prompt}],
                   "temperature": cfg.ai_temperature, "max_tokens": mt}
        last = None
        for attempt in range(2):
            t0 = time.time()
            try:
                out = _chat_once(cfg, payload, stream)
                if model != models[0]:
                    print(f"[ai] 备用模型生效：{model}", file=sys.stderr)
                return out
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError,
                    requests.exceptions.HTTPError, RuntimeError) as e:
                elapsed = time.time() - t0
                last = e
                # 只对「快速失败」重试：>30s 的读超时=服务慢/排队，重试大概率再白等 5 分钟，
                # 直接放弃走备用模型/降级；4xx（401/404/模型下线）重试无意义，换下一个模型。
                if isinstance(e, requests.exceptions.Timeout) and elapsed > 30:
                    break
                if isinstance(e, requests.exceptions.HTTPError) and e.response is not None \
                        and e.response.status_code < 500:
                    break
                if isinstance(e, RuntimeError):
                    # 「只返回了思考过程」= 思考把 max_tokens 吃光（finish_reason=length）：
                    # 按 1.5~2 倍输出预算（本单用 double）同模型再试一次（12-31 起主模型
                    # 每天 16384 被吃光 → 此前直接切备用，等于每次白等 2.5 分钟）；
                    # 只在时间预算够（首轮耗时×2 未超 ai_timeout）时才试，否则直接切备用。
                    if ("只返回了思考过程" in str(e) and attempt == 0
                            and mt < _MAX_TOKENS_CAP and elapsed * 2 < timeout_s):
                        mt = min(_MAX_TOKENS_CAP, mt * 2)
                        payload["max_tokens"] = mt
                        print(f"[ai] {model} 思考把 max_tokens 吃光，同模型把预算翻倍到 {mt} 再试",
                              file=sys.stderr)
                        continue
                    break   # 空 content：同模型重试无意义
                print(f"[ai] 网络异常（第{attempt + 1}次重试，已等{elapsed:.0f}s）：{e}",
                      file=sys.stderr)
                time.sleep(2)
        if idx + 1 < len(models):
            print(f"[ai] 模型 {model} 失败（{type(last).__name__ if last else '?'}: "
                  f"{str(last)[:160]}），切换备用模型 {models[idx + 1]}", file=sys.stderr)
    assert last is not None
    raise last


_JSON_RE = re.compile(r"\{.*\}", re.S)
_CODE_RE = re.compile(r"\((\d{6})\)")


def _parse_json(text: str) -> dict:
    """从模型回复里抠 JSON（容忍 ```json 包裹与前后说明文字）。"""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = _JSON_RE.search(t)
        if not m:
            raise
        return json.loads(m.group(0))


def _digest_chars(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _schema1(cfg: Config) -> str:
    return (
        "严格输出 JSON（不要 markdown 代码块、不要任何解释文字），字段如下：\n"
        "{\n"
        '  "verdict": "一句话：今天这张榜能不能用、最该注意什么（≤80字）",\n'
        '  "strategy": "交易策略（仅技术/筹码视角）：几成仓、节奏、等回踩/不追高、止损纪律（≤200字）",\n'
        '  "good": "优质股的共同特征与代表个股的原因（≤120字，引用数字）",\n'
        '  "warn": "有雷股的共同雷点、最该回避的和理由（≤120字，引用数字）",\n'
        '  "top_program": [{"code":"6位代码","why":"为什么它配得上程序前十（≤60字）",'
        '"edge":"它相对同期其他票独有的优势（≤40字）","risk":"最大风险（≤40字）",'
        '"invalid":"作废条件：价格/财报口径（≤40字）"}],\n'
        '  "top_ai": [{"code":"6位代码","why":"为什么进你的前十（只写基本面理由，不写筹码/价格）",'
        '"vs":"与程序排名的分歧点（≤40字）","chip":"筹码/趋势特征（≤50字，别重复 why）",'
        '"buy":"买点/止损/作废条件（≤50字）"}]\n'
        "}\n"
        f"top_program 必须覆盖程序前十（不足 {cfg.ai_focus_n} 只时给全部），只允许用事实包里出现的 code；"
        f"top_ai 最多 {cfg.ai_cand_n} 只，从全榜里挑、优先程序十名以后，与 top_program 重合的不要重复。"
        "所有字段合计不超过 8000 字（建议 4000-6000 字），宁短勿长。"
    )


def _schema2(cfg: Config) -> str:
    return (
        "严格输出 JSON（不要 markdown 代码块、不要任何解释文字），字段如下：\n"
        "{\n"
        '  "golden": [{"code":"6位代码","why":"三项条件各对应哪条数据（≤50字）"}],\n'
        '  "watch": [{"code":"6位代码","why":"为什么先观察、等什么信号（≤50字）"}],\n'
        '  "trap": [{"code":"6位代码","why":"三条坏条件各对应哪条数据（≤50字）"}],\n'
        '  "discipline": ["执行铁律，每条≤30字，最多7条"],\n'
        '  "trap_check": "黄金坑 vs 价值陷阱判别条件，高度浓缩（≤150字）",\n'
        '  "blindspots": "数据边界与必须人工核对的事（≤120字）"\n'
        "}\n"
        "golden/watch/trap 三组互斥：每只股票只能进一组，优先级 雷区>黄金坑>买入观察；"
        f"每组最多 {min(5, cfg.ai_cand_n)} 只，可为空数组。只允许用事实包里出现的 code。"
    )


def _prompt1(meta: dict, top: list[dict], deep: list[dict], cfg: Config) -> str:
    focus = program_focus(top, deep, cfg)
    focus_s = "\n".join(f"{i}. {r['t'].get('name')}({r['code']}) 档={r['grade']}"
                        for i, r in enumerate(focus, 1))
    return (
        "任务：为今天的 A 股多因子选股结果写一份交易备忘录。读的人会看表格，"
        "所以你要给的是判断，不是复述数据。你同时是【基本面分析师】和【技术·筹码分析师】，"
        "一次输出两种视角（字段分区：基本面写 why/good/warn，技术筹码写 strategy/chip/buy）。\n\n"
        "【程序前十（按 档位 优质>一般>有雷、同档精调分降序，确定性排序）】\n"
        f"{focus_s}\n\n"
        + _RULES + "\n\n"
        "【写法要求】\n"
        "1. verdict 先回答：今天这张榜该不该动手、主要靠什么因子、最大的坑在哪。\n"
        "2. good/warn 只写原因，档位只数与代表个股由程序在渲染时给出，你自己不要数数量。\n"
        "3. top_program 逐只写：why 要说出它凭什么在榜上（因子贡献/财务或筹码的具体数字），"
        "edge 写它相对同批票的独有优势，risk 写最大风险，invalid 写作可验证的作废条件"
        "（跌破某价位/某财报口径恶化）。\n"
        "4. top_ai 是你自己的前十：从全榜 50 只里挑，优先程序十名以后，也可以从规则判『有雷』"
        "里挑你认为误判的（必须用事实包数字说明为什么规则口径失效）。why 只写基本面理由"
        "（不写筹码/价格），vs 写与程序排序的分歧点，chip 写筹码/趋势特征，buy 写买点/止损/作废条件。"
        "与 top_program 重合的不要在 top_ai 重复。\n"
        "5. 禁止：编造数字、引用外部新闻、写『注意风险/值得关注/或将』这类空话、"
        "重复表格里已有的价格罗列。\n\n"
        + _schema1(cfg) + "\n\n"
        "【组合层与数据可信度（程序口径）】\n" + _context(meta, top, cfg) + "\n\n"
        "【事实包（全榜，每只三行：概览 / 财务与利润质量 / 筹码技术因子）】\n"
        + _facts(top, deep, cfg) + "\n\n" + _DATA_NOTE
    )


def _prompt2(meta: dict, top: list[dict], deep: list[dict], cfg: Config, view: str) -> str:
    groups = grade_groups(top, deep, cfg)
    return (
        "任务：你是交易员兼风控官，对下面这份已完成的量化选股分析做终审。只做三件事：\n"
        "1) 把股票分成三组（互斥，优先级 雷区>黄金坑>买入观察）：\n"
        "   golden=黄金坑：好基本面+好筹码+好周期，可分批左侧潜伏；\n"
        "   watch=买入观察：基本面/位置不差但时机未到，写清等什么信号；\n"
        "   trap=雷区：坏基本面/坏筹码/坏周期，无论跌多深不碰。\n"
        "2) discipline：执行铁律，固定框架（分批建仓、单票仓位上限、止损、不追高、财报红线）"
        "内补细节，每条≤30字，最多7条。\n"
        "3) trap_check：黄金坑 vs 价值陷阱判别条件高度浓缩；blindspots：数据边界。\n\n"
        + _RULES + "\n\n"
        "【规则档位（供核对；你的分类与规则档位冲突时，在 why 里说明为什么规则口径失效）】\n"
        + _grades_to_text(groups) + "\n\n"
        "【前序分析（基本面/技术筹码）】\n" + view + "\n\n"
        "【事实包】\n" + _facts(top, deep, cfg) + "\n\n" + _DATA_NOTE
        + "\n\n" + _schema2(cfg)
    )


def _bad_codes(obj: dict, allow: dict[str, str]) -> list[str]:
    """所有 code 必须在当日名单内（防编造代码）；返回违规描述。"""
    bad: list[str] = []
    for key in ("top_program", "top_ai", "avoid", "golden", "watch", "trap"):
        for it in obj.get(key) or []:
            if not isinstance(it, dict):
                continue
            c = str(it.get("code", "")).zfill(6)
            if c not in allow:
                bad.append(f"{key} 里的 {c} 不在今日候选名单")
    for key in ("verdict", "good", "warn", "blindspots"):
        for c in _CODE_RE.findall(str(obj.get(key) or "")):
            if c not in allow:
                bad.append(f"{key} 提到 {c} 但不在今日候选名单")
    return bad


def _dedupe_three(obj2: dict) -> dict:
    """golden/watch/trap 三组互斥：优先级 雷区(trap)>黄金坑(golden)>买入观察(watch)。"""
    seen: set[str] = set()
    out: dict[str, list] = {}
    for key in ("trap", "golden", "watch"):
        items = []
        for it in (obj2.get(key) or []):
            if not isinstance(it, dict):
                continue
            c = str(it.get("code", "")).zfill(6)
            if c in seen:
                continue
            seen.add(c)
            items.append(it)
        out[key] = items
    return out


def _render_digest(obj1: dict, obj2: dict | None, top: list[dict], deep: list[dict],
                   cfg: Config) -> str:
    """两阶段 JSON → markdown。

    名称/价格/档位全部由程序填，AI 只提供文字；top_ai 与程序前十重合的过滤
    （两者重复保留其一）；golden/watch/trap 互斥（优先级 雷区>黄金坑>买入观察）。
    """
    dmap = {str(r.get("code", "")).zfill(6): r for r in deep}
    tmap = {str(r.get("code", "")).zfill(6): r for r in top}
    groups = grade_groups(top, deep, cfg)
    n = {k: len(v) for k, v in groups.items()}

    def nm(c: str) -> str:
        c = str(c).zfill(6)
        return f"{(tmap.get(c) or {}).get('name', '')}({c})"

    def grade_of(c: str) -> str:
        cc = str(c).zfill(6)
        return grade_stock(_merge_row(tmap.get(cc, {}), dmap.get(cc, {})), cfg)

    def px(c: str) -> str:
        cc = str(c).zfill(6)
        t = tmap.get(cc) or {}
        d = dmap.get(cc) or {}
        return f"现价{_num(t.get('price'))}｜{grade_of(cc)}｜规则建议{d.get('rec', '—')}"

    out = ["### AI 核心结论", _clip_t(obj1.get("verdict"), 300), "",
           f"- 优质 {n['优质']} 只 / 一般 {n['一般']} 只 / 有雷 {n['有雷']} 只（规则档位，可复现）",
           f"- 优质：{_clip_t(obj1.get('good'), 300)}",
           f"- 有雷：{_clip_t(obj1.get('warn'), 300)}"]
    if obj1.get("strategy"):
        out += ["", "### 交易策略（技术/筹码视角）", _clip_t(obj1.get("strategy"), 320)]

    focus = {r["code"] for r in program_focus(top, deep, cfg)}
    tp = [it for it in (obj1.get("top_program") or []) if isinstance(it, dict)
          and str(it.get("code", "")).zfill(6) in tmap]
    if tp:
        out += ["", f"### 基本面解读 · 程序 TOP{len(tp)}"]
        for i, it in enumerate(tp, 1):
            c = str(it["code"]).zfill(6)
            out.append(f"**{i}. {nm(c)}** {px(c)}")
            if it.get("why"):
                out.append(f"- 入选：{_clip_t(it['why'], 120)}")
            if it.get("edge"):
                out.append(f"- 独有：{_clip_t(it['edge'], 80)}")
            if it.get("risk"):
                out.append(f"- 风险：{_clip_t(it['risk'], 80)}")
            if it.get("invalid"):
                out.append(f"- 作废：{_clip_t(it['invalid'], 80)}")

    # AI 推荐 TOP：与程序前十重合的过滤（重复保留其一=程序段）
    seen = set(focus)
    ta: list[dict] = []
    for it in (obj1.get("top_ai") or []):
        if not isinstance(it, dict):
            continue
        c = str(it.get("code", "")).zfill(6)
        if c in tmap and c not in seen:
            seen.add(c)
            ta.append(it)
    ta = ta[: int(cfg.ai_cand_n)]
    if ta:
        out += ["", f"### 基本面解读 · AI 推荐 TOP{len(ta)}"]
        for it in ta:
            c = str(it["code"]).zfill(6)
            line = f"- **{nm(c)}** {px(c)}：{_clip_t(it.get('why'), 120)}"
            if it.get("vs"):
                line += f"（分歧：{_clip_t(it['vs'], 80)}）"
            out.append(line)

        deep_lines = []
        for it in ta:
            c = str(it["code"]).zfill(6)
            parts = []
            if it.get("chip"):
                parts.append(f"筹码/趋势：{_clip_t(it['chip'], 100)}")
            if it.get("buy"):
                parts.append(f"买点/止损：{_clip_t(it['buy'], 100)}")
            if parts:
                deep_lines.append(f"- **{nm(c)}**：{'；'.join(parts)}")
        if deep_lines:
            out += ["", "### 深度复盘 · AI 推荐 TOP（技术/筹码视角）"] + deep_lines
    elif obj1.get("top_ai"):
        out += ["", "### 基本面解读 · AI 推荐 TOP",
                "- 今日 AI 前十与程序前十完全重合，无额外标的。"]

    # ---- 交易员·风控终审（第二阶段单独调用；失败时只缺这一段）----
    if obj2:
        o2 = _dedupe_three(obj2)
        for key, title, conflict in (
                ("golden", "黄金坑（好基本面+好筹码+好周期）", "有雷"),
                ("watch", "买入观察（等信号）", "有雷"),
                ("trap", "雷区（不碰）", "优质")):
            items = [it for it in (o2.get(key) or []) if isinstance(it, dict)
                     and str(it.get("code", "")).zfill(6) in tmap][:5]
            if not items:
                continue
            out += ["", f"### 交易员·风控终审 · {title}"]
            for it in items:
                c = str(it["code"]).zfill(6)
                line = f"- **{nm(c)}** {px(c)}：{_clip_t(it.get('why'), 100)}"
                if conflict and grade_of(c) == conflict:
                    line += f"（⚠ 规则判{conflict}，AI 认为口径失效）"
                out.append(line)

        disc = [str(x) for x in (o2.get("discipline") or [])][:7] or _DISCIPLINE_DEFAULT
        out += ["", "### 纪律清单（执行层面铁律）"]
        out += [f"- {_clip_t(x, 40)}" for x in disc]

        out += ["", "### 黄金坑 vs 价值陷阱 判别",
                _clip_t(o2.get("trap_check") or _TRAP_CHECK_DEFAULT, 300)]
        out += ["", "### 数据边界",
                _clip_t(o2.get("blindspots") or _BLINDSPOTS_DEFAULT, 240)]
    else:
        out += ["", "### 交易员·风控终审",
                "（本次 AI 终审未生成；规则档位见结论与表格。）"]

    out.append("\n（AI 判断基于程序给出的事实包；档位与所有数字由程序计算，可自行核对原始财报。"
               "仅供研究参考，不构成投资建议。）")
    return "\n".join(out)


def _call_json(cfg: Config, prompt: str, allow: dict[str, str], name: str) -> dict:
    """调用并校验 JSON（2 次尝试，代码必须在当日名单内）。"""
    obj: dict = {}
    problems: list[str] = []
    for attempt in range(2):
        text = _call(cfg, prompt) if attempt == 0 else \
            _call(cfg, prompt + "\n\n【上一次输出不合规，请修正后重新输出完整 JSON】\n"
                  + "；".join(problems[:8]), start=attempt)
        try:
            obj = _parse_json(text)
        except Exception as e:
            problems = [f"无法解析为 JSON（{type(e).__name__}）"]
            print(f"[ai] {name} JSON 解析失败（第{attempt + 1}次）：{e}", file=sys.stderr)
            print(f"[ai] 原文前600字: {text[:600]!r}", file=sys.stderr)
            continue
        problems = _bad_codes(obj, allow)
        if problems:
            print(f"[ai] {name} 代码校验失败（第{attempt + 1}次）：{'；'.join(problems[:5])}",
                  file=sys.stderr)
            continue
        break
    if not obj:
        raise RuntimeError(f"{name}未返回可解析的结构化解读"
                           + (f"：{'；'.join(problems)}" if problems else ""))
    if problems:
        # 第二次仍不合规：剔除违规条目而不是丢弃整份解读
        for key in ("top_program", "top_ai", "avoid", "golden", "watch", "trap"):
            obj[key] = [it for it in (obj.get(key) or []) if isinstance(it, dict)
                        and str(it.get("code", "")).zfill(6) in allow]
    return obj


def _view_text(obj1: dict, top: list[dict], deep: list[dict], cfg: Config) -> str:
    """终审阶段的参考：第一阶段观点摘要（名称/代码对齐，不含终审占位）。"""
    tmap = {str(r.get("code", "")).zfill(6): r for r in top}

    def nm(c: str) -> str:
        c = str(c).zfill(6)
        return f"{(tmap.get(c) or {}).get('name', '')}({c})"

    lines = ["【AI 核心结论】" + str(obj1.get("verdict", "")),
             "【交易策略】" + str(obj1.get("strategy", "")),
             "【优质共性】" + str(obj1.get("good", "")),
             "【有雷共性】" + str(obj1.get("warn", ""))]
    for it in (obj1.get("top_program") or []):
        if isinstance(it, dict) and str(it.get("code", "")).zfill(6) in tmap:
            c = str(it["code"]).zfill(6)
            lines.append(f"程序TOP {nm(c)}：{_clip(it.get('why'), 100)}"
                         f"｜风险：{_clip(it.get('risk'), 60)}")
    for it in (obj1.get("top_ai") or []):
        if isinstance(it, dict) and str(it.get("code", "")).zfill(6) in tmap:
            c = str(it["code"]).zfill(6)
            lines.append(f"AI自选 {nm(c)}：{_clip(it.get('why'), 100)}"
                         f"｜筹码：{_clip(it.get('chip'), 60)}"
                         f"｜买点：{_clip(it.get('buy'), 60)}")
    return "\n".join(lines)


def digest(cfg: Config, top: list[dict], deep: list[dict], meta: dict) -> str:
    """两阶段：①基本面+技术筹码一次产出 ②风控终审单独调用；渲染 ≤AI_DIGEST_CHARS 字。

    阶段②失败只缺终审段；阶段①失败整体降级为程序规则摘要（ai_interpret 兜底）。
    """
    allow = {str(t.get("code", "")).zfill(6): str(t.get("name", "")) for t in top}
    obj1 = _call_json(cfg, _prompt1(meta, top, deep, cfg), allow, "基本面/技术")
    obj2: dict | None = None
    try:
        obj2 = _call_json(cfg, _prompt2(meta, top, deep, cfg, _view_text(obj1, top, deep, cfg)),
                          allow, "风控终审")
    except Exception as e:
        print(f"[ai] 风控终审生成失败，仅推送前半部分：{e}", file=sys.stderr)
    md = _render_digest(obj1, obj2, top, deep, cfg)
    limit = int(getattr(cfg, "ai_digest_chars", 8000) or 8000)
    if _digest_chars(md) > limit:
        print(f"[ai] 解读 {_digest_chars(md)} 字超上限 {limit}，截断", file=sys.stderr)
        md = md[: limit] + "\n\n（已按字数上限截断）"
    print(f"[ai] 解读 {_digest_chars(md)} 字")
    return md


# ---------------- full 模式（旧三节，仅归档） ----------------

def _deep_numbers(d: dict, cfg: Config) -> str:
    """深度数字行：把徽章背后的原始数字喂给 AI（字段缺失显示 —，不硬凑）。"""
    segs: list[str] = []

    fs: list[str] = []
    roe = _num(d.get("roe_recent"), "{:.0f}%")
    if roe != "—":
        s = f"ROE {roe}({_num(d.get('roe_n'), '{:.0f}')}/{_num(d.get('roe_years'), '{:.0f}')}年)"
        cv = d.get("roe_cv")
        if cv is not None and cv == cv and cv <= cfg.roe_cv_max:
            s += "·稳定✓"
        fs.append(s)
    for label, key, fmt in (("净利", "np_yoy", "{:+.0f}%"), ("营收", "revenue_yoy", "{:+.0f}%"),
                            ("毛利", "gross_margin", "{:.0f}%"), ("负债", "debt", "{:.0f}%"),
                            ("现金/净利", "cash_ratio_w", "{:.2f}"),
                            ("扣非同比", "deduct_yoy", "{:+.0f}%"),
                            ("扣非/归母", "deduct_ratio", "{:.0%}"),
                            ("投资+公允/归母", "invest_ratio", "{:+.0%}")):
        v = _num(d.get(key), fmt)
        if v != "—":
            fs.append(f"{label} {v}")
    if not any(x.startswith("现金/净利") for x in fs):
        v = _num(d.get("cash_ratio"), "{:.2f}")
        if v != "—":
            fs.append(f"现金/净利 {v}")
    for label, key, fmt in (("应收", "ar_ratio", "{:.0%}"), ("商誉", "goodwill_ratio", "{:.0%}")):
        v = _num(d.get(key), fmt)
        if v != "—":
            fs.append(f"{label} {v}")
    if fs:
        segs.append("基本面: " + " ".join(fs))

    cs: list[str] = []
    if d.get("chip_ok"):
        cs.append(f"获利盘{_num(d.get('profit'), '{:.0%}')}")
        cs.append(f"价/成本线{_num(d.get('close_vs_cost'), '{:+.0%}')}")
        cs.append(f"90%集中{_num(d.get('conc90'), '{:.0%}')}")
        cs.append(f"量比{_num(d.get('vol_ratio'), '{:.2f}')}")
        cs.append(f"主力成本{_num(d.get('main_cost'), '{:.2f}')}")
    if cs:
        segs.append("筹码: " + " ".join(cs))

    fst = d.get("fund_state")
    if fst and fst != "无":
        s = f"大基金{fst}"
        rc = d.get("ratio_change")
        if rc is not None and rc == rc:
            s += f"({rc:+.1f}pp)"
        nm = d.get("names")
        if nm:
            s += "·" + ",".join(str(x) for x in nm[:2])
        segs.append(s)

    pat = [t for f, t in (("pattern_yearly", "回踩年线✓"), ("pattern_platform", "平台突破✓"))
           if d.get(f)]
    if pat:
        segs.append("形态: " + " ".join(pat))

    return " | ".join(segs)


def _stock_lines(top: list[dict], deep: list[dict], cfg: Config, limit: int = 0) -> str:
    """候选行文本（按 code 对齐 top/deep——二者顺序不可假设一致，zip 会错位）。"""
    deep_by = {str(d.get("code", "")).zfill(6): d for d in deep}
    pool = top[:limit] if limit and limit > 0 else top
    lines: list[str] = []
    for i, t in enumerate(pool, 1):
        code = str(t.get("code", "")).zfill(6)
        d = deep_by.get(code) or {}
        name = d.get("name") or t.get("name", "")
        score = t.get("score_adj", t.get("score", ""))
        fc = t.get("floatcap")
        fc_s = f"{fc / 1e8:.0f}亿" if isinstance(fc, (int, float)) and fc == fc else "—"
        quick = (
            f"{i}. {name}({code}) {t.get('industry', '')} 现价{_num(t.get('price'), '{:.2f}')} "
            f"今{_num(t.get('pct'), '{:+.2f}%')} 60日{_num(t.get('ret_60'), '{:+.1f}%')} "
            f"PE{_num(t.get('pe'), '{:.1f}')} PB{_num(t.get('pb'), '{:.2f}')} "
            f"流通{fc_s} 换手{_num(t.get('turnover'), '{:.1f}%')} 综合分{score} | "
            f"{d.get('rec', '—')} | 买入{_num(d.get('buy'), '{:.2f}')}/止损{_num(d.get('stop'), '{:.2f}')} | "
            f"{d.get('badges', '—')}"
        )
        if i <= cfg.ai_deep_top and d:
            deep_line = _deep_numbers(d, cfg)
            lines.append(quick)
            if deep_line:
                lines.append(f"    · {deep_line}")
        else:
            lines.append(quick)
    return "\n".join(lines)


_DUP_CODE_RE = re.compile(r"\((\d{6})\)")
_DUP_SEC_RE = re.compile(r"^(#{1,3}\s|【|⚠️|💡|📋|🎯|■|▶)|（\d+\s*只）")


def _find_dup_codes(text: str) -> list[tuple[str, list[str]]]:
    """检测同一代码是否出现在多个分档段落（互斥分档不允许跨段重复点名）。"""
    sections: list[tuple[str, str]] = []
    cur_title, cur = "开头", []
    for ln in text.splitlines():
        s = ln.strip()
        if _DUP_SEC_RE.search(s):
            if cur:
                sections.append((cur_title, "\n".join(cur)))
            cur_title = s[:30]
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        sections.append((cur_title, "\n".join(cur)))
    loc: dict[str, list[str]] = {}
    for title, body in sections:
        for c in set(_DUP_CODE_RE.findall(body)):
            loc.setdefault(c, []).append(title)
    return [(c, ts) for c, ts in loc.items() if len(ts) > 1]


def _grades_to_text(groups: dict[str, list[tuple[str, str]]]) -> str:
    return "\n".join(
        f"{k}（{len(v)}只）：" + "、".join(f"{n}({c})" for n, c in v)
        for k, v in groups.items())


def _verify_grades(text: str, groups: dict[str, list[tuple[str, str]]]) -> list[str]:
    """核对 LLM 输出分档与规则档位是否一致：返回违规描述列表（空=合规）。"""
    want: dict[str, str] = {}
    for g, lst in groups.items():
        for name, c in lst:
            want[c] = g
    if not want:
        return []
    sections: list[tuple[str, str]] = []
    cur_title, cur = "", []
    for ln in text.splitlines():
        s = ln.strip()
        if _DUP_SEC_RE.search(s):
            if cur:
                sections.append((cur_title, "\n".join(cur)))
            cur_title, cur = s[:30], [ln]
        else:
            cur.append(ln)
    if cur:
        sections.append((cur_title, "\n".join(cur)))
    bad = []
    for code, g in want.items():
        hit = None
        for title, body in sections:
            if code in _DUP_CODE_RE.findall(body):
                hit = title
                break
        if hit is None:
            continue
        if not any(k in hit for k in ("优质", "一般", "有雷")):
            continue
        if "优质" in hit and g == "优质":
            continue
        if "一般" in hit and g == "一般":
            continue
        if "有雷" in hit and g == "有雷":
            continue
        bad.append(f"{code}（规则={g}，输出={hit}）")
    return bad


def _call_consistent(cfg: Config, prompt: str, view: str,
                     groups: dict | None = None) -> str:
    """调用并校验：①分档互斥（同代码不跨段）；②与规则档位一致。"""
    text = _call(cfg, prompt)
    dups = _find_dup_codes(text)
    bad = _verify_grades(text, groups) if groups else []
    if not dups and not bad:
        return text
    parts = []
    if dups:
        parts.append("同一只股票放进了多个分档：" + "；".join(
            f"{c}(同时出现在: {'/'.join(ts)})" for c, ts in dups))
    if bad:
        parts.append("档位与规则不符：" + "；".join(bad))
    detail = "；".join(parts)
    print(f"[ai] {view} 分档校验失败: {detail}，带纠正重试一次", file=sys.stderr)
    fix = (f"检查发现你的输出违规：{detail}。"
           "请修正：每只股票只能出现在一个分档里，且档位必须与给定的规则档位一致"
           "（不得把'有雷'写成'优质'或跨档），删除重复点名，其余内容保持不变。"
           "直接输出修正后的完整内容，不要解释。")
    return _call(cfg, prompt + "\n\n" + fix)


def _header(meta: dict) -> str:
    return (f"股票池：{meta.get('universe','')}；因子权重（目标方差占比）："
            f"{weights_label(meta)}；"
            f"默认剔除板块：{meta.get('exclude_industry','无')}")


def single_pass(cfg: Config, top: list[dict], deep: list[dict], meta: dict) -> str:
    prompt = (
        "基于以下量化选股输出，写一份 300-500 字的中文解读：按行业/质地归类；"
        "指出信号最好与最需谨慎的标的及原因；结尾提醒这是模型信号需自行核对。\n\n"
        + _RULES + "\n\n"
        + _header(meta) + "\n\n候选：\n" + _stock_lines(top, deep, cfg, cfg.ai_cover)
    )
    return _call(cfg, prompt)


def multi_role(cfg: Config, top: list[dict], deep: list[dict], meta: dict) -> str:
    """两轮决策：①基本面/技术筹码两份独立评估 ②交易员决策+风控终审。

    AI_STYLE=full 时使用（归档用）；默认推送走 digest()。
    """
    data = (_header(meta) + f"\n\n候选（前 {cfg.ai_deep_top} 只含完整深度数据与筹码/买点，"
            f"其余为速览；共 {len(top)} 只）：\n" + _stock_lines(top, deep, cfg, cfg.ai_cover)
            + "\n\n" + _DATA_NOTE)

    groups = grade_groups(top, deep, cfg)
    p_fund = (
        "【基本面分析师】档位已由规则判定（见下），你**必须沿用，不得改动档位**，"
        "只需为每只被点名的股票写一句理由（引用数据）。不要讨论买点。\n"
        "规则档位：\n" + _grades_to_text(groups) + "\n\n"
        "请按 优质 / 一般 / 有雷 三节输出，每只一句理由。硬性要求："
        "每只股票只能出现在一个档位，严禁重复点名；按给定档位归类，不得自行跨档。\n\n"
        + data)
    p_tech = (
        "【技术与筹码分析师】只看买点与筹码位置：均线/量能、获利盘比例、价格相对筹码成本线。"
        f"候选前 {cfg.ai_deep_top} 只为重点（数字最全），其余按速览行归类即可。"
        "特别指出：哪些是主力浮盈巨大的追高票（接盘风险大），哪些是基本面尚可但主力浮盈小或浮亏的低位机会。"
        "不要讨论财报质量。\n\n" + data)
    try:
        fund_view = _call_consistent(cfg, p_fund, "基本面视角", groups)
    except Exception as e:
        print(f"[ai] 基本面视角失败: {e}", file=sys.stderr)
        fund_view = f"（基本面分析失败：{e}）"
    try:
        tech_view = _call(cfg, p_tech)
    except Exception as e:
        print(f"[ai] 技术筹码视角失败: {e}", file=sys.stderr)
        tech_view = f"（技术分析失败：{e}）"

    p_final = (
        "【交易员+风控终审】下面是两位分析师的独立评估。请：\n"
        f"1) 对两位观点有分歧的标的做出最终裁决（买入观察/回避），说明取舍；优先裁决前 {cfg.ai_deep_top} 只重点标的；\n"
        "2) 风控官单独挑出最危险的 2-3 只和理由（重点：主力获利盘过高、追高、现金流差、雷区）；\n"
        "3) 给出一个纪律清单（分批、止损、单票仓位上限）。\n"
        "注意“基本面好但股价跌了很多”可能是黄金坑也可能是价值陷阱，请分别说明判别条件。\n\n"
        + _RULES + "\n\n"
        + data + "\n\n== 基本面分析师 ==\n" + fund_view + "\n\n== 技术·筹码分析师 ==\n" + tech_view)
    try:
        final = _call(cfg, p_final)
    except Exception as e:
        print(f"[ai] 终审失败: {e}", file=sys.stderr)
        final = f"（终审失败：{e}）"

    return ("### AI 多角色解读（基本面视角）\n\n" + fund_view
            + "\n\n### AI 多角色解读（技术·筹码视角）\n\n" + tech_view
            + "\n\n### AI 交易员·风控终审\n\n" + final)


def digest_fallback(cfg: Config, top: list[dict], deep: list[dict]) -> str:
    """AI 服务不可用时的程序规则摘要（零网络）：档位计数 + 程序 TOP10 事实行。

    保证用户收不到一坨异常堆栈；事实与档位全部由程序计算、可复现。
    """
    groups = grade_groups(top, deep, cfg)
    n = {k: len(v) for k, v in groups.items()}
    lines = ["### ⚠ AI 解读暂不可用（模型服务超时/无响应），以下为程序规则摘要（无 AI 判断）",
             f"- 优质 {n['优质']} 只 / 一般 {n['一般']} 只 / 有雷 {n['有雷']} 只（规则档位，可复现）",
             "- 规则判雷口径：ROE<0 / 经营现金流<0 / 负债>70% / 商誉>20% / 净利同比<-20%；",
             "- 利润质量红线：扣非/归母 <70% 或（投资+公允）/归母 >50% → 利润非主营，分数再高也要人工核对。"]
    focus = program_focus(top, deep, cfg)
    if focus:
        lines.append("")
        lines.append(f"### 程序 TOP{len(focus)}（档位优先、精调分降序）")
        for i, r in enumerate(focus, 1):
            lines.append(_facts_line(i, r, cfg))
    lines.append("")
    lines.append("（AI 服务恢复后重跑 `python -m ashare_quant ai` 可补完整解读；"
                 "以上事实与档位均由程序计算，可自行核对原始财报。）")
    return "\n".join(lines)


def ai_interpret(cfg: Config, top: list[dict], deep: list[dict], meta: dict) -> str:
    if not cfg.ai_api_key or not top:
        return ""
    try:
        if str(getattr(cfg, "ai_style", "digest")).lower() == "full":
            return multi_role(cfg, top, deep, meta)
        return digest(cfg, top, deep, meta)
    except Exception as e:
        # 失败不再把异常堆栈当解读推给用户：降级为程序规则摘要（摘要也失败则留空=不发 AI 卡）
        print(f"[ai] AI 解读失败，降级为程序摘要：{type(e).__name__}: {e}", file=sys.stderr)
        try:
            return digest_fallback(cfg, top, deep)
        except Exception as e2:
            print(f"[ai] 规则摘要生成也失败：{e2}", file=sys.stderr)
            return ""


def write_ai_report(cfg: Config, text: str) -> str:
    if not text:
        return ""
    os.makedirs(cfg.report_dir, exist_ok=True)
    path = os.path.join(cfg.report_dir, "ai.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("## AI 解读（模型生成，仅供参考，请自行核对数据）\n\n" + text + "\n")
    return path


def save_json_field(cfg: Config, text: str) -> None:
    path = os.path.join(cfg.report_dir, "latest.json")
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data["ai"] = text
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

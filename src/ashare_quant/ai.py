"""可选的 AI 解读：借鉴 TradingAgents 的多智能体思路（简化版）。

TradingAgents 的精髓不是“LLM 选股”，而是**决策结构**：
  多个独立分析师各看一个维度 → 多空辩论 → 交易员下决定 → 风控/组合经理终审，
  且强调 point-in-time（只准用当天已发布的数据，防前视）。

本模块把它落地为两次 LLM 调用：
  第1轮（并行视角）：基本面分析师 / 技术·筹码分析师 各写一段独立评估
  第2轮（决策终审）：交易员汇总两份评估给出 买入/观察/回避 + 理由，风控官挑毛病
未配置 AI_API_KEY 时优雅跳过。单次调用模式（AI_MULTI_ROLE=0）保留为兜底。

喂料策略（P0/P1）：
  - 候选行按 code 对齐 top/deep（二者顺序不可假设一致，zip 会错位）；
  - 前 cfg.ai_deep_top 只给“估值行 + 深度数字行”两行（重点标的），其余只给
    一行速览——数据全喂 50 只会稀释模型注意力；
  - 深度数字行把徽章背后的原始数字（ROE 值/负债/现金流/获利盘/集中度/大基金
    环比等）喂给 AI，避免模型只看到离散徽章结论。
"""

from __future__ import annotations

import json
import os
import re
import sys

import requests

from .config import Config, weights_label

_SYSTEM = (
    "你是资深A股研究员。只依据给你的数据做判断，数据里没有的信息就说不确定，"
    "绝不编造财报数字、新闻或未来走势。输出用中文，简洁、给结论也给理由。"
    "所有产出仅供个人研究参考，不构成投资建议。"
)

_DATA_NOTE = (
    "注意：以上均为程序抓取的截至运行日已公开数据（财务为最新已披露一期、行情为当日快照）。"
    "不要假设任何未发布的信息。"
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


def _deep_numbers(d: dict, cfg: Config) -> str:
    """深度数字行：把徽章背后的原始数字喂给 AI（字段缺失显示 —，不硬凑）。"""
    segs: list[str] = []

    # 基本面数字：徽章只给离散结论（如 ROE 3/3年），这里给连续值（31% 还是 16% 差很多）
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
                            ("现金/净利", "cash_ratio_w", "{:.2f}")):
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

    # 筹码数字：获利盘/价差/集中度/量比，判断“追高接盘”与“主力浮盈”的依据
    cs: list[str] = []
    if d.get("chip_ok"):
        cs.append(f"获利盘{_num(d.get('profit'), '{:.0%}')}")
        cs.append(f"价/成本线{_num(d.get('close_vs_cost'), '{:+.0%}')}")
        cs.append(f"90%集中{_num(d.get('conc90'), '{:.0%}')}")
        cs.append(f"量比{_num(d.get('vol_ratio'), '{:.2f}')}")
        cs.append(f"主力成本{_num(d.get('main_cost'), '{:.2f}')}")
    if cs:
        segs.append("筹码: " + " ".join(cs))

    # 大基金：状态 + 持股比例环比 + 机构名（前2家），减持/新进是强信号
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
    """候选行文本（按 code 对齐 top/deep——二者顺序不可假设一致，zip 会错位）。

    limit>0 时只输出前 limit 只；0 表示全部。
    前 cfg.ai_deep_top 只输出“估值行 + 深度数字行”两行（重点标的），其余只输出
    一行速览。深检数据缺失(降级源/熔断)时该股自动退化为速览行，不硬凑数字。
    """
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


def _call(cfg: Config, prompt: str) -> str:
    url = cfg.ai_base_url.rstrip("/") + "/chat/completions"
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {cfg.ai_api_key}", "Content-Type": "application/json"},
        json={"model": cfg.ai_model,
              "messages": [{"role": "system", "content": _SYSTEM},
                           {"role": "user", "content": prompt}],
              "temperature": cfg.ai_temperature, "max_tokens": cfg.ai_max_tokens},
        timeout=cfg.ai_timeout,
    )
    r.raise_for_status()
    data = r.json()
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


# 股票代码在 AI 输出里恒为 名称(NNNNNN) 括号格式
_DUP_CODE_RE = re.compile(r"\((\d{6})\)")
# 分档段落标题：独立行，以 ###/【/⚠️💡📋🎯 开头，或含（N 只）
_DUP_SEC_RE = re.compile(r"^(#{1,3}\s|【|⚠️|💡|📋|🎯|■|▶)|（\d+\s*只）")


def _find_dup_codes(text: str) -> list[tuple[str, list[str]]]:
    """检测同一代码是否出现在多个分档段落（互斥分档不允许跨段重复点名）。

    段落按独立行标题切分；返回 [(代码, [所在段落标题...]), ...]。
    """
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


def _call_consistent(cfg: Config, prompt: str, view: str,
                     groups: dict | None = None) -> str:
    """调用并校验：①分档互斥（同代码不跨段）；②与规则档位一致（2026-12-09）。

    违规时带纠正提示重试一次（两轮制：次数限制防模型反复横跳白烧 token）。
    """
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


# ---- 基本面档位规则（2026-12-09 修：档位判定收归规则，AI 只写理由） ----
# 背景：旧实现让 LLM 分"优质/一般/有雷"，temperature=0.4 + 候选池相关 → 同一只票
# 两次解读跨档（鸿富诚 榜一"优质"、榜二"一般"，数据没变）。档位是硬分类，规则可判，
# 不该交给采样有随机性的模型；LLM 保留"给理由"的职责。


def _fnum(x) -> float | None:
    """宽松数值化：None/NaN/非数值 → None（供规则分档判空，不抛错）。"""
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def grade_stock(row: dict) -> str:
    """按深度/快照字段规则分档：优质 / 一般 / 有雷（跨 run 可复现）。

    雷区优先，命中任一即"有雷"：
      ROE<0 / 现金流(现金含量)<0 / 负债率>70% / 商誉>20% / 净利同比<-20%
    优质需同时满足：
      ROE 达标年数≥2（缺 roe_years 的速览行退而求其次：ROE≥15% 且 净利同比≥0）
      + 现金流≥0.8（缺省不拦）+ 毛利≥25%（缺省不拦）
      + 负债率≤60%（缺省不拦）+ 商誉<10%（缺省不拦）
    其余：一般。
    """
    roe_years = _fnum(row.get("roe_years"))
    roe = _fnum(row.get("roe"))
    cash = _fnum(row.get("cash_ratio"))
    debt = _fnum(row.get("debt"))
    gw = _fnum(row.get("goodwill_ratio"))
    gm = _fnum(row.get("gross_margin"))
    npy = _fnum(row.get("np_yoy"))
    if roe is not None and roe < 0:
        return "有雷"
    if cash is not None and cash < 0:
        return "有雷"
    if debt is not None and debt > 0.70:
        return "有雷"
    if gw is not None and gw > 0.20:
        return "有雷"
    if npy is not None and npy < -20:
        return "有雷"
    if roe_years is not None and roe_years >= 2:
        ok = ((cash is None or cash >= 0.8) and (gm is None or gm >= 25)
              and (debt is None or debt <= 0.6) and (gw is None or gw < 0.1))
        return "优质" if ok else "一般"
    if roe is not None and roe >= 15 and (npy is None or npy >= 0) and (gm is None or gm >= 25):
        return "优质"
    return "一般"


def grade_groups(top: list[dict], deep: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """top/deep → {档位: [(名称, 代码), ...]}。深检行优先（数字最全）。"""
    dmap: dict[str, dict] = {}
    for r in deep:
        c = str(r.get("code", "")).zfill(6)
        dmap.setdefault(c, r)
    groups = {"优质": [], "一般": [], "有雷": []}
    for r in top:
        c = str(r.get("code", "")).zfill(6)
        name = str(r.get("name", ""))
        groups[grade_stock(dmap.get(c, r))].append((name, c))
    return groups


def _grades_to_text(groups: dict[str, list[tuple[str, str]]]) -> str:
    return "\n".join(
        f"{k}（{len(v)}只）：" + "、".join(f"{n}({c})" for n, c in v)
        for k, v in groups.items())


def _verify_grades(text: str, groups: dict[str, list[tuple[str, str]]]) -> list[str]:
    """核对 LLM 输出分档与规则档位是否一致：返回违规描述列表（空=合规）。

    段落按独立行标题切（复用 _DUP_SEC_RE 的分段口径），按标题关键词归属档位。
    速览行 LLM 可能不点名（规则允许漏点名，只查"点错名"）。
    """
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
            continue                      # 未点名 → 不追究
        if not any(k in hit for k in ("优质", "一般", "有雷")):
            continue                      # 非档位段（如"说明"）→ 不追究
        if "优质" in hit and g == "优质":
            continue
        if "一般" in hit and g == "一般":
            continue
        if "有雷" in hit and g == "有雷":
            continue
        bad.append(f"{code}（规则={g}，输出={hit}）")
    return bad


def single_pass(cfg: Config, top: list[dict], deep: list[dict], meta: dict) -> str:
    prompt = (
        "基于以下量化选股输出，写一份 300-500 字的中文解读：按行业/质地归类；"
        "指出信号最好与最需谨慎的标的及原因；结尾提醒这是模型信号需自行核对。"
        f"候选前 {cfg.ai_deep_top} 只含完整深度数据（重点标的），其余为速览行。\n\n"
        + _header(meta) + "\n\n候选：\n" + _stock_lines(top, deep, cfg, cfg.ai_cover)
    )
    return _call(cfg, prompt)


def multi_role(cfg: Config, top: list[dict], deep: list[dict], meta: dict) -> str:
    """两轮决策：①基本面/技术筹码两份独立评估 ②交易员决策+风控终审。"""
    data = (_header(meta) + f"\n\n候选（前 {cfg.ai_deep_top} 只含完整深度数据与筹码/买点，"
            f"其余为速览；共 {len(top)} 只）：\n" + _stock_lines(top, deep, cfg, cfg.ai_cover)
            + "\n\n" + _DATA_NOTE)

    # ---- 第一轮：两个独立视角 ----
    # 基本面档位由规则判定（可复现），LLM 只写理由、不得改档位；违规则纠正重试。
    groups = grade_groups(top, deep)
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

    # ---- 第二轮：交易员 + 风控终审 ----
    p_final = (
        "【交易员+风控终审】下面是两位分析师的独立评估。请：\n"
        f"1) 对两位观点有分歧的标的做出最终裁决（买入观察/回避），说明取舍；优先裁决前 {cfg.ai_deep_top} 只重点标的；\n"
        "2) 风控官单独挑出最危险的 2-3 只和理由（重点：主力获利盘过高、追高、现金流差、雷区）；\n"
        "3) 给出一个纪律清单（分批、止损、单票仓位上限）。\n"
        "注意“基本面好但股价跌了很多”可能是黄金坑也可能是价值陷阱，请分别说明判别条件。\n\n"
        + data + "\n\n== 基本面分析师 ==\n" + fund_view + "\n\n== 技术·筹码分析师 ==\n" + tech_view)
    try:
        final = _call(cfg, p_final)
    except Exception as e:
        print(f"[ai] 终审失败: {e}", file=sys.stderr)
        final = f"（终审失败：{e}）"

    return ("### AI 多角色解读（基本面视角）\n\n" + fund_view
            + "\n\n### AI 多角色解读（技术·筹码视角）\n\n" + tech_view
            + "\n\n### AI 交易员·风控终审\n\n" + final)


def ai_interpret(cfg: Config, top: list[dict], deep: list[dict], meta: dict) -> str:
    if not cfg.ai_api_key:
        return ""
    try:
        if cfg.ai_multi_role:
            return multi_role(cfg, top, deep, meta)
        return single_pass(cfg, top, deep, meta)
    except Exception as e:
        return f"（AI 解读失败：{e}））".replace("））", "）")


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
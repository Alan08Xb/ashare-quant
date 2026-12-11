"""v7 AI 解读：规则分档量纲、程序焦点、JSON 渲染、代码白名单、字数上限。"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ashare_quant import ai
from ashare_quant.ai import (_bad_codes, _digest_chars, _parse_json, _render_digest,
                             grade_groups, grade_stock, program_focus)
from ashare_quant.config import Config


def _stock_row(name="鸿富诚", code="301716", **kw):
    row = {"code": code, "name": name, "roe_years": 2, "roe": 48.0, "roe_recent": 20.0,
           "cash_ratio": 1.2, "cash_ratio_w": 1.0, "debt": 30.0, "goodwill_ratio": 0.0,
           "gross_margin": 69.0, "np_yoy": 74.0}
    row.update(kw)
    return row


# ---------- 量纲修复（12-10 事故：全榜 50 只恒判"有雷"） ----------

def test_debt_percent_scale():
    # 深检/快照的 debt 是百分数：17 = 17%
    assert grade_stock(_stock_row(debt=17.2)) == "优质"
    assert grade_stock(_stock_row(debt=80.0)) == "有雷"
    # 兼容历史小数写法（0.8 = 80%）
    assert grade_stock(_stock_row(debt=0.8)) == "有雷"
    assert grade_stock(_stock_row(debt=0.45)) == "优质"


def test_roe_fallback_chain():
    # deep 行没有 roe（只有 roe_recent/roe_w）→ 必须回退，不能判 None 直接跳过
    r = _stock_row(roe=None, roe_recent=-3.0, roe_w=1.0)
    assert grade_stock(r) == "有雷"
    r2 = _stock_row(roe=None, roe_recent=22.0)
    assert grade_stock(r2) == "优质"


def test_hard_risk_forced_red():
    assert grade_stock(_stock_row(hard_risk=True, roe=48.0)) == "有雷"


def test_real_manifest_not_all_red():
    """当日真实产物：修复后档位分布不再是 优质0/一般0/有雷50（12-10 bug 的回归防线）。"""
    p = os.path.join(os.path.dirname(__file__), "..", "reports", "latest.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p, encoding="utf-8"))
    g = grade_groups(d["top"], d["deep"], Config())
    assert g["优质"], "真实榜单里优质档不能为空（量纲 bug 会把它打成 0）"
    assert len(g["有雷"]) < len(d["top"]), "真实榜单不应 50/50 全是雷"


# ---------- 程序焦点（确定性，AI 无法改名单） ----------

def test_program_focus_deterministic_and_clean():
    top = [_stock_row(name=n, code=f"30000{i}") for i, n in enumerate(["甲", "乙", "丙"])]
    deep = [_stock_row(name="乙", code="300001", hard_risk=True)]  # 乙是硬雷
    f1 = program_focus(top, deep, Config(), n=2)
    f2 = program_focus(top, deep, Config(), n=2)
    assert [r["code"] for r in f1] == [r["code"] for r in f2]
    assert all(r["grade"] != "有雷" for r in f1)


# ---------- JSON 解析 / 代码白名单 / 渲染 ----------

def test_parse_json_tolerates_fence():
    obj = _parse_json('```json\n{"a": 1}\n```')
    assert obj == {"a": 1}
    obj2 = _parse_json('前言\n{"b": 2}\n后记')
    assert obj2 == {"b": 2}


def test_bad_codes_rejects_unknown():
    allow = {"301716": "鸿富诚"}
    assert _bad_codes({"top_ai": [{"code": "600000", "why": "x"}]}, allow)
    assert _bad_codes({"top_ai": [{"code": "301716", "why": "x"}]}, allow) == []
    assert _bad_codes({"watch": [{"code": "600000", "why": "x"}]}, allow)
    assert _bad_codes({"verdict": "看好 鸿富诚(999999)"}, allow)


def test_dedupe_three_priority():
    """golden/watch/trap 互斥：雷区>黄金坑>买入观察。"""
    o = {"trap": [{"code": "301716", "why": "t"}],
         "golden": [{"code": "301716", "why": "g"}, {"code": "300001", "why": "g2"}],
         "watch": [{"code": "300001", "why": "w"}]}
    d = ai._dedupe_three(o)
    assert [x["code"] for x in d["trap"]] == ["301716"]
    assert [x["code"] for x in d["golden"]] == ["300001"]
    assert d["watch"] == []


def test_render_uses_program_numbers():
    top = [_stock_row(name="鸿富诚", code="301716", score_adj=2.5, rank=1, price=10.0)]
    deep = [_stock_row(name="鸿富诚", code="301716", rec="一般·观望")]
    obj = {"verdict": "ok", "strategy": "仓位三成，等回踩", "good": "g", "warn": "w",
           "top_program": [{"code": "301716", "why": "w1", "edge": "e", "risk": "r", "invalid": "i"}],
           "top_ai": [], "blindspots": "b"}
    md = _render_digest(obj, None, top, deep, Config())
    assert "鸿富诚(301716)" in md
    assert "优质" in md           # 档位由程序渲染，AI 没写档位
    assert "现价10.00" in md
    assert "交易策略（技术/筹码视角）" in md


def test_render_dedups_ai_top_against_program_top():
    """AI 推荐 TOP 与程序 TOP 重合的过滤（重复保留其一）。"""
    codes = [f"3000{i:02d}" for i in range(11)]
    top = [_stock_row(name=f"股{i}", code=c, price=10.0) for i, c in enumerate(codes)]
    deep = [dict(r) for r in top]
    f = program_focus(top, deep, Config())
    focus_codes = {r["code"] for r in f}
    outside = [c for c in codes if c not in focus_codes][0]
    inside = f[0]["code"]
    obj = {"verdict": "ok", "strategy": "s", "good": "g", "warn": "w",
           "top_program": [{"code": inside, "why": "p"}],
           "top_ai": [{"code": inside, "why": "dup"}, {"code": outside, "why": "ai"}],
           "blindspots": "b"}
    md = _render_digest(obj, None, top, deep, Config())
    assert "AI 推荐 TOP1" in md        # 程序 TOP 内的被去重，只剩榜外 1 只
    assert "dup" not in md
    assert outside in md


def test_render_defaults_when_stage2_sparse():
    """终审 AI 漏 discipline/trap_check/blindspots 时，程序兜底三段必须常驻。"""
    top = [_stock_row(name="鸿富诚", code="301716", price=10.0)]
    deep = [dict(top[0])]
    obj1 = {"verdict": "v", "strategy": "s", "good": "g", "warn": "w",
           "top_program": [], "top_ai": []}
    o2 = {"golden": [{"code": "301716", "why": "x"}]}
    md = _render_digest(obj1, o2, top, deep, Config())
    assert "纪律清单" in md
    assert "黄金坑 vs 价值陷阱 判别" in md
    assert "数据边界" in md


def test_digest_length_cap(monkeypatch):
    """超长 AI 输出必须被截断回 ai_digest_chars 以内。"""
    cfg = Config()
    cfg.ai_digest_chars = 300
    top = [_stock_row(name="鸿富诚", code="301716", score_adj=2.5, rank=1, price=10.0)]
    deep = [_stock_row(name="鸿富诚", code="301716")]
    big = {"verdict": "v" * 200, "strategy": "s" * 200, "good": "g" * 200, "warn": "w" * 200,
           "top_program": [{"code": "301716", "why": "w" * 200}],
           "top_ai": [], "avoid": [], "golden": [], "watch": [], "trap": [],
           "blindspots": "b" * 200}
    calls = {"n": 0}

    def fake_call(cfg2, prompt):
        calls["n"] += 1
        return json.dumps(big, ensure_ascii=False)

    monkeypatch.setattr(ai, "_call", fake_call)
    md = ai.digest(cfg, top, deep, {})
    assert _digest_chars(md) <= cfg.ai_digest_chars + 30
    assert calls["n"] == 2        # 两阶段各调用一次

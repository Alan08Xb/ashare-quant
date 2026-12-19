#!/usr/bin/env python
"""归档榜单可复现性校验（P3-12）。

用法：
  python scripts/verify_repro.py --day 20261211
  python scripts/verify_repro.py --day 20261211 --dailydb data/dailydb --strict

校验三件事：
  1) 用当前代码从存档 snapshot（f_* 因子列）重算 score，与存档 score 比最大绝对差；
  2) 用存档 score_adj 重跑 select_top + target_weights，与 top.csv 的名单/权重比；
  3) 重算 input/output 规范化 hash，与 meta.provenance 里记录的值比。

**诚实边界**：能验证的是"同一 snapshot.csv + 同一代码/依赖 → 同一榜单"。
"同一原始行情 → 同一 snapshot" 只能靠 requirements.lock + meta.env 记录，
无法事后重算（原始行情没有归档）。AI 文字不参与 hash（模型输出不确定）。

退出码：0=全部一致；1=有不一致（--strict 时才算失败）；2=文件缺失/参数错。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ashare_quant import provenance  # noqa: E402
from ashare_quant.backtest import recompute_score  # noqa: E402
from ashare_quant.config import Config  # noqa: E402
from ashare_quant.core import select_top, target_weights  # noqa: E402
from ashare_quant.factors import weight_fingerprint  # noqa: E402


def _legacy_hash(df, cols, obj_col, keys=("code",)) -> str:
    """旧口径 hash（兼容 2026-12-19 之前的归档）：当年某数值列在内存里是 object dtype，
    to_csv(float_format="%.6f") 对它不生效（写出全精度文本），CSV 回读后该列变 float64
    才走 %.6f，两者永远对不上（实测根因是 debt 列）。这里复刻旧行为做一次对照。"""
    import hashlib
    d = df[[c for c in cols if c in df.columns]].copy()
    for k in keys:
        if k in d.columns:
            d[k] = d[k].astype(str).str.zfill(6)
    if obj_col in d.columns:
        d[obj_col] = d[obj_col].astype(object)
    d = d.sort_values([k for k in keys if k in d.columns], kind="mergesort")
    csv = d.to_csv(index=False, float_format="%.6f", na_rep="", lineterminator="\n")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def _legacy_hit(df, cols, old) -> str | None:
    """hash 不一致时逐个数值列试旧口径；命中则返回那列名（说明是旧口径差异，不是数据变了）。"""
    for c in cols:
        if c == "code" or c not in df.columns:
            continue
        try:
            if _legacy_hash(df, cols, c)[:12] == str(old)[:12]:
                return c
        except Exception:
            continue
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="校验归档榜单可复现性")
    ap.add_argument("--day", required=True, help="数据仓库日期 YYYYMMDD")
    ap.add_argument("--dailydb", default=os.path.join(".", "data", "dailydb"))
    ap.add_argument("--strict", action="store_true", help="有不一致时返回非 0")
    a = ap.parse_args()

    cfg = Config()
    d = os.path.join(a.dailydb, a.day)
    try:
        snap = pd.read_csv(os.path.join(d, "snapshot.csv"), dtype={"code": str})
        top = pd.read_csv(os.path.join(d, "top.csv"), dtype={"code": str})
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except FileNotFoundError as e:
        print(f"!! 缺少归档文件：{e}", file=sys.stderr)
        return 2

    bad = 0
    print(f"== {a.day}：snapshot {len(snap)} 行 / top {len(top)} 行 / "
          f"归档 wfp {meta.get('wfp', '—')} / 当前 wfp {weight_fingerprint(cfg)} / "
          f"cfg {provenance.cfg_fingerprint(cfg)}")
    if meta.get("wfp") and meta.get("wfp") != weight_fingerprint(cfg):
        print("   ⚠️ 权重指纹不同：存档榜单由旧权重生成（cfg 指纹也会体现，见下）")

    # 1) 重算 score
    # 注意：score 的**绝对水平**不保证可复现——因子标准化是横截面 z 分，存档 snapshot
    # 是清洗后的子集（原池做过流动性二次筛选），子集上重算的 z 分会整体平移/缩放。
    # 所以判据是**秩相关**（榜单可复现性取决于顺序，不取决于绝对分）。
    cur_wfp = provenance.cfg_fingerprint(cfg)
    prov_meta = meta.get("provenance") or {}
    if prov_meta.get("cfg_hash") and prov_meta["cfg_hash"] != cur_wfp:
        print(f"!! 配置指纹不同（归档 {prov_meta['cfg_hash']} vs 当前 {cur_wfp}）："
              f"模型已变更，分数与名单都可能不同")
        bad += 1
    s_now, src = recompute_score(snap, cfg)
    if "score" in snap.columns:
        old = pd.to_numeric(snap["score"], errors="coerce")
        rho = s_now.corr(old, method="spearman")
        print(f"   score 重算（{src}）：秩相关 {rho:.6f}"
              f"（绝对差中位 {float((s_now - old).abs().median()):.2e}，"
              f"横截面标准化口径导致水平差异，属预期）")
        if not (rho == rho and rho > 0.9999):
            bad += 1

    # 2) 重跑选股（用存档 score_adj，隔离出"选股/权重层"的确定性）
    if "score_adj" in top.columns and "rank" in top.columns:
        cand = snap.copy()
        adj = dict(zip(top["code"].astype(str).str.zfill(6),
                       pd.to_numeric(top["score_adj"], errors="coerce")))
        cand["score_adj"] = cand["code"].astype(str).str.zfill(6).map(adj)
        cand = cand.dropna(subset=["score_adj"]).sort_values("score_adj", ascending=False)
        sel = select_top(cand, cfg)
        w = target_weights(sel, cfg)
        got = [str(c).zfill(6) for c in sel["code"]]
        exp = [str(c).zfill(6) for c in top["code"]]
        same_order = got == exp
        print(f"   选股重跑：{len(got)}/{len(exp)} 只，名单{'完全一致' if set(got) == set(exp) else '不一致'}"
              f"，顺序{'一致' if same_order else '不一致'}，权重和 {float(w.sum()):.4f}")
        if set(got) != set(exp):
            print(f"     仅在存档：{sorted(set(exp) - set(got))[:8]}")
            print(f"     仅在重跑：{sorted(set(got) - set(exp))[:8]}")
            bad += 1

    # 3) 指纹比对
    prov = prov_meta
    if prov:
        inp = provenance.canonical_hash(snap, [
            "code", "price", "pe", "pb", "roe", "debt", "np_yoy", "mktcap",
            "floatcap", "amount", "amt20", "turnover20", "ret_120", "ret_20", "score"])
        out = provenance.canonical_hash(top, ["code", "score_adj", "rank"])
        for name, now, old, df, cols in (
                ("input_hash", inp, prov.get("input_hash"), snap,
                 ["code", "price", "pe", "pb", "roe", "debt", "np_yoy", "mktcap", "floatcap",
                  "amount", "amt20", "turnover20", "ret_120", "ret_20", "score"]),
                ("output_hash", out, prov.get("output_hash"), top,
                 ["code", "score_adj", "rank"])):
            if not old:
                continue
            ok = (str(old)[:12] == str(now)[:12])
            note = ""
            if not ok:
                # 旧归档（2026-12-19 前）的 hash 由旧口径算出（某数值列 object → 未走 %.6f）
                hit = _legacy_hit(df, cols, old)
                if hit:
                    ok = True
                    note = f"（旧口径一致：生成时 {hit} 列为 object，%.6f 未生效，非数据差异）"
            print(f"   {name}：{now[:12]} vs 归档 {str(old)[:12]} → {'一致' if ok else '不一致'}{note}")
            bad += 0 if ok else 1

    print("结论：" + ("✅ 可复现" if bad == 0 else f"⚠️ {bad} 处不一致（见上）"))
    return 0 if bad == 0 else (1 if a.strict else 0)


if __name__ == "__main__":
    sys.exit(main())

"""环境 / 输入 / 输出指纹（P3-12，2026-12）：让"同一输入必得同一榜单"可验证。

为什么需要：
  1) pyproject 只写 `pandas>=2.0`，Actions 每次 `pip install .` 解析到当时最新版——
     pandas 3.x 的 copy-on-write / qcut / merge_asof 行为与 2.x 不同，靠运气复现；
  2) NAS 与 Actions 是两台机器（不同 python 小版本、不同库），同一份 snapshot 算出
     不同的分数时，没有指纹就无法判断"是代码变了、依赖变了，还是数据变了"；
  3) 归档 hash 是事后审计的唯一抓手：给定 day 目录，能证明当时的榜单是从那份输入
     算出来的。

四个指纹：
  env     → python / numpy / pandas / scipy / 平台 / git commit（本机与云端对齐用）
  cfg     → 影响分数的参数（权重、中性化、top_n、行业上限、benchmark…）
  input   → 规范化后的 snapshot（按 code 排序、浮点 6 位、列序固定）sha256
  output  → top 榜单（code + score_adj + rank）sha256

**诚实边界**：能验证的是"同一 snapshot.csv + 同一代码/依赖 → 同一榜单"；
"同一原始行情 → 同一 snapshot" 只能靠 pin + 指纹记录，无法事后重算。
AI 解读文字不参与 hash（模型输出不确定）。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

# 影响横截面排序的参数（改动即视为换模型，榜单不可与旧报告混算）
CFG_KEYS = (
    "w_value", "w_quality", "w_momentum", "w_lowvol", "w_liquidity",
    "w_margin", "w_holder", "merge_lowrisk", "size_neutral", "rank_normalize",
    "industry_neutral", "winsor_sigma", "top_n", "industry_cap_ratio",
    "industry_cap_min", "max_weight", "benchmark", "vol_days",
    "momentum_window", "momentum_reverse_win", "momentum_reverse_weight",
    "min_turnover20", "max_turnover20", "exclude_volatile", "vol_cap",
    "risk_penalty", "fund_bonus_new", "industry_bonus",
)


@lru_cache(maxsize=1)
def code_sha() -> str:
    """git commit（短 sha，带 -dirty 标记）。非 git 环境返回空串，不报错。"""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if out.returncode != 0 or not out.stdout.strip():
            return ""
        sha = out.stdout.strip()
        try:
            # 只认**已跟踪**文件的改动：.env / nas_cron.sh 等未跟踪部署文件会让每天的
            # 产物都标 -dirty，把真正的代码脏改淹掉（2026-12-19 发现 NAS 每天都是 -dirty）。
            st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=5)
            if st.stdout.strip():
                sha += "-dirty"
        except Exception:
            pass
        return sha
    except Exception:
        return ""


@lru_cache(maxsize=1)
def src_hash() -> str:
    """代码包内容指纹（sha256 前 12 位）：只算 ashare_quant 包内的 .py 文件。

    为什么不用 commit sha（code_sha）做『库是否旧代码产物』的判据：数据仓 commit
    （NAS）和网页报告 commit（Actions）每天各一条，merge 之后同一份 src 的 HEAD sha
    必然不同——2026-12-22 实测库 commit fa8fa74 vs Actions 检出的 merge commit 8ef207e，
    `git diff fa8fa74 8ef207e -- src/` 为空，红条却报『库产物由旧代码生成』。
    内容哈希只在真的改了 .py 时变化，与 git 状态（merge/dirty）无关。
    CRLF→LF 归一，避免 Windows 检出与 NAS/Actions（Linux）行尾差异造成假失配。
    非 git 环境也能算；目录读不到时返回空串，不报错。
    """
    try:
        pkg = Path(__file__).resolve().parent
        h = hashlib.sha256()
        for p in sorted(pkg.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            h.update(p.relative_to(pkg).as_posix().encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
            h.update(b"\0")
        return h.hexdigest()[:12]
    except Exception:
        return ""


def lib_stale_reason(lib_env: dict | None, cur_sha: str, cur_src: str) -> str:
    """库产物是否由旧代码生成 → 红条文案（空串 = 新鲜）。

    判据优先级：包内容哈希（src_hash）> commit sha。commit sha 会被『每天 NAS/Actions
    各提交一次 + merge』改写而不改一行代码，只比 commit 会误报（2026-12-22 实测）。
    旧库（无 src_hash）回退 commit sha 比较，保证老文案语义不变。
    """
    lib_env = lib_env or {}
    lib_sha = str(lib_env.get("code_sha") or "")
    lib_src = str(lib_env.get("src_hash") or "")
    if lib_src and cur_src:
        if lib_src != cur_src:
            return (f"库产物代码包指纹 {lib_src} ≠ 当前 {cur_src}"
                    f"（commit {lib_sha or '?'} → {cur_sha or '?'}）："
                    f"成本/净值/对照基准等新指标未包含")
        return ""
    if lib_sha and cur_sha:
        if lib_sha != cur_sha:
            return (f"库产物由 {lib_sha} 生成，当前代码 {cur_sha}："
                    f"成本/净值/对照基准等新指标未包含")
        return ""
    if not lib_sha and not lib_src:
        return "库产物无 provenance（旧代码生成）：成本/净值/对照基准等新指标未包含"
    return ""


def env_fingerprint() -> dict:
    """解释器 + 关键库版本 + 平台 + git commit。缺库不报错。"""
    fp = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": getattr(__import__("numpy"), "__version__", ""),
        "pandas": pd.__version__,
        "platform": platform.platform(terse=True),
    }
    for mod in ("scipy", "requests"):
        try:
            fp[mod] = __import__(mod).__version__
        except Exception:
            pass
    sha = code_sha()
    if sha:
        fp["code_sha"] = sha
    sh = src_hash()
    if sh:
        fp["src_hash"] = sh
    return fp


def cfg_fingerprint(cfg) -> str:
    """影响排序的参数 → sha256（前 12 位）。缺字段跳过，保证老配置不报错。"""
    vals = {}
    for k in CFG_KEYS:
        v = getattr(cfg, k, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals[k] = round(float(v), 8)
        elif v is not None:
            vals[k] = str(v)
    blob = json.dumps(vals, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def canonical_hash(df: pd.DataFrame, cols: list[str] | None = None,
                   keys: tuple[str, ...] = ("code",)) -> str:
    """规范化数据帧 → sha256。

    规范化四件事，保证"同内容同 hash"，不受行序 / 浮点尾数 / 换行 / dtype 影响：
      1) 只取指定列（缺失列自动跳过）；
      2) 按 keys 稳定排序；
      3) 数值列先统一成 float 并 round(6)（half-to-even），再 %.6f 写出：
         - 旧实现只靠 to_csv(float_format="%.6f")，而 pandas 只对 **float dtype** 生效。
           内存里某列若是 object（如 debt 混入缺失值被 to_numeric 成 object），归档时的
           hash 是全精度文本、CSV 回读后变成 float64 走 %.6f → 两者永远不一致
           （2026-12-19 实测：12-14~12-18 每天 verify_repro 的 input_hash 假告警，根因 debt 列）；
         - round(6) 先把值落位，避免 "%.6f" 在恰好 6 位中点时 glibc(round-even) 与
           Windows UCRT(round-half-away) 的跨平台差异；
      4) NaN 视作空串。
    """
    if df is None or len(df) == 0:
        return ""
    use = [c for c in (cols or df.columns.tolist()) if c in df.columns]
    if not use:
        return ""
    d = df[use].copy()
    for k in keys:
        if k in d.columns:
            d[k] = d[k].astype(str).str.zfill(6)
    for c in d.columns:
        if c in keys:
            continue
        s = d[c]
        if pd.api.types.is_bool_dtype(s):
            continue
        try:
            num = pd.to_numeric(s, errors="coerce")
        except Exception:
            continue
        # 只有"所有非空值都能转数字"的列才按数值归一；name/industry 等文本列原样保留
        if num.notna().any() and bool((s.notna() == num.notna()).all()):
            d[c] = num.astype("float64").round(6)
    sort_keys = [k for k in keys if k in d.columns] or use
    d = d.sort_values(sort_keys, kind="mergesort")
    # lineterminator 显式 "\n"：pandas 默认是 os.linesep（Windows "\r\n" / Linux "\n"），
    # 会让同一份数据在 Windows 与 NAS 上算出不同 hash（2026-12-19 实测 verify_repro 在
    # 本机永远失败、在 NAS 上 output_hash 一致）
    csv = d.to_csv(index=False, float_format="%.6f", na_rep="", lineterminator="\n")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def file_hash(path: str) -> str:
    """单文件 sha256（归档产物自证用）。文件不存在返回空串。"""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def provenance_block(cfg, snapshot: pd.DataFrame | None = None,
                     top: pd.DataFrame | None = None) -> dict:
    """一次算齐 env / cfg / input / output 四个指纹（写 meta 与 manifest）。"""
    out = {"env": env_fingerprint(), "cfg_hash": cfg_fingerprint(cfg)}
    if snapshot is not None and not snapshot.empty:
        cols = ["code", "price", "pe", "pb", "roe", "debt", "np_yoy",
                "mktcap", "floatcap", "amount", "amt20", "turnover20",
                "ret_120", "ret_20", "score"]
        out["input_hash"] = canonical_hash(snapshot, cols)
        out["input_rows"] = int(len(snapshot))
    if top is not None and not top.empty:
        out["output_hash"] = canonical_hash(top, ["code", "score_adj", "rank"])
        out["output_n"] = int(len(top))
    return out

"""测试全局夹具：把"会落到仓库目录"的默认路径重定向到 tmp。

起因：paper 台账 / 质量基线是**真实运行时才写**的产物（data/paper、data/static/quality_hist.csv），
但 Config 的默认路径是相对 cwd 的 ./data/…。任何走完整 `run` / `_run_from_db` 的用例
都会顺手把台账写进仓库，污染 git 状态与后续校验。这里统一用环境变量改到 tmp（Config 读 env）。
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_data_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_DIR", str(tmp_path / "_paper"))
    monkeypatch.setenv("STATIC_DIR", str(tmp_path / "_static"))
    monkeypatch.setenv("DAILYDB_DIR", str(tmp_path / "_dailydb"))
    yield

#!/usr/bin/env bash
# =====================================================================
# NAS 东财拉取任务：每个交易日 10:00 由 NAS Hermes cron 调用。
#   1) git pull 最新代码
#   2) python -m ashare_quant pull  → 东财抓取 + 落库 data/dailydb/ + data/static/ + data/history(本地)
#   3) 拉取成功 → 提交推送 data/dailydb + data/static
#   4) pull+push 都成功 → workflow_dispatch 触发 GitHub Actions 分析
#      DISPATCH_ONLY=1 时跳过 1~3，只做第 4 步（供 nas_cron.sh 重试全失败后补触发降级分析）
# 依赖：NAS 上已装 python3 + 本项目 venv + git；有 workflow 权限的 GH_TOKEN。
# 用法：REPO_DIR=<路径> GH_TOKEN=<token> bash scripts/nas_pull.sh
#       PUSH_ONLY=1     只补推本地已有数据（跳过拉取，用于 push 失败后的快速重试）
#       DISPATCH_ONLY=1 只触发分析任务（跳过拉取/推送）
# 退出码：0=库已更新/已触发；2=拉取失败；4=拉取成功但 push 失败；5=DISPATCH_ONLY 下 dispatch 失败
# =====================================================================
set -uo pipefail

REPO_DIR="${REPO_DIR:-/vol1/docker/ashare-quant}"
VENV_PY="${VENV_PY:-$REPO_DIR/.venv/bin/python}"
REPO="${REPO_OWNER:-Alan08Xb}/ashare-quant"
BRANCH="${BRANCH:-main}"
GH_TOKEN="${GH_TOKEN:-}"        # 需要 workflow 权限的 PAT（Settings→Developer settings→PAT，勾选 workflow）
PUSH_ONLY="${PUSH_ONLY:-0}"     # 1 = 数据已拉到本地，只补推，不再重抓
DISPATCH_ONLY="${DISPATCH_ONLY:-0}"  # 1 = 只触发分析，不碰拉取/推送
DISPATCH_URL="${DISPATCH_URL:-https://api.github.com/repos/$REPO/actions/workflows/daily.yml/dispatches}"
GIT_HTTP=(-c http.version=HTTP/1.1)   # 经本地 CONNECT 代理时 HTTP/2 更易被 RST

if [ "$DISPATCH_ONLY" -eq 1 ]; then
  echo "[nas_pull] $(date '+%F %T %Z') start (DISPATCH_ONLY)"
elif [ "$PUSH_ONLY" -eq 1 ]; then
  echo "[nas_pull] $(date '+%F %T %Z') start (PUSH_ONLY)"
else
  echo "[nas_pull] $(date '+%F %T %Z') start"
fi
cd "$REPO_DIR" || { echo "仓库目录不存在: $REPO_DIR"; exit 1; }

if [ "$DISPATCH_ONLY" -eq 1 ] || [ "$PUSH_ONLY" -eq 1 ]; then
  PULL_RC=0
else
  # 1) 同步代码
  # pull 失败必须打出来：12-31 10:00 那次 cron 挂着旧代码连撞 3 次 push2 限流，重试时
  # 这里把 stderr 吞了（|| true），日志里查不出到底拉没拉到新代码。失败照样继续（用本地代码），
  # 但至少让日志能看出这一轮跑的是哪个 commit。
  if ! PULL_OUT=$(git "${GIT_HTTP[@]}" pull --rebase --autostash 2>&1); then
    echo "[nas_pull] !! git pull 失败（继续用本地代码）：$(printf '%s' "$PULL_OUT" | tail -3 | tr '\n' ' ')"
  fi
  # 冲突时 git 会把仓库留在 rebase/detached HEAD 状态，之后每天都会「提交成功、push 失败」。
  # 数据仓库冲突没有保留价值（当天会重抓），直接放弃这次 rebase。
  if [ -d .git/rebase-merge ] || [ -d .git/rebase-apply ]; then
    echo "[nas_pull] !! pull 冲突，放弃本次 rebase，继续用本地分支"
    git rebase --abort >/dev/null 2>&1 || true
  fi
  echo "[nas_pull] 代码版本 $(git rev-parse --short HEAD)（$(git log -1 --format=%cd --date=format:'%m-%d %H:%M')）"

  # 2) 东财拉取落库（429/5xx 内部按 PULL_RETRY_INTERVAL×PULL_RETRY_TIMES 重试）
  echo "[nas_pull] 运行东财拉取任务..."
  "$VENV_PY" -m ashare_quant pull
  PULL_RC=$?
fi

# 推送：被拒(远端有本地没有的提交)或网络抖动时，fetch 后合并再重推，最多 3 轮。
# 合并用 -X ours：数据文件冲突时保留本次刚抓到的本地版本（远端多出的提交主要是 Actions 生成的分析报告）。
push_with_retry() {
  local i
  for i in 1 2 3; do
    if git "${GIT_HTTP[@]}" push origin "HEAD:$BRANCH"; then
      return 0
    fi
    echo "[nas_pull] !! push 第 $i 次失败，同步远端后重试…"
    sleep $((i * 5))
    if ! git "${GIT_HTTP[@]}" fetch origin "$BRANCH"; then
      echo "[nas_pull] fetch 失败，仅重试推送"
      continue
    fi
    if ! git merge-base --is-ancestor "origin/$BRANCH" HEAD; then
      echo "[nas_pull] 远端有新提交，合并 origin/$BRANCH（冲突保留本地数据）…"
      if ! git merge -X ours --no-edit "origin/$BRANCH"; then
        echo "[nas_pull] !! 合并失败，放弃本次合并"
        git merge --abort >/dev/null 2>&1 || true
        git rebase --abort >/dev/null 2>&1 || true
      fi
    fi
  done
  return 1
}

# 3) 拉取成功 → 提交推送仓库（data/history 已 gitignored，只在本地积累回测，不提交）
if [ "$DISPATCH_ONLY" -eq 0 ] && [ "$PULL_RC" -eq 0 ]; then
  git config user.name "nas-pull[bot]" >/dev/null 2>&1
  git config user.email "nas@localhost" >/dev/null 2>&1
  git "${GIT_HTTP[@]}" fetch origin "$BRANCH" >/dev/null 2>&1 || true
  # 目录可能不存在（首次运行/被清理），逐个 add，避免 pathspec 报错导致整条 add 失效
  # data/paper：paper 台账（每日榜单入账 + 到期结算），写后不改，必须随仓库提交
  for p in data/dailydb data/static data/paper; do
    [ -e "$p" ] && git add -A "$p"
  done
  if ! git diff --cached --quiet; then
    git commit -m "东财数据仓库 $(date +%F)" >/dev/null 2>&1 || true
  fi
  # 本地领先远端就推（本轮可能没有新改动，但上一次失败遗留的提交仍需补推）
  if ! git merge-base --is-ancestor "HEAD" "origin/$BRANCH" 2>/dev/null; then
    push_with_retry || { echo "[nas_pull] !! push 失败（已重试 3 轮）"; PUSH_RC=1; }
  fi
fi

# 4) 正常路径只有「pull 成功且 push 成功」才触发分析：失败时由外层 nas_cron.sh
#    在重试链走完后补一次降级 dispatch，避免每轮重试都刷一遍 Actions。
#    DISPATCH_ONLY=1 跳过上面的拉取/推送，直接走这里。
if [ "$DISPATCH_ONLY" -eq 0 ] && { [ "$PULL_RC" -ne 0 ] || [ "${PUSH_RC:-0}" -ne 0 ]; }; then
  echo "[nas_pull] 跳过 dispatch：pull_rc=$PULL_RC push_rc=${PUSH_RC:-0}（等外层重试/降级触发）"
  echo "[nas_pull] done, pull_rc=$PULL_RC push_rc=${PUSH_RC:-0}"
  if [ "$PULL_RC" -eq 0 ]; then exit 4; fi
  exit "$PULL_RC"
fi

API="$DISPATCH_URL"
DISPATCH_OK=0
if [ -n "$GH_TOKEN" ]; then
  for i in 1 2 3; do
    if curl -fsS -X POST \
        -H "Authorization: Bearer $GH_TOKEN" \
        -H "Accept: application/vnd.github+json" \
        -H "Content-Type: application/json" \
        "$API" -d "{\"ref\":\"$BRANCH\"}"; then
      echo "[nas_pull] 已触发分析任务 dispatch"
      DISPATCH_OK=1
      break
    fi
    echo "[nas_pull] !! dispatch 第 $i 次失败，重试…"
    sleep $((i * 8))
  done
  [ "$DISPATCH_OK" -eq 1 ] || echo "[nas_pull] dispatch 失败（数据已推送，watchdog 会补触发）"
else
  echo "[nas_pull] 未设置 GH_TOKEN，跳过 dispatch（可改用已登录的 gh: gh workflow run daily-a-share-quant）"
fi

echo "[nas_pull] done, pull_rc=$PULL_RC push_rc=${PUSH_RC:-0}"
if [ "$PULL_RC" -eq 0 ] && [ "${PUSH_RC:-0}" -ne 0 ]; then
  exit 4   # 数据拉到本地但没推上去 = 分析任务拿不到当日数据，必须当失败告警
fi
if [ "$DISPATCH_ONLY" -eq 1 ] && [ "$DISPATCH_OK" -ne 1 ]; then
  exit 5   # 降级 dispatch 没发出去，外层要把它当失败记下来
fi
exit "$PULL_RC"   # 0=库已更新；2=拉取失败

#!/usr/bin/env bash
# 모든 조합: PPO는 바로(동시 6), DQN은 보조 실험(run_rest)이 끝난 뒤(동시 20). 로그: analysis_output/research_v3/run_grid.log
set -u
cd "$(dirname "$0")/../.."
run() { echo "=== $(date +%H:%M:%S) $*"; python -B "$@" 2>&1 | grep -v -i "warn"; }
run analysis/research_v3/run_policies.py --mode grid --policies ppo --seeds 1 --workers 6
echo "=== $(date +%H:%M:%S) PPO 끝, 보조 실험 끝나길 기다림"
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'run_rest.sh' -and \$_.Name -eq 'bash.exe' -and \$_.CommandLine -notmatch 'snapshot' }) { exit 0 } else { exit 1 }"; do sleep 60; done
run analysis/research_v3/run_policies.py --mode grid --policies dqn --seeds 1 --workers 20
echo "=== $(date +%H:%M:%S) 전체 끝"

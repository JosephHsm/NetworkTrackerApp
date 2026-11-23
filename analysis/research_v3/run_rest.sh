#!/usr/bin/env bash
# 주 실험(main)이 끝나길 기다린 뒤, 발표 시간에 맞춰 줄인 보조 실험을 돌린다. 로그: analysis_output/research_v3/run_rest.log
set -u
cd "$(dirname "$0")/../.."
W=20
while tasklist //FI "PID eq $1" 2>/dev/null | grep -qi python; do sleep 30; done
run() { echo "=== $(date +%H:%M:%S) $*"; python -B "$@" 2>&1 | grep -v -i "warn"; }
run analysis/research_v3/run_policies.py --mode main --workers $W      # 혹시 빠진 작업이 있으면 채움
run analysis/research_v3/run_policies.py --mode aux --seeds 1 --workers $W
for c in 0 5; do
  export RV3_CORR=$c
  run analysis/research_v3/run_stage0.py
  run analysis/research_v3/run_predictors.py --workers $W
  run analysis/research_v3/run_policies.py --mode baselines --workers $W
  run analysis/research_v3/run_policies.py --mode corr --seeds 1 --hp_from c3 --workers $W
done
unset RV3_CORR
run analysis/research_v3/run_policies.py --mode s2 --seeds 1 --workers $W
echo "=== $(date +%H:%M:%S) 전체 끝"

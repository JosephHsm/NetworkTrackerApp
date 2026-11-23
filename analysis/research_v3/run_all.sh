#!/usr/bin/env bash
# 3차 3단계 전체 실행 (기본 보정 +3 dB → 보정값 민감도). 로그: analysis_output/research_v3/run_all.log
set -u
cd "$(dirname "$0")/../.."
W=20
run() { echo "=== $(date +%H:%M:%S) $*"; python -B "$@" 2>&1 | grep -v -i "warn"; }
run analysis/research_v3/run_policies.py --mode baselines --workers $W
run analysis/research_v3/run_policies.py --mode hp --workers $W
run analysis/research_v3/run_policies.py --mode main --workers $W
run analysis/research_v3/run_policies.py --mode aux --workers $W
run analysis/research_v3/run_policies.py --mode s2 --workers $W
for c in 0 2 4 5; do
  export RV3_CORR=$c
  run analysis/research_v3/run_stage0.py
  run analysis/research_v3/run_predictors.py --workers $W
  run analysis/research_v3/run_policies.py --mode baselines --workers $W
  run analysis/research_v3/run_policies.py --mode corr --hp_from c3 --workers $W
done
unset RV3_CORR
echo "=== $(date +%H:%M:%S) 전체 끝"

#!/usr/bin/env bash
# 12/01 이슈 ③: 이웃 값 보정 +2.5 dB(앞뒤 1.5초 안 93건 중앙값)로 다시 실행. 설정은 c3에서 고른 것 그대로.
set -u
cd "$(dirname "$0")/../.."
W=20
export RV3_CORR=2.5
run() { echo "=== $(date +%H:%M:%S) $*"; python -B "$@" 2>&1 | grep -v -i "warn"; }
run analysis/research_v3/run_stage0.py
run analysis/research_v3/run_predictors.py --workers $W
run analysis/research_v3/run_policies.py --mode baselines --workers $W
run analysis/research_v3/run_policies.py --mode corr --seeds 1 --hp_from c3 --workers $W
echo "=== $(date +%H:%M:%S) 전체 끝"

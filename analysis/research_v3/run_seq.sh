#!/usr/bin/env bash
# 17:00에 시작: 판단 모델 60초 시계열 직접 입력 실험 -> 끝나면 결과 커밋. 로그: analysis_output/research_v3/run_seq.log
set -u
cd "$(dirname "$0")/../.."
while [ "$(date +%H%M)" -lt 1700 ]; do sleep 30; done
echo "=== $(date +%H:%M:%S) 시작"
python -B analysis/research_v3/run_policies.py --mode seq --seeds 3 --workers 22 2>&1 | grep -v -i warn
git add analysis/research_v3 analysis_output/research_v3 2>/dev/null
git commit -q -m "1123 3차: 판단 모델 60초 시계열 직접 입력 실험 결과 (구성 A·D, 반복 3)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push origin master 2>&1 | tail -1
echo "=== $(date +%H:%M:%S) 끝"

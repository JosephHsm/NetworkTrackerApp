#!/usr/bin/env bash
# 4차 첫 실행(--mode v4) 다음 순서 (12/19): 1·2번 재확인용 DQN 기록 → 집계 → 진단 ①(실제 미래 값) → ②·③ 목표 맞춘 예측과 연결 방식 → 예측 범위 10·20·30초 예측기 → 구성 B 정책
# 저장소 루트에서: bash analysis/research_v4/run_after_v4.sh
# 단계마다 실패해도 다음 단계로 (로그로 확인)
O=analysis_output/research_v4/c3
python -B analysis/research_v4/summarize_v4.py || echo "FAILED: python -B analysis/research_v4/summarize_v4.py"
python -B analysis/research_v4/diag_v4_runs.py --workers 10 || echo "FAILED: python -B analysis/research_v4/diag_v4_runs.py --workers 10"
python -B analysis/research_v4/diag_v4_check.py > $O/diag_v4_check.log || echo "FAILED: python -B analysis/research_v4/diag_v4_check.py > $O/diag_v4_check.log"
for H in 10 20 30; do
  RV4_H=$H python -B analysis/research_v4/run_policies.py --mode v4oracle --workers 20 || echo "FAILED:   RV4_H=$H python -B analysis/research_v4/run_policies.py --mode v4oracle --workers 20"
done
python -B analysis/research_v4/targets.py --workers 5 || echo "FAILED: python -B analysis/research_v4/targets.py --workers 5"
python -B analysis/research_v4/run_policies.py --mode v4tgt --workers 20 || echo "FAILED: python -B analysis/research_v4/run_policies.py --mode v4tgt --workers 20"
for H in 10 20 30; do
  RV4_H=$H python -B analysis/research_v4/run_predictors.py --stage 2 --models persist lgbm --workers 10 || echo "FAILED:   RV4_H=$H python -B analysis/research_v4/run_predictors.py --stage 2 --models persist lgbm --workers 10"
done
for H in 10 20 30; do
  RV4_H=$H python -B analysis/research_v4/run_policies.py --mode v4pred --workers 20 || echo "FAILED:   RV4_H=$H python -B analysis/research_v4/run_policies.py --mode v4pred --workers 20"
done
echo "ALL DONE"

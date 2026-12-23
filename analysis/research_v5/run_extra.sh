#!/usr/bin/env bash
# run_all.sh가 끝난 뒤: 예측을 '학습 벌점'으로 쓰는 방식(S)으로 예측 범위 10·20·30초·수단별 비교 + 판단 추적용 모델 저장
R="python -B analysis/research_v5/run.py --workers 18"
O=analysis_output/research_v5/c3/logs
$R --mode main --seeds 5 --configs S10 S20 S30 Sdw > $O/main_s.log 2>&1; tail -1 $O/main_s.log
$R --mode main --seeds 5 --configs Sac --save_all --out final > $O/final.log 2>&1; tail -1 $O/final.log
echo EXTRA_DONE

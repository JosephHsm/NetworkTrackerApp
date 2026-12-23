#!/usr/bin/env bash
# run_extra.sh가 끝난 뒤: ① 벌점 방식이 왜 좋은지 가르는 비교 ② 벌점 방식의 보정값 민감도 ③ 최종 재학습 ④ 판단 추적 ⑤ 연산량 (한가할 때 마지막에)
O=analysis_output/research_v5/c3/logs
python -B analysis/research_v5/ablate.py --seeds 5 --workers 18 > $O/ablate.log 2>&1; tail -n 1 $O/ablate.log
for c in 2 2.5; do
  RV3_CORR=$c python -B analysis/research_v5/run.py --workers 18 --mode main --configs Sac --seeds 3 > analysis_output/research_v5/c$c/logs/sac.log 2>&1; tail -n 1 analysis_output/research_v5/c$c/logs/sac.log
done
python -B -X utf8 analysis/research_v5/final.py --workers 15 > $O/final_models.log 2>&1; tail -n 1 $O/final_models.log
TRACE_WORKERS=16 python -B -X utf8 analysis/research_v5/trace.py > $O/trace.log 2>&1; tail -n 1 $O/trace.log | cut -c1-200
python -B -X utf8 analysis/research_v5/cost.py > $O/cost.log 2>&1; tail -n 2 $O/cost.log
echo EXTRA2_DONE

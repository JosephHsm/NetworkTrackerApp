#!/usr/bin/env bash
# 5차 전체 재실험. 저장소 루트에서: bash analysis/research_v5/run_all.sh  (중단해도 다시 돌리면 이어서 함)
# 먼저 한 번: contexts.py → avg.py → targets.py → risk.py
R="python -B analysis/research_v5/run.py --workers 18"
O=analysis_output/research_v5/c3/logs; mkdir -p $O
go() { local n=$1; shift; $R --mode $n "$@" > $O/$n.log 2>&1; tail -1 $O/$n.log; }
go base
go hp --seeds 2
go main --seeds 5
go reward --seeds 3
go lite --seeds 3
go only --seeds 3
go oracle --seeds 3
# 보정값 민감도: +2, +2.5 dB (설정은 c3에서 고른 것)
for c in 2 2.5; do
  export RV3_CORR=$c; P=analysis_output/research_v5/c$c; mkdir -p $P/logs
  { python -B analysis/research_v5/contexts.py && python -B analysis/research_v5/avg.py && python -B analysis/research_v5/targets.py && $R --mode base && $R --mode main --configs A M Tac --seeds 3 ; } > $P/logs/all.log 2>&1; tail -1 $P/logs/all.log
  unset RV3_CORR
done
echo ALL_DONE

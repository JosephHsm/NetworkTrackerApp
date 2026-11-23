#!/usr/bin/env bash
# 15:50에 한 번, DQN 모든 조합이 끝나면 한 번: 보고서 다시 만들고 커밋·푸시. 로그: analysis_output/research_v3/final_commit.log
set -u
cd "$(dirname "$0")/../.."
commit() {
  python -B analysis/research_v3/build_report_v3.py 2>&1 | grep -v -i warn | tail -1
  n=$(grep -c '"policy": "dqn"' analysis_output/research_v3/c3/policy/grid.jsonl)
  git add analysis/research_v3 analysis_output/research_v3 viz_build/research_v3_results.html 2>/dev/null
  git commit -q -m "1123 3차: $1 (DQN 모든 조합 $n/240)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push origin master 2>&1 | tail -1
  echo "$(date +%H:%M) 커밋 완료 ($1, DQN $n/240)"
}
while [ "$(date +%H%M)" -lt 1550 ]; do sleep 30; done
commit "발표 전 보고서 갱신"
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'run_grid.sh' -and \$_.Name -eq 'bash.exe' -and \$_.CommandLine -notmatch 'snapshot' }) { exit 0 } else { exit 1 }"; do sleep 60; done
commit "DQN 모든 조합 완료, 최종 보고서"

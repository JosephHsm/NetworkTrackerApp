"""교수님 피드백 3: A3 기준(offset+히스테리시스)과 TTT가 결과에 주는 영향 — 재생 환경에서 규칙만 바꿔 31세션 전체 평가.
학습 없는 규칙이라 묶음 나눌 필요 없음. 보정값은 RV3_CORR (기본 +3).

python -B analysis/research_v3/diag_a3_sweep.py
출력: analysis_output/research_v3/<보정값>/diag/a3_sweep.json
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E
import prep
import rules

OFFS = (0, 1, 2, 3, 4, 5, 6, 8)
TTTS = (0, 2, 5, 10)


def one(args):
    off, ttt = args
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    cfg = E.EnvCfg(a3_db=-99.0)        # 후보 문턱을 풀고 규칙이 직접 판단
    acts = C.ACTS
    ag = rules.RuleAgent(dict(extra={a: off - 3.0 for a in acts}, ttt={a: float(ttt) for a in acts},
                              recent={a: 0.0 for a in acts}))
    Ts, Bs = [], []
    for k in range(C.N_FOLDS):            # SINR 표는 묶음별로만 있음 → 시험 묶음 세션을 그 묶음 표로
        tabs = prep.sinr_tables(ss, fold, k)
        for s in [x for x in ss if fold[x.name] == k]:
            Ts.append(E.Replay(cfg).run(s, ag, tabs[s.name])[0])
            Bs.append(E.Replay(E.EnvCfg(network=True)).run(s, None, tabs[s.name])[0])
    v = E.versus(E.total(Ts), E.total(Bs))
    v["util"] = E.utility(E.total(Ts), E.total(Bs))
    return dict(off=off, ttt=ttt, **{k: v[k] for k in ("ho", "pp", "forced", "ho_red", "pp_red", "weak_delta_pp", "rsrp_loss", "util")})


def main():
    jobs = [(o, t) for o in OFFS for t in TTTS]
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(one, jobs))
    C.dump(C.OUT / "diag" / "a3_sweep.json", res)
    print(f"보정 +{C.CORR:g} dB  (실제 망 대비)")
    for r in res:
        print(f"A3 {r['off']:>2} dB TTT {r['ttt']:>2}s  HO {r['ho']:5.0f} ({r['ho_red']:+.0%})  핑퐁 {r['pp']:4.0f} ({r['pp_red']:+.0%})  "
              f"강제 {r['forced']:4.0f}  약전계 {r['weak_delta_pp']:+.2f}%p  RSRP손실 {r['rsrp_loss']:+.2f} dB  효용 {r['util']:.2f}")


if __name__ == "__main__":
    main()

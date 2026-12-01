"""12/01 이슈 ⑥: 입력 빼고 다시 학습한 DQN(구성 A)이 '늦게 따라감'·손해를 줄이는지 비교.
diag_policy_runs.py --drop 결과(joint_drop-*)와 원래 joint를 같은 시험 세션에서 비교한다.

python -B analysis/research_v3/diag_drop_compare.py
출력: analysis_output/research_v3/c3/diag/drop_compare.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C
from diag_cases import classify_session
from diag_policy_analyze import load, summ

NAMES = {"joint": "원래 (모든 입력)", "joint_drop-other_band": "다른 대역 이웃 뺌",
         "joint_drop-act+speed": "이동수단·속도 뺌", "joint_drop-other_band+act+speed": "셋 다 뺌"}


def main():
    ss = {s.name: s for s in C.load_sessions()}
    out = {}
    for name, label in NAMES.items():
        runs = load(name)
        if len(runs) < C.N_FOLDS:
            print(name, "회차 부족", sorted(runs))
            continue
        res = {n: r for k in runs for n, r in runs[k]["res"].items()}
        s = summ(res)
        recs = []
        for n, r in res.items():
            o, _ = classify_session(n, ss[n].act, r["trace"], {})
            recs += o
        df = pd.DataFrame(recs)
        cnt = df.case.value_counts()
        late = df[df.case == "늦게 따라감"]
        forced = df[df.case == "버티다 강제 이동"]
        decs = [d for k in runs for d in runs[k]["decisions"] if d["mask"][1]]
        gap = np.array([d["q"][1] - d["q"][0] for d in decs])
        mv = pd.DataFrame(dict(m=[d["margin"] for d in decs], a=[d["a"] for d in decs], rec=[d["recent_b"] for d in decs]))
        by_m = {str(b): round(float(g.a.mean()), 3) for b, g in mv[~mv.rec].groupby(pd.cut(mv.m, [3, 5, 7, 10, 15, 99]), observed=True)}
        out[name] = dict(label=label, summary=s, n_net_ho=int(len(df)),
                         share={c: round(float(v / len(df)), 3) for c, v in cnt.items()},
                         loss30={c: round(float(g.loss30.mean()), 2) for c, g in df.groupby("case")},
                         late_delay_med=float(late.delay.median()) if len(late) else None,
                         late_delay_p75=float(late.delay.quantile(.75)) if len(late) else None,
                         forced_delay_med=float(forced.delay.median()) if len(forced) else None,
                         close_call=round(float(np.mean(np.abs(gap) < 0.3)), 3), n_dec=len(decs),
                         move_by_margin=by_m)
    C.dump(C.OUT / "diag" / "drop_compare.json", out)
    print(f"{'':16} HO감소 핑퐁감소 약한+pp 손해  강제 | 늦게따라감 지연중앙 강제이동 | 동점비율")
    for n, o in out.items():
        s = o["summary"]
        print(f"{o['label']:16} {s['ho_red']*100:5.1f}% {s['pp_red']*100:5.1f}% {s['weak']:+.2f} {s['loss']:.2f} {s['forced']:4.0f} | "
              f"{o['share'].get('늦게 따라감', 0)*100:4.1f}% {o['late_delay_med']}s {o['share'].get('버티다 강제 이동', 0)*100:4.1f}% | {o['close_call']*100:.0f}%")
        print("   차이별 옮김:", o["move_by_margin"])


if __name__ == "__main__":
    main()

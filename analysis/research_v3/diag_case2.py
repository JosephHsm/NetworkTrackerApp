"""피드백 1번 (12/19): 그림 10 대표 장면 ②(9/25 차량)에서 모델이 망보다 먼저 286 → 363으로 옮긴 결정을 분해한다.

- 모델: diag_policy_runs.py의 joint(DQN 구성 A, 회차 0) — 그림 10과 같은 모델.
- 방법: 그 결정의 입력 묶음을 하나씩 전체 결정의 중앙값으로 바꿨을 때 (옮김 − 머묾) 점수가 얼마나 바뀌나 (diag_scenarios.py와 같은 방법).
- 비교: 차이가 비슷한(보정 후 2.5~3.5 dB) 다른 결정에서 옮긴 비율, 옮긴 결정과 머문 결정의 입력 차이.
  ※ 새 데이터로 다시 학습한 뒤에도 같은 장면(모델이 혼자 먼저 옮김)이 나오는지 다시 본다 (사용자 요청 12/19).

python -B analysis/research_v3/diag_case2.py
출력: analysis_output/research_v3/c3/diag/case2.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from diag_scenarios import GROUPS, net_of

RUNS = C.OUT / "diag" / "runs"


def main():
    G = dict(GROUPS)
    G["두 번째 후보"] = list(range(34, 40))
    runs = {k: pickle.load(open(RUNS / f"joint_k{k}.pkl", "rb")) for k in range(C.N_FOLDS)}
    ref = np.median(np.stack([d["obs"] for r in runs.values() for d in r["decisions"]]), 0)
    q = net_of(runs[0])
    tgt = next(d for d in runs[0]["decisions"] if "20260925_163819" in d["sess"]
               and d["cur"] == (100, 286) and d["b"] == (100, 363) and d["a"] == 1)
    x = tgt["obs"][None]
    q0 = q(x)[0]
    gap0 = float(q0[1] - q0[0])
    why = {}
    for n, idx in G.items():
        xp = x.copy()
        xp[:, idx] = ref[idx]
        qp = q(xp)[0]
        why[n] = round(gap0 - float(qp[1] - qp[0]), 3)
    out = {"decision": dict(t=tgt["t"], cur=list(tgt["cur"]), b=list(tgt["b"]), cur_rsrp=tgt["cur_rsrp"], cur_rsrq=tgt["cur_rsrq"],
                            b_rsrp_corr=tgt["b_rsrp"], margin=tgt["margin"], dwell=round(tgt["dwell"], 1), ho30=tgt["ho30"],
                            speed_kmh=round(tgt["speed"] * 3.6, 1), age_s=round(tgt["age"], 1), gap=round(gap0, 3)),
           "why": dict(sorted(why.items(), key=lambda kv: -abs(kv[1])))}
    after = [d for d in runs[0]["decisions"] if d["sess"] == tgt["sess"] and 0 < d["t"] - tgt["t"] <= 20]
    out["after"] = [dict(dt=round(d["t"] - tgt["t"], 1), cur=list(d["cur"]), cur_rsrp=d["cur_rsrp"], b=list(d["b"]),
                         b_rsrp=d["b_rsrp"], a=d["a"]) for d in after]
    rows = []
    for k, r in runs.items():
        for d in r["decisions"]:
            if d["mask"][1] and d["b_rsrp"] is not None and not d["recent_b"]:
                rows.append(dict(m=d["margin"], a=d["a"], cur=d["cur_rsrp"], rsrq=d["cur_rsrq"], dwell=d["dwell"],
                                 ho30=d["ho30"], kmh=d["speed"] * 3.6, age=d["age"]))
    df = pd.DataFrame(rows)
    bins = [-99, 2, 3, 4, 5, 7, 10, 99]
    mb = pd.cut(df.m, bins)
    out["move_rate_by_margin"] = {str(k): [round(float(v.mean()), 3), int(len(v))] for k, v in df.groupby(mb, observed=True).a}
    m3 = df[(df.m >= 2.5) & (df.m <= 3.5)]
    out["margin3"] = {"n": int(len(m3)), "moved": round(float(m3.a.mean()), 3),
                      "median_by_action": m3.groupby("a")[["cur", "rsrq", "dwell", "ho30", "kmh", "age"]].median().round(1).to_dict("index")}
    p = C.OUT / "diag" / "case2.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()

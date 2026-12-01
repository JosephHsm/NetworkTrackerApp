"""조합별 '줄인 핸드오버' 해부: 모델이 안 따라간 망 핸드오버 중 나중에 보니 불필요했던 것은 몇 %인가, 그중 핑퐁은 몇 %인가.

망 핸드오버마다 사후 판정 (모델과 무관, 세션 값만 씀, 이웃 값 +3 dB 보정):
  핑퐁           : 망이 30초 안에 원래 셀로 되돌아감
  잠깐 들른 셀   : 망이 10초 안에 또 다른 셀로 떠남
  이득 작음      : 옮긴 뒤 30초 동안 (새 셀 − 원래 셀) 평균이 3 dB 미만
  필요           : 위에 해당 없음 (새 셀이 30초 동안 분명히 셈, 또는 원래 셀이 목록에서 사라짐)
모델이 '안 따라감' = diag_cases 분류에서 건너뜀 · 핑퐁 피함 · 안 따라감(기타)

python -B analysis/research_v3/diag_combo_analyze.py
출력: analysis_output/research_v3/c3/diag/combo_analysis.json
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import common as C
from diag_cases import classify_session

COMBO = C.OUT / "diag" / "combo"
NOT_FOLLOWED = ("건너뜀", "핑퐁 피함", "안 따라감(기타)")
LABELS = ("핑퐁", "잠깐 들른 셀", "이득 작음", "필요")


def hindsight(ss):
    """(세션, 시각) -> 사후 판정"""
    lab = {}
    for S in ss:
        R = S.rows
        T = np.array([r.t for r in R])
        for j in range(1, len(R)):
            A, B = R[j - 1].sk, R[j].sk
            if A == B:
                continue
            t = R[j].t
            # 망이 B를 떠나는 시각과 행선지
            nxt = next(((R[i].t, R[i].sk) for i in range(j + 1, len(R)) if R[i].sk != B), None)
            if nxt and nxt[1] == A and nxt[0] - t <= C.PP_S:
                lab[(S.name, round(t, 3))] = "핑퐁"
                continue
            if nxt and nxt[0] - t <= 10:
                lab[(S.name, round(t, 3))] = "잠깐 들른 셀"
                continue
            hi = np.searchsorted(T, t + 30, side="right")
            gains, a_seen, n = [], 0, 0
            for r in R[j:hi]:
                n += 1
                if A in r.m:
                    a_seen += 1
                    if B in r.m:
                        gains.append(r.m[B][0] - r.m[A][0])
            if n and a_seen / n < 0.5:
                lab[(S.name, round(t, 3))] = "필요"          # 원래 셀이 곧 사라짐
            elif gains and np.mean(gains) < 3:
                lab[(S.name, round(t, 3))] = "이득 작음"
            else:
                lab[(S.name, round(t, 3))] = "필요"
    return lab


def main():
    ss = C.load_sessions()
    by = {s.name: s for s in ss}
    lab = hindsight(ss)
    allnet = collections.Counter(lab.values())
    out = {"net_all": dict(allnet), "combos": {}}
    for pol in ("dqn", "ppo", "sac"):
        for cfg in "ABCD":
            files = [COMBO / f"{pol}_{cfg}_k{k}.pkl" for k in range(C.N_FOLDS)]
            if not all(f.exists() for f in files):
                continue
            nf, fol, solo, summ = collections.Counter(), collections.Counter(), 0, []
            n_net = n_model_ho = 0
            for f in files:
                d = pickle.load(open(f, "rb"))
                summ.append(d["summary"])
                for n, tr in d["res"].items():
                    recs, so = classify_session(n, by[n].act, tr, {})
                    solo += so
                    n_net += len(recs)
                    n_model_ho += sum(1 for x in tr if x[5] is not None)
                    for e in recs:
                        L = lab.get((n, round(e["t"], 3)), "?")
                        (nf if e["case"] in NOT_FOLLOWED else fol)[L] += 1
            tot_nf = sum(nf.values())
            unnecessary = sum(nf[k] for k in ("핑퐁", "잠깐 들른 셀", "이득 작음"))
            out["combos"][f"{pol.upper()}-{cfg}"] = dict(
                n_net=n_net, n_model_ho=n_model_ho, n_not_followed=tot_nf, solo=solo,
                not_followed={k: nf[k] for k in LABELS},
                share_unnecessary=round(unnecessary / max(tot_nf, 1), 3),
                share_pp=round(nf["핑퐁"] / max(tot_nf, 1), 3),
                followed={k: fol[k] for k in LABELS},
                summary_seed0={k: round(float(np.mean([s[k] for s in summ])), 3) for k in summ[0]},
            )
    # 주 실험(반복 5) 평균
    main_rows = [r for r in C.read_jsonl(C.OUT / "policy" / "main.jsonl") if "error" not in r]
    agg = collections.defaultdict(list)
    for r in main_rows:
        agg[f"{r['policy'].upper()}-{r['config']}"].append(r["test_summary"])
    out["main5"] = {k: {m: round(float(np.mean([s[m] for s in v])), 3) for m in ("ho_red", "pp_red", "weak_delta_pp", "rsrp_loss")} | {"n": len(v)}
                    for k, v in sorted(agg.items())}
    C.dump(C.OUT / "diag" / "combo_analysis.json", out)
    print("망 핸드오버 사후 판정:", dict(allnet))
    print(f"{'조합':7} {'HO감소':>6} {'핑퐁감소':>7} {'손해':>5} | 안 따라감 {'불필요%':>6} {'핑퐁%':>5} | 핑퐁/잠깐/이득작음/필요")
    for k, o in out["combos"].items():
        m = out["main5"].get(k, {})
        nf = o["not_followed"]
        print(f"{k:7} {m.get('ho_red', 0)*100:5.1f}% {m.get('pp_red', 0)*100:6.1f}% {m.get('rsrp_loss', 0):5.2f} | {o['n_not_followed']:6} "
              f"{o['share_unnecessary']*100:6.1f}% {o['share_pp']*100:5.1f}% | {nf['핑퐁']}/{nf['잠깐 들른 셀']}/{nf['이득 작음']}/{nf['필요']}")


if __name__ == "__main__":
    main()

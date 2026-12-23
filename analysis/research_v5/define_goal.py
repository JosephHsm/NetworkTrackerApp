"""5차 2-1 목표 정의 (12/22 피드백): 지금까지 '불필요한 핸드오버'로 센 것을 조건별로 나눠 본다. 실제 망의 핸드오버 기준.

판정 순서(겹치면 앞 것): 핑퐁(30초 안에 원래 셀로) → 잠깐 들름(10초 안에 또 다른 셀로) → 원래 셀 사라짐(필요) →
  옮긴 뒤 30초 평균 (새 − 원래, 보정 +3): ≤−3 나빠짐 / −3~0 조금 나빠짐 / 0~3 조금 좋아짐 / 3 이상 좋아짐
함께 보는 것: 새 셀에 머무는 동안 실제로 얼마나 이득이었나 (안 옮겼다면 잃었을 신호)

python -B analysis/research_v5/define_goal.py   → analysis_output/research_v5/goal.json
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "research_v4"))
import numpy as np, pandas as pd
import common as C

def main():
    ss = C.load_sessions()
    ev = []
    for s in ss:
        R = s.rows
        hos = [i for i in range(1, len(R)) if R[i].sk != R[i-1].sk]
        for n, i in enumerate(hos):
            A, B, t = R[i-1].sk, R[i].sk, R[i].t
            nx = hos[n+1] if n+1 < len(hos) else None
            stay = R[nx].t - t if nx else R[-1].t - t
            g, gs, seen, m = [], [], 0, 0
            for j in range(i, len(R)):
                r = R[j]
                if r.t - t > 30: break
                m += 1
                if A in r.m:
                    seen += 1
                    if B in r.m:
                        d = r.m[B][0] - r.m[A][0]
                        g.append(d)
                        if nx is None or j < nx: gs.append(d)
            back = any(R[h].sk == A and R[h].t - t < 30 for h in hos[n+1:n+30])
            nxt = R[nx].sk if nx else None
            g30 = np.mean(g) if g else np.nan
            if nxt == A and stay < 30: c = "1 핑퐁(바로 되돌아옴)"
            elif back: c = "1b 핑퐁(다른 셀 거쳐 되돌아옴)"
            elif nx and stay <= 10: c = "2 잠깐 들름(10초 안에 또 다른 셀)"
            elif m and seen/m < .5: c = "5 필요(원래 셀 사라짐)"
            elif np.isnan(g30): c = "6 비교 불가"
            elif g30 <= -3: c = "3a 나빠짐(3 dB 이상)"
            elif g30 < 0: c = "3b 조금 나빠짐(0~3 dB)"
            elif g30 < 3: c = "4 조금 좋아짐(0~3 dB)"
            else: c = "7 좋아짐(3 dB 이상)"
            ev.append(dict(sess=s.name, era=s.era, act=s.act, t=t, c=c, stay=stay, g30=g30, gstay=np.mean(gs) if gs else np.nan, inter=A[0] != B[0]))
    d = pd.DataFrame(ev)
    out = {}
    for er, e in [("old", d[d.era=="old"]), ("new", d[d.era=="new"])] + [("new_"+a, d[(d.era=="new")&(d.act==a)]) for a in ("car","subway","ktx","walking")]:
        t = e.groupby("c").agg(n=("c","size"), stay=("stay","median"), gstay=("gstay","median"), g30=("g30","median"), worse_during=("gstay", lambda x: float((x<0).mean())))
        t["share"] = t.n/len(e)
        out[er] = dict(n=len(e), cls={k: {a: (round(float(b),3)) for a,b in r.items()} for k, r in t.iterrows()})
        print("==", er, len(e)); print(t.round(3).to_string())
    Path(ROOT/"analysis_output/research_v5").mkdir(parents=True, exist_ok=True)
    C.dump(ROOT/"analysis_output/research_v5/goal.json", out)
main()

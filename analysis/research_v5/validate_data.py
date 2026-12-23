"""5차 2-2 데이터 검증 (12/22 피드백): 새 데이터(12/02~)에서 2·3차 때 찾은 문제가 다시 생겼나. 보정하지 않은 원래 값으로 본다.

  1 시차        : 핸드오버 직전 셀 정보가 얼마나 묵었나, 두 스냅숏 측정 시각 차이, 폰이 새 값을 주는 간격(화면 켜짐·꺼짐)
  2 떨어져 보임 : 핸드오버 직전 서빙 값 → 직후 서빙 값이 내려간 비율. 같은 순간에 두 셀을 비교하면 어떤가
  3 이웃 값 편향: 같은 셀이 서빙일 때 − 이웃일 때 (3차에서 +3 dB 보정한 것). 이동수단별, 앞뒤 측정 간격별
  4 결과 영향   : 서빙 셀 표시와 이웃 목록이 서로 다른 시각 값인 행, 신선하지 않은 행 비율
  5 떠난 뒤 품질: 핸드오버 뒤 30초 동안 새 셀 − 원래 셀 (보정 +2 / +2.5 / +3). 나빠짐 / 비슷 / 좋아짐

python -B analysis/research_v5/validate_data.py
출력: analysis_output/research_v5/validate.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["RV3_CORR"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "research_v4"))
import numpy as np
import pandas as pd

import common as C

OUT = ROOT / "analysis_output" / "research_v5" / "validate.json"
V14 = ("20261016", "20261025")


def era(s):
    return "new" if s.date >= C.NEW_FROM else ("v14" if s.date in V14 else "old")


def q(v, p=(10, 25, 50, 75, 90)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return dict(n=int(len(v)), mean=round(float(v.mean()), 2), **{f"p{x}": round(float(np.percentile(v, x)), 2) for x in p}) if len(v) else dict(n=0)


def ci_med(v, n=1000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return None
    r = np.random.default_rng(0)
    b = [np.median(r.choice(v, len(v))) for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]


def events(ss):
    ev = []
    for s in ss:
        R = s.rows
        for i in range(1, len(R)):
            a, b = R[i - 1], R[i]
            if a.sk == b.sk or b.t - a.t > 15:
                continue
            A, B = a.sk, b.sk
            e = dict(sess=s.name, era=era(s), act=s.act, i=i, t=b.t, same=A[0] == B[0], speed=a.speed,
                     pre_stale=b.t - (a.t - a.age), post_age=b.age, snap_gap=(b.t - b.age) - (a.t - a.age),
                     A_pre=a.m[A][0], B_post=b.m[B][0],
                     B_pre=a.m[B][0] if B in a.m else np.nan, A_post=b.m[A][0] if A in b.m else np.nan)
            g, gi, seen, n, left = [], [], 0, 0, None       # 30초 동안 새 − 원래 (원래 값, 보정 전). gi = 망이 새 셀에 붙어 있는 동안만
            for r in R[i:]:
                if r.t - b.t > 30:
                    break
                n += 1
                if r.sk != B and left is None:
                    left = (r.t - b.t, r.sk)
                if A in r.m:
                    seen += 1
                    if B in r.m:
                        rb = 1.0 * (r.sk == B) - 1.0 * (r.sk == A)     # 새 셀이 서빙이면 이웃값(A)에 +c, 반대면 B에 +c
                        g.append((r.m[B][0] - r.m[A][0], rb))
                        if left is None and r.sk == B:
                            gi.append(r.m[B][0] - r.m[A][0])
            e["a_seen"] = seen / max(n, 1)
            for c in (0.0, 2.0, 2.5, 3.0):
                e[f"g30_{c:g}"] = float(np.mean([x - c * rb for x, rb in g])) if g else np.nan
            e["g_stay_raw"] = float(np.mean(gi)) if gi else np.nan
            e["stay"] = left[0] if left else np.nan
            e["pp"] = bool(left and left[1] == A)
            e["short"] = bool(left and left[0] <= 10 and left[1] != A)
            ev.append(e)
    return pd.DataFrame(ev)


def main():
    ss = C.load_sessions(use_cache=False)
    ev = events(ss)
    out = {}
    for er in ("old", "v14", "new"):
        S = [s for s in ss if era(s) == er]
        E = ev[ev.era == er]
        F = E[E.same].copy()
        gaps, age, fresh, rows = [], [], 0, 0
        for s in S:
            m = np.array([r.t - r.age for r in s.rows])
            ch = m[np.r_[True, np.abs(np.diff(m)) > 0.15]]
            gaps += np.diff(ch).tolist()
            age += [r.age for r in s.rows]
            fresh += sum(r.fresh for r in s.rows)
            rows += len(s.rows)
        F["drop"] = F.B_post < F.A_pre
        o = dict(sessions=len(S), hours=round(sum(s.t[-1] - s.t[0] for s in S) / 3600, 2), rows=rows, n_ho=len(E), n_same=len(F),
                 info_gap=q(gaps), age=q(age), fresh_share=round(fresh / max(rows, 1), 4),
                 pre_stale=q(F.pre_stale), snap_gap=q(F.snap_gap),
                 looks_drop=round(float(F["drop"].mean()), 3), drop_size=q((F.B_post - F.A_pre)[F["drop"]]))
        now = (F.B_post - F.A_post)
        o["same_time"] = {f"c{c:g}": dict(margin=q(now - c), new_stronger=round(float((now.dropna() - c > 0).mean()), 3),
                                          weaker3=round(float((now.dropna() - c <= -3).mean()), 3)) for c in (0, 2, 2.5, 3)}
        o["drop_reason"] = dict(n=int(F["drop"].sum()), orig_gone=int((F["drop"] & F.A_post.isna()).sum()),
                                new_stronger_now=round(float(((now - 2.5)[F["drop"]].dropna() > 0).mean()), 3),
                                orig_fell=q((F.A_post + 2.5 - F.A_pre)[F["drop"]]))
        both = F[F.B_pre.notna() & F.A_post.notna()].copy()
        both["role"] = ((both.B_post - both.B_pre) - (both.A_post - both.A_pre)) / 2
        o["role"] = {}
        for lab, lo, hi in (("<1.2s", -1, 1.2), ("1.2-2.5s", 1.2, 2.5), ("2.5-5s", 2.5, 5), ("5s+", 5, 1e9)):
            g = both[(both.snap_gap > lo) & (both.snap_gap <= hi)]
            o["role"][lab] = dict(n=len(g), med=round(float(g.role.median()), 2) if len(g) else None, ci=ci_med(g.role))
        o["role_act"] = {a: dict(n=len(g), med=float(g.role.median()), ci=ci_med(g.role)) for a, g in both[both.snap_gap <= 2.5].groupby("act")}
        # 떠난 뒤 품질 (핑퐁 제외/포함)
        o["after30"] = {}
        for c in ("0", "2", "2.5", "3"):
            g = F[F[f"g30_{c}"].notna()][f"g30_{c}"]
            o["after30"][c] = dict(n=len(g), med=round(float(g.median()), 2), worse3=round(float((g <= -3).mean()), 3),
                                   worse0=round(float((g < 0).mean()), 3), lt3=round(float((g < 3).mean()), 3))
        out[er] = o
    ev.to_csv(OUT.parent / "ho_events.csv", index=False) if OUT.parent.exists() else None
    C.dump(OUT, out)
    ev.to_csv(OUT.parent / "ho_events.csv", index=False)
    for er, o in out.items():
        print("==", er)
        for k, v in o.items():
            print("  ", k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()

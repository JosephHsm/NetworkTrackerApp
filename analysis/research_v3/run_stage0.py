"""3차 0단계 점검 (구조도 5·8·15절).

python -B analysis/research_v3/run_stage0.py

① 역할 차이(같은 셀이 서빙->이웃, 이웃->서빙으로 바뀔 때 값 변화)를 셀 정보 나이별로 다시 잰다. 원본 CSV 기준(보정 전).
② 주파수 간 핸드오버로 같은 분석 -> S2용 다른 주파수 보정값 후보.
③ 보정값을 적용한 세션에서 핸드오버 앞뒤 엇갈림이 평평해지는지 (보정 후 남은 차이).
④ "옮길래?" 순간 수, 경우 A/B 수, 1단계 학습 순간과 겹치는 비율.
출력: analysis_output/research_v3/<보정값>/stage0/stage0.json
"""
from __future__ import annotations

import collections
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import features as F


def _nb(js):
    m = {}
    try:
        for c in json.loads(js):
            if c.get("type") == "LTE" and c.get("rsrp") is not None and c.get("earfcn") is not None and c.get("pci") is not None:
                m[(int(c["earfcn"]), int(c["pci"]))] = float(c["rsrp"])
    except Exception:
        pass
    return m


def role_gap_raw(files):
    """원본 CSV에서 바로 앞뒤 행(2.5초 이하) 핸드오버의 역할 차이. 반환: {(same|inter, 나이 구간): dict}"""
    acc = collections.defaultdict(lambda: dict(old=[], new=[], before=[]))
    ctrl = collections.defaultdict(list)
    for f in files:
        d = pd.read_csv(f, low_memory=False).sort_values("timestamp", kind="stable")
        d = d.dropna(subset=["serving_pci", "serving_freq_arfcn", "rsrp_dbm"])
        rows = [(r.timestamp, int(r.serving_freq_arfcn), int(r.serving_pci), float(r.rsrp_dbm),
                 _nb(r.neighbors_json) if isinstance(r.neighbors_json, str) else {},
                 float(r.cell_info_age_ms) if not pd.isna(r.cell_info_age_ms) else 99999.0) for r in d.itertuples()]
        for a, b in zip(rows, rows[1:]):
            if b[0] - a[0] > 2500:
                continue
            age = max(a[5], b[5])
            ab = "0-1s" if age < 1000 else ("1-3s" if age < 3000 else "3s+")
            if (a[1], a[2]) == (b[1], b[2]):
                for key, v in a[4].items():
                    if key[0] == a[1] and key in b[4]:
                        ctrl[ab].append(b[4][key] - v)
                continue
            o, n = (a[1], a[2]), (b[1], b[2])
            if o in b[4] and n in a[4]:
                kind = "same" if a[1] == b[1] else "inter"
                g = acc[(kind, ab)]
                g["old"].append(b[4][o] - a[3])
                g["new"].append(b[3] - a[4][n])
                g["before"].append(a[4][n] - a[3])
    out = {}
    for (kind, ab), g in sorted(acc.items()):
        gap = [(n - o) / 2 for o, n in zip(g["old"], g["new"])]
        rng = np.random.default_rng(0)
        bs = [float(np.median(rng.choice(gap, len(gap)))) for _ in range(1000)] if len(gap) >= 5 else [np.nan]
        out[f"{kind}|{ab}"] = dict(n=len(gap), old_med=float(np.median(g["old"])), new_med=float(np.median(g["new"])),
                                   before_med=float(np.median(g["before"])), gap_med=float(np.median(gap)),
                                   gap_mean=float(np.mean(gap)), gap_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                   ctrl_med=float(np.median(ctrl[ab])) if ctrl[ab] else None)
    return out


def residual_after_corr(ss):
    """보정이 들어간 세션에서, 셀 정보 1초 미만 같은 주파수 핸드오버의 앞뒤 값 변화 (평평하면 0 근처)"""
    old, new, before, prof = [], [], [], collections.defaultdict(lambda: ([], []))
    for s in ss:
        R = s.rows
        for i in range(1, len(R)):
            a, r = R[i - 1], R[i]
            if r.sk == a.sk or r.sk[0] != a.sk[0] or r.t - a.t > 2.5 or a.age >= 1 or r.age >= 1:
                continue
            c, b = a.sk, r.sk
            if b not in a.m or c not in r.m:
                continue
            old.append(r.m[c][0] - a.m[c][0])
            new.append(r.m[b][0] - a.m[b][0])
            before.append(a.m[b][0] - a.m[c][0])
            ref = a.m[c][0]
            for k in (-2, -1, 1, 2):
                j = i + k if k < 0 else i + k - 1
                if 0 <= j < len(R) and abs(R[j].t - r.t) < 10:
                    if c in R[j].m:
                        prof[k][0].append(R[j].m[c][0] - ref)
                    if b in R[j].m:
                        prof[k][1].append(R[j].m[b][0] - ref)
    return dict(n=len(old), old_med=float(np.median(old)), new_med=float(np.median(new)), before_med=float(np.median(before)),
                profile={str(k): dict(old=float(np.median(v[0])), new=float(np.median(v[1])), n_old=len(v[0]), n_new=len(v[1]))
                         for k, v in sorted(prof.items())})


def counts(ss):
    cand = A = B = 0
    by_act = collections.Counter()
    for s in ss:
        R = s.rows
        for i, r in enumerate(R):
            if not r.fresh:
                continue
            cur = r.sk
            best = max((v[0] for k, v in r.m.items() if k != cur and k[0] == cur[0]), default=None)
            if best is None or best - r.m[cur][0] < C.A3_DB:
                continue
            cand += 1
            by_act[s.act] += 1
            if F.ho_within(s, i):
                B += 1
            else:
                A += 1
    S1 = [x for s in ss for x in F.stage1_samples(s)]
    is_c = np.array([x["is_cand"] for x in S1])
    inter = np.array([x["inter"] for x in S1])
    pp = np.array([x["y"] for x in S1])
    return dict(candidate_moments=cand, case_A=A, case_B=B, by_act=dict(by_act), stage1_n=len(S1),
                stage1_pp_share=float(pp.mean()), stage1_cand_share_intra=float(is_c[~inter].mean()),
                stage1_inter_n=int(inter.sum()))


def main():
    t0 = time.time()
    files = C.session_files()
    print(f"보정값 같은 주파수 {C.CORR:+g} dB, 다른 주파수 {C.CORR_INTER:+g} dB  -> {C.OUT}")
    gap = role_gap_raw(files)
    print("① ② 원본 역할 차이 (셀 정보 나이별)")
    for k, v in gap.items():
        print(f"  {k:12s} n{v['n']:4d}  원래 셀 {v['old_med']:+.1f}  새 셀 {v['new_med']:+.1f}  직전 새-원래 {v['before_med']:+.1f}  "
              f"역할 차이 {v['gap_med']:.1f} (95% {v['gap_ci'][0]:.1f}~{v['gap_ci'][1]:.1f})  대조 {v['ctrl_med']}")
    ss = C.load_sessions()
    res = residual_after_corr(ss)
    print(f"③ 보정 후 (셀 정보 1초 미만, n{res['n']}): 원래 셀 {res['old_med']:+.1f}  새 셀 {res['new_med']:+.1f}  직전 새-원래 {res['before_med']:+.1f}")
    print("   앞뒤 2행 중앙값:", {k: (v['old'], v['new']) for k, v in res["profile"].items()})
    cn = counts(ss)
    print(f"④ 옮길래? 순간 {cn['candidate_moments']} (A {cn['case_A']} / B {cn['case_B']})  이동수단 {cn['by_act']}")
    print(f"   1단계 표본 {cn['stage1_n']} (핑퐁 {cn['stage1_pp_share']:.1%}), 같은 주파수 중 후보 순간과 겹침 {cn['stage1_cand_share_intra']:.1%}")
    out = dict(corr=C.CORR, corr_inter=C.CORR_INTER, role_gap_raw=gap, after_corr=res, counts=cn,
               elapsed_s=round(time.time() - t0, 1))
    C.dump(C.OUT / "stage0" / "stage0.json", out)
    print(f"끝 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

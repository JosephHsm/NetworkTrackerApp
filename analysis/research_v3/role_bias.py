"""'같은 셀도 서빙일 때가 이웃일 때보다 약 2.5dB 높다'(ROLE)의 원인 가리기.

핸드오버 앞뒤 두 스냅숏으로 잰 역할 차이
  role_A = A(서빙, 직전) - A(이웃, 핸드오버 행)      # 떠나는 셀
  role_B = B(서빙, 핸드오버 행) - B(이웃, 직전)      # 들어오는 셀
에는 진짜 역할 차이 말고도 '두 스냅숏 사이 신호 추세'가 섞인다.
떠나는 셀은 약해지는 중(A가 줄면 role_A가 커짐), 들어오는 셀은 세지는 중(role_B가 커짐)이라 둘 다 +로 부풀려진다.

점검:
 1) 스냅숏 간격별 role — 추세 때문이면 간격이 짧을수록 0에 가까워진다.
 2) 정지 세션(home)의 role — 움직임이 없으면 추세가 거의 없다.
 3) 추세 보정 role — 같은 셀이 '이웃'으로 찍힌 다른 스냅숏으로 기울기를 구해 핸드오버 순간 값을 외삽한 뒤 비교.

python -B -X utf8 analysis/research_v3/role_bias.py
출력: analysis_output/research_v3/c0/diag/role_bias.json
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

import diag_v15 as m

OUT = m.ROOT / "analysis_output" / "research_v3" / "c0" / "diag" / "role_bias.json"


def snapshots(d):
    """새 측정이 들어온 행만 (측정 시각이 150ms 넘게 바뀐 행)."""
    keep = d.meas_at.diff().abs().fillna(1e9) > 150
    s = d[keep & d.serving_pci.notna()].copy()
    s["key"] = list(zip(s.serving_freq_arfcn.astype(int), s.serving_pci.astype(int)))
    s["nbr"] = s.neighbors_json.map(m.nb)
    return s.reset_index(drop=True)


def events(s, sess):
    out = []
    for i in range(1, len(s)):
        p, r = s.iloc[i - 1], s.iloc[i]
        A, B = p.key, r.key
        if A == B or A[0] != B[0]:
            continue
        tp, ti = p.meas_at, r.meas_at
        e = dict(sess=sess, home="home" in sess, gap=(ti - tp) / 1000, before=p.rsrp_dbm, after=r.rsrp_dbm,
                 A_post=r.nbr.get(A, np.nan), B_pre=p.nbr.get(B, np.nan),
                 role_A=p.rsrp_dbm - r.nbr.get(A, np.nan), role_B=r.rsrp_dbm - p.nbr.get(B, np.nan))
        # B 추세: 핸드오버 전, 서빙이 아직 A인 더 앞 스냅숏에서 B가 이웃으로 찍힌 값
        bA = p.nbr.get(B)
        for k in range(i - 2, max(-1, i - 6), -1):
            q = s.iloc[k]
            if q.key != A:
                break
            if B in q.nbr and bA is not None and tp - q.meas_at > 500:
                slope = (bA - q.nbr[B]) / (tp - q.meas_at)
                e["role_B_tc"] = r.rsrp_dbm - (bA + slope * (ti - tp))
                break
        # A 추세: 핸드오버 뒤, 서빙이 B인 다음 스냅숏에서 A가 이웃으로 찍힌 값
        aB = r.nbr.get(A)
        for k in range(i + 1, min(len(s), i + 5)):
            q = s.iloc[k]
            if q.key != B:
                break
            if A in q.nbr and aB is not None and q.meas_at - ti > 500:
                slope = (q.nbr[A] - aB) / (q.meas_at - ti)
                e["role_A_tc"] = p.rsrp_dbm - (aB - slope * (ti - tp))
                break
        out.append(e)
    return out


def q(v):
    return m.q(v)


def main():
    ev = []
    for f in sorted(glob.glob(str(m.ROOT / "trackingcsv" / "new" / "*.csv"))):
        sess = os.path.basename(f).replace("network_log_", "").replace(".csv", "")
        ev += events(snapshots(m.load(f)), sess)
    e = pd.DataFrame(ev)
    both = lambda x: pd.concat([x.role_A, x.role_B])
    res = dict(n=len(e), all=q(both(e)), role_A=q(e.role_A), role_B=q(e.role_B))
    bins = [0, 1.5, 3, 6, 12, 1e9]
    e["gbin"] = pd.cut(e.gap, bins)
    res["by_gap"] = {str(k): dict(A=q(g.role_A), B=q(g.role_B)) for k, g in e.groupby("gbin", observed=True)}
    res["home"] = dict(A=q(e[e.home].role_A), B=q(e[e.home].role_B))
    res["moving"] = dict(A=q(e[~e.home].role_A), B=q(e[~e.home].role_B))
    tc = e.dropna(subset=["role_A_tc"]) if "role_A_tc" in e else e.iloc[:0]
    tb = e.dropna(subset=["role_B_tc"]) if "role_B_tc" in e else e.iloc[:0]
    res["trend_corrected"] = dict(A_raw=q(tc.role_A), A_tc=q(tc.role_A_tc), B_raw=q(tb.role_B), B_tc=q(tb.role_B_tc))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()

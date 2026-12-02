"""앱 v1.5(1초 행) 세션 점검: 셀 정보가 실제로 몇 초마다 새로 오나, 핸드오버 이슈 현상이 줄었나.

- 셀 정보 측정 시각 = timestamp - cell_info_age_ms. 이 값이 바뀐 행 = 폰이 새 셀 정보를 준 행.
- 핸드오버 = 연속 두 행에서 서빙 (EARFCN, PCI)가 바뀐 곳 (같은 주파수만 '떨어져 보임' 계산).
- 비교 대상: 5초 세션(v1.3 이전), v1.4 세션(10/16·10/25, 5초 행 + 1초 버퍼).

python -B -X utf8 analysis/research_v3/diag_v15.py
출력: analysis_output/research_v3/c0/diag/v15.json
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis_output" / "research_v3" / "c0" / "diag" / "v15.json"
V15 = ["20261202_064936", "20261202_070257", "20261202_152015", "20261202_160036"]
V14 = ["20261016_173420", "20261016_175448", "20261025_165305"]
ROLE = 2.5


def nb(js):
    try:
        L = json.loads(js) if isinstance(js, str) and js else []
    except json.JSONDecodeError:
        return {}
    out = {}
    for x in L:
        if x.get("type") == "LTE" and x.get("rsrp") is not None:
            k = (int(x["earfcn"]), int(x["pci"]))
            out[k] = max(out.get(k, -999), x["rsrp"])
    return out


def q(v):
    v = pd.Series(v, dtype=float).dropna()
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), p25=round(float(v.quantile(.25)), 2), med=round(float(v.median()), 2),
                p75=round(float(v.quantile(.75)), 2), p90=round(float(v.quantile(.9)), 2))


def group_of(f):
    if any(s in f for s in V15):
        return "v15"
    if any(s in f for s in V14):
        return "v14"
    return "old"


def load(f):
    d = pd.read_csv(f, low_memory=False).reset_index(drop=True)
    if d.timestamp.iloc[0] < 1e11:
        d["timestamp"] = d.timestamp * 1000
    d["meas_at"] = d.timestamp - d.cell_info_age_ms
    return d


def freshness(d):
    """새 셀 정보 도착 간격(초), 행 시점의 셀 정보 나이(초)."""
    m = d.meas_at.dropna()
    new = m[m.diff().abs() > 150]          # 측정 시각이 150ms 넘게 바뀐 행 = 새 측정
    gaps = new.diff().dropna() / 1000
    return gaps, d.cell_info_age_ms.dropna() / 1000


def hos(d, sess, grp):
    rows = []
    for i in range(1, len(d)):
        r, p = d.iloc[i], d.iloc[i - 1]
        if pd.isna(r.serving_pci) or pd.isna(p.serving_pci):
            continue
        A = (int(p.serving_freq_arfcn), int(p.serving_pci))
        B = (int(r.serving_freq_arfcn), int(r.serving_pci))
        if A == B:
            continue
        now = nb(r.neighbors_json)
        pre = nb(p.neighbors_json)
        rows.append(dict(
            grp=grp, sess=sess, dt=r.datetime, A=A, B=B, same_freq=A[0] == B[0],
            row_gap=(r.timestamp - p.timestamp) / 1000,
            age_ho=r.cell_info_age_ms / 1000,              # 핸드오버 행 셀 정보 나이
            age_prev=p.cell_info_age_ms / 1000,            # 직전 행 셀 정보 나이
            prev_to_ho=(r.timestamp - p.meas_at) / 1000,   # 직전 측정이 핸드오버 행보다 몇 초 전인가
            snap_gap=(r.meas_at - p.meas_at) / 1000,       # 두 스냅숏 측정 시각 차이 = 핸드오버 시점 불확실 폭
            before=p.rsrp_dbm, after=r.rsrp_dbm,
            A_now_nbr=now.get(A, np.nan), B_pre_nbr=pre.get(B, np.nan),
            ho_trig=r.collect_trigger,
        ))
    return rows


def main():
    stats = {}
    allho = []
    for f in sorted(glob.glob(str(ROOT / "trackingcsv" / "new" / "*.csv"))):
        sess = os.path.basename(f).replace("network_log_", "").replace(".csv", "")
        g = group_of(f)
        d = load(f)
        gaps, age = freshness(d)
        s = stats.setdefault(g, dict(gaps=[], age=[], rows=0, rowgap=[], sec=0.0, by_sess={}))
        s["gaps"] += gaps.tolist(); s["age"] += age.tolist(); s["rows"] += len(d)
        s["rowgap"] += (d.timestamp.diff().dropna() / 1000).tolist()
        s["sec"] += (d.timestamp.iloc[-1] - d.timestamp.iloc[0]) / 1000
        if g == "v15":
            s["by_sess"][sess] = dict(rows=len(d), new_info_gap=q(gaps), age=q(age),
                                      age_le1=round(float((age <= 1.05).mean()), 3),
                                      age_le2=round(float((age <= 2.05).mean()), 3))
        allho += hos(d, sess, g)

    e = pd.DataFrame(allho)
    e["looks_drop"] = e.after < e.before
    e["now_margin"] = e.after - (e.A_now_nbr + ROLE)        # 같은 순간: 새 셀 서빙 vs 원래 셀 이웃(+보정)
    e["A_change"] = e.A_now_nbr + ROLE - e.before            # 원래 셀이 직전 스냅숏 이후 변화
    # 역할 차이(같은 셀, 서빙일 때 − 이웃일 때)를 스냅숏 간격 1초 미만에서만
    e["role_A"] = e.before - e.A_now_nbr                     # A: 서빙(직전) − 이웃(지금)
    e["role_B"] = e.after - e.B_pre_nbr                      # B: 서빙(지금) − 이웃(직전)

    out = {}
    for g in ["old", "v14", "v15"]:
        s = stats[g]
        x = e[(e.grp == g)]
        sf = x[x.same_freq]
        dr = sf[sf.looks_drop]
        fast = sf[sf.snap_gap.abs() < 1.05]
        out[g] = dict(
            hours=round(s["sec"] / 3600, 2), rows=s["rows"], row_gap=q(s["rowgap"]),
            new_info_gap=q(s["gaps"]), age=q(s["age"]),
            age_le1=round(float((pd.Series(s["age"]) <= 1.05).mean()), 3),
            n_ho=int(len(x)), n_ho_same=int(len(sf)),
            prev_to_ho=q(sf.prev_to_ho), snap_gap=q(sf.snap_gap),
            snap_gap_le1=round(float((sf.snap_gap.abs() <= 1.05).mean()), 3) if len(sf) else None,
            looks_drop=round(float(sf.looks_drop.mean()), 3) if len(sf) else None,
            drop_size=q(dr.after - dr.before),
            now_new_stronger=round(float((sf.now_margin.dropna() > 0).mean()), 3) if sf.now_margin.notna().any() else None,
            now_margin=q(sf.now_margin), drop_A_change=q(dr.A_change),
            drop_A_vanished=int(dr.A_now_nbr.isna().sum()),
            role_fast_n=int(len(fast)), role_fast=q(pd.concat([fast.role_A, fast.role_B])),
            looks_drop_fast=round(float(fast.looks_drop.mean()), 3) if len(fast) else None,
        )
        if g == "v15":
            out[g]["by_sess"] = s["by_sess"]
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    v = e[e.grp == "v15"]
    pd.set_option("display.width", 250)
    print(v[["sess", "dt", "A", "B", "row_gap", "age_prev", "age_ho", "snap_gap", "before", "after",
             "A_now_nbr", "B_pre_nbr", "now_margin", "ho_trig"]].to_string())


if __name__ == "__main__":
    main()

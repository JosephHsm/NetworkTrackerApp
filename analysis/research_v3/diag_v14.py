"""앱 v1.4 세션(1초 셀 정보 버퍼)만 따로: 핸드오버 직전 1초 버퍼 이웃 목록으로 '떨어져 보임'을 다시 본다.

- 그래프가 잇는 값: 직전 행 서빙(prev_rsrp_dbm) → 핸드오버 행 서빙(rsrp_dbm)
- 직전 1초 버퍼(prev_neighbors_json, 핸드오버 약 1.5초 전): 목표 셀이 이웃으로 찍힌 값
- 핸드오버 행 neighbors_json: 원래 셀이 이웃으로 찍힌 값 (같은 순간)

python -B -X utf8 analysis/research_v3/diag_v14.py
출력: analysis_output/research_v3/c0/diag/v14.json
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis_output" / "research_v3" / "c0" / "diag" / "v14.json"
SESS = ["20261016_173420", "20261016_175448", "20261025_165305"]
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
    v = pd.Series(v).dropna()
    return dict(n=int(len(v)), p25=float(v.quantile(.25)) if len(v) else None,
                med=float(v.median()) if len(v) else None, p75=float(v.quantile(.75)) if len(v) else None)


def main():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "trackingcsv" / "new" / "*.csv"))):
        if not any(s in f for s in SESS):
            continue
        d = pd.read_csv(f, low_memory=False).reset_index(drop=True)
        for i in range(1, len(d)):
            r, p = d.iloc[i], d.iloc[i - 1]
            if r.collect_trigger != "handover" or pd.isna(r.serving_pci) or pd.isna(p.serving_pci):
                continue
            A = (int(p.serving_freq_arfcn), int(p.serving_pci))
            B = (int(r.serving_freq_arfcn), int(r.serving_pci))
            if A == B or A[0] != B[0]:
                continue
            pre = nb(r.prev_neighbors_json)
            now = nb(r.neighbors_json)
            rows.append(dict(
                sess=os.path.basename(f), t=r.timestamp, A=A[1], B=B[1],
                graph_before=r.prev_rsrp_dbm, graph_after=r.rsrp_dbm,
                prev_row_dt=(r.timestamp - p.timestamp) / (1000 if r.timestamp > 1e11 else 1),
                buf_age=r.prev_neighbors_age_ms / 1000 if pd.notna(r.prev_neighbors_age_ms) else np.nan,
                B_before_nbr=pre.get(B, np.nan), A_now_nbr=now.get(A, np.nan),
            ))
    e = pd.DataFrame(rows)
    e["looks_drop"] = e.graph_after < e.graph_before
    fresh = e[e.buf_age <= 2]
    # 직전 1.5초: 목표 셀(이웃 값+보정) vs 원래 셀(직전 행 서빙 값)
    e["pre_margin_corr"] = e.B_before_nbr + ROLE - e.graph_before
    # 같은 순간(핸드오버 행): 새 셀 서빙 vs 원래 셀 이웃(+보정)
    e["now_margin_corr"] = e.graph_after - (e.A_now_nbr + ROLE)
    # 원래 셀이 직전 행 이후 얼마나 떨어졌나
    e["A_change"] = e.A_now_nbr + ROLE - e.graph_before
    # 목표 셀이 1.5초 전(이웃) → 핸드오버 순간(서빙) 사이 차이 = 역할 차이 + 1.5초 변화
    e["B_jump"] = e.graph_after - e.B_before_nbr
    dr = e[e.looks_drop]
    out = dict(
        n=int(len(e)), n_buf_fresh=int(len(fresh)), buf_age=q(e.buf_age), prev_row_dt=q(e.prev_row_dt),
        looks_drop=round(float(e.looks_drop.mean()), 3),
        drop_size=q(dr.graph_after - dr.graph_before),
        B_jump=q(fresh.graph_after - fresh.B_before_nbr),
        now_new_stronger=round(float((e.now_margin_corr.dropna() > 0).mean()), 3),
        now_margin=q(e.now_margin_corr),
        drop_A_change=q(dr.A_change), drop_now_new_stronger=round(float((dr.now_margin_corr.dropna() > 0).mean()), 3),
        drop_A_vanished=int(dr.A_now_nbr.isna().sum()), n_drop=int(len(dr)),
        drop_by_prev_row_dt={str(k): dict(n=int(len(g)), drop=round(float(g.looks_drop.mean()), 2))
                             for k, g in e.groupby(pd.cut(e.prev_row_dt, [0, 2, 4, 6, 99]), observed=True)},
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    # 예시 후보: 떨어져 보였는데 같은 순간엔 새 셀이 센 것, 버퍼 신선
    ex = dr[(dr.buf_age <= 2) & dr.A_now_nbr.notna()].sort_values("now_margin_corr", ascending=False)
    print(ex[["sess", "t", "A", "B", "graph_before", "graph_after", "B_before_nbr", "A_now_nbr", "buf_age", "prev_row_dt"]].head(8).to_string())


if __name__ == "__main__":
    main()

"""미국 공개 데이터(Zenodo 23677824, trip2 2023, AT&T·T-Mobile·Verizon, XCAL 모뎀 로그) 교차검사.

방글라데시 공개 데이터와 같은 질문:
 1) 망 설정(A3 offset·히스테리시스·TTT 등)이 어떤가 (통신사별)
 2) 핸드오버 직전 측정 보고에서 목표 셀 − 서빙 셀 (설정 종류별), 목표가 더 약했던 비율
 3) 같은 셀이 서빙(KPI)일 때와 이웃(측정 보고)일 때 값 차이 = 역할 차이 (앞뒤 1초 안)
 4) 모뎀 값으로 봐도 핸드오버 뒤 RSRP가 떨어져 보이나 (1초 전 vs 1초 뒤 서빙 KPI)

입력: us_load.py가 만든 sub_lte.pkl (pandas pickle, 허용 목록 unpickler로 원본을 연 뒤 다시 저장한 것)
python -B -X utf8 analysis/research_v3/pub_us_analyze.py <sub_lte.pkl>
출력: analysis_output/research_v3/c0/diag/pub_us.json
"""
from __future__ import annotations

import ast
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "analysis_output" / "research_v3" / "c0" / "diag" / "pub_us.json"
K_PCI, K_EF, K_RSRP = "LTE KPI PCell Serving PCI", "LTE KPI PCell Serving EARFCN(DL)", "LTE KPI PCell Serving RSRP[dBm]"


def lit(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (dict, list)):
        return v
    try:
        return ast.literal_eval(str(v))
    except (ValueError, SyntaxError):
        return None


def num(x):
    try:
        return float(str(x).split()[0])
    except (ValueError, TypeError, IndexError):
        return None


def q(v, ps=(10, 25, 50, 75, 90)):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), **{f"p{p}": round(float(np.percentile(v, p)), 2) for p in ps})


def main(path):
    d = pd.read_pickle(path).sort_values(["run", "Timestamp"], kind="stable")
    cfg_rows, ho_rows, role_new, role_old, drop = [], [], [], [], []
    for run, g in d.groupby("run", sort=False):
        op = g.Operator.dropna().iloc[0] if g.Operator.notna().any() else "?"
        mid_cfg = {}                                  # meas_id -> 설정
        last_mr = None
        kpi = g[[K_PCI, K_EF, K_RSRP, "Timestamp"]].dropna(subset=[K_PCI, K_RSRP])
        kt, kp, ke, kr = (kpi.Timestamp.to_numpy(), kpi[K_PCI].to_numpy(), kpi[K_EF].to_numpy(), kpi[K_RSRP].to_numpy())
        mrs = []                                      # (t, serving pci, serving rsrp, {pci: rsrp}, meas_id)
        for rec in g.to_dict("records"):
            t = rec["Timestamp"]
            for col, ev in (("Event A3_LTE", "A3"), ("Event A4_LTE", "A4"), ("Event A5_LTE", "A5"), ("Event A2_LTE", "A2")):
                c = lit(rec.get(col))
                if isinstance(c, dict):
                    c = [c]
                if isinstance(c, list):
                    for x in c:
                        if not isinstance(x, dict):
                            continue
                        conf = dict(event=ev, offset=num(x.get("offset_dbm")), hys=num(x.get("hysteresis_dbm")),
                                    ttt=x.get("time_to_trigger"), th1=x.get("threshold_1"), th2=x.get("threshold_2"))
                        ids = x.get("meas_id") or []
                        for m in (ids if isinstance(ids, list) else [ids]):
                            try:
                                mid_cfg[int(m)] = conf
                            except (TypeError, ValueError):
                                pass
                        cfg_rows.append(dict(op=op, **conf))
            mr = lit(rec.get("MeasurementReport_LTE"))
            if isinstance(mr, dict) and mr.get("serving_cell_info"):
                sv = mr["serving_cell_info"]
                nb = {int(n[0]): n[1] for n in (mr.get("neighbor_cell_info") or []) if n and n[1] is not None}
                last_mr = (t, int(sv[0]), sv[1], nb, mr.get("meas_id"))
                mrs.append(last_mr)
            ho = lit(rec.get("Handover_LTE"))
            if isinstance(ho, list) and len(ho) >= 2:
                i0 = np.searchsorted(kt, t) - 1           # 직전 KPI
                i1 = np.searchsorted(kt, t + 0.05)        # 직후 KPI (명령 뒤)
                if i0 < 0 or i1 >= len(kt):
                    continue
                src_pci, src_ef = int(kp[i0]), ke[i0]
                # 핸드오버 뒤 서빙이 실제로 바뀐 첫 KPI
                j = i1
                while j < len(kt) and kt[j] - t <= 3 and int(kp[j]) == src_pci:
                    j += 1
                if j >= len(kt) or kt[j] - t > 3:
                    continue
                dst_pci, dst_ef = int(kp[j]), ke[j]
                intra = src_ef == dst_ef
                rec_ho = dict(op=op, intra=bool(intra), src=src_pci, dst=dst_pci, t=t)
                if last_mr and t - last_mr[0] <= 1.0 and last_mr[1] == src_pci:
                    cf = mid_cfg.get(int(last_mr[4])) if last_mr[4] is not None else None
                    rec_ho.update(event=(cf or {}).get("event", "?"), offset=(cf or {}).get("offset"), hys=(cf or {}).get("hys"),
                                  ttt=(cf or {}).get("ttt"), mr_dt=t - last_mr[0],
                                  margin=(last_mr[3][dst_pci] - last_mr[2]) if dst_pci in last_mr[3] else None, serv=last_mr[2])
                    # 역할 차이(새 셀): 직후 KPI 서빙 값 − 직전 측정 보고의 이웃 값 (1초 안)
                    if intra and dst_pci in last_mr[3] and kt[j] - last_mr[0] <= 1.0:
                        role_new.append(kr[j] - last_mr[3][dst_pci])
                ho_rows.append(rec_ho)
                # 원래 셀: 직전 KPI 서빙 값 vs 핸드오버 뒤 첫 측정 보고의 이웃 값 (1초 안)
                # 떨어져 보이나: 1초 전 서빙 KPI vs 1초 뒤 서빙 KPI
                b = np.searchsorted(kt, t - 1.0) - 1
                a = np.searchsorted(kt, kt[j] + 1.0)
                if intra and b >= 0 and a < len(kt) and int(kp[b]) == src_pci and int(kp[a]) == dst_pci:
                    drop.append(dict(op=op, before=kr[b], after=kr[a]))
        # 원래 셀 역할 차이: HO 뒤 1초 안 측정 보고에서 원래 셀 이웃 값
        H = [h for h in ho_rows if h["op"] == op and h.get("intra")]
        mt = np.array([m[0] for m in mrs])
        for h in H:
            if "role_old_done" in h:
                continue
            h["role_old_done"] = True
            k = np.searchsorted(mt, h["t"])
            i0 = np.searchsorted(kt, h["t"]) - 1
            while k < len(mrs) and mrs[k][0] - h["t"] <= 1.0:
                if mrs[k][1] == h["dst"] and h["src"] in mrs[k][3] and i0 >= 0 and h["t"] - kt[i0] <= 1.0:
                    role_old.append(kr[i0] - mrs[k][3][h["src"]])
                    break
                k += 1
    H = pd.DataFrame(ho_rows)
    C = pd.DataFrame(cfg_rows)
    out = dict(n_runs=int(d.run.nunique()), n_ho=int(len(H)))
    out["config"] = {}
    for op, g in C.groupby("op"):
        cnt = collections.Counter(f"{r.event} offset {r.offset} / hys {r.hys} / TTT {r.ttt}" for r in g.itertuples() if r.event in ("A3", "A4", "A5"))
        out["config"][op] = dict(cnt.most_common(6))
    W = H[H.margin.notna()] if "margin" in H else H.iloc[0:0]
    out["ho_margin"] = {}
    for (op, intra, ev), g in W.groupby(["op", "intra", "event"]):
        if len(g) < 10:
            continue
        out["ho_margin"][f"{op} {'같은 주파수' if intra else '다른 주파수'} {ev}"] = dict(
            n=int(len(g)), med=float(g.margin.median()), weaker=round(float((g.margin < 0).mean()), 3),
            weaker3=round(float((g.margin <= -3).mean()), 3), offset=g.offset.mode().tolist()[:1], hys=g.hys.mode().tolist()[:1])
    wi = W[W.intra]
    out["intra_all"] = dict(margin=q(wi.margin), weaker=round(float((wi.margin < 0).mean()), 3) if len(wi) else None,
                            weaker3=round(float((wi.margin <= -3).mean()), 3) if len(wi) else None)
    # 약한 셀 이동이 같은 셀 쌍에서 되풀이되나
    if len(wi):
        wi = wi.assign(pair=wi.op + ":" + wi.src.astype(str) + ">" + wi.dst.astype(str), weak=wi.margin <= -3)
        again = [wi[(wi.pair == r.pair) & (wi.index != r.Index)].weak.mean() for r in wi[wi.weak].itertuples()
                 if ((wi.pair == r.pair) & (wi.index != r.Index)).any()]
        out["intra_weak_pairs"] = dict(n_weak=int(wi.weak.sum()), same_pair_weak_again=round(float(np.mean(again)), 3) if again else None,
                                       base=round(float(wi.weak.mean()), 3), n_repeat=len(again))
    out["role_new"] = q(role_new)
    out["role_old"] = q(role_old)
    rn, ro = np.array(role_new), np.array(role_old)
    out["role_mean"] = dict(new=round(float(rn.mean()), 2) if len(rn) else None, old=round(float(ro.mean()), 2) if len(ro) else None)
    D = pd.DataFrame(drop)
    if len(D):
        out["looks_drop"] = dict(n=int(len(D)), share=round(float((D.after < D.before).mean()), 3),
                                 by_op={op: round(float((g.after < g.before).mean()), 3) for op, g in D.groupby("op")},
                                 diff=q(D.after - D.before))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])

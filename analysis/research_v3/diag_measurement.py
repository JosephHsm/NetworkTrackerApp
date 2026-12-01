"""교수님 피드백 2·3·4: 측정값 불일치·샘플링 누락·A3 기준·핸드오버 유형 분류 (보정 없는 원래 값으로).

python -B analysis/research_v3/diag_measurement.py
출력: analysis_output/research_v3/c0/diag/measurement.json, ho_events.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["RV3_CORR"] = "0"          # 이웃 값 보정 없이 원래 값
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C

PP = C.PP_S
CORR = 3.0          # 3차 연구에서 쓰는 보정값 (분류용)
FRESH_S = 2.0       # HO 직전 셀 정보가 HO 시점 기준 이 안이면 '판독 가능'


def q(v, p=(25, 50, 75)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return dict(n=int(len(v)), **{f"p{x}": round(float(np.percentile(v, x)), 2) for x in p}, mean=round(float(v.mean()), 2)) if len(v) else dict(n=0)


def ho_events(ss):
    ev = []
    for s in ss:
        R = s.rows
        for i in range(1, len(R)):
            a, b = R[i - 1], R[i]
            if a.sk == b.sk:
                continue
            A, B = a.sk, b.sk
            same = A[0] == B[0]
            snap_pre = a.t - a.age          # 직전 행 셀 정보가 측정된 시각
            snap_post = b.t - b.age
            e = dict(sess=s.name, act=s.act, row=i, t=b.t, src=A, dst=B, same=same,
                     gap=b.t - a.t, pre_stale=b.t - snap_pre, post_age=b.age, snap_gap=snap_post - snap_pre,
                     src_pre=a.m[A][0], dst_post=b.m[B][0],
                     dst_pre=a.m[B][0] if B in a.m else np.nan, src_post=b.m[A][0] if A in b.m else np.nan,
                     speed=a.speed)
            e["m_pre"] = e["dst_pre"] - e["src_pre"]          # 직전: 목표(이웃) − 원래(서빙)
            e["m_post"] = e["dst_post"] - e["src_post"]       # 직후: 새(서빙) − 원래(이웃)
            e["d_new"] = e["dst_post"] - e["dst_pre"]
            e["d_old"] = e["src_post"] - e["src_pre"]
            ev.append(e)
    df = pd.DataFrame(ev)
    # 핑퐁: 30초 안에 직전 셀로 되돌아오는 HO (가는 쪽·오는 쪽 둘 다 표시)
    df["pp_back"] = False
    df["pp_out"] = False
    for sname, g in df.groupby("sess"):
        idx = list(g.index)
        for x, y in zip(idx, idx[1:]):
            if df.at[y, "dst"] == df.at[x, "src"] and df.at[y, "t"] - df.at[x, "t"] < PP:
                df.at[y, "pp_back"] = True
                df.at[x, "pp_out"] = True
    return df


def classify(e):
    if not e["same"]:
        return "6 주파수 간"
    if e["pre_stale"] > FRESH_S:
        return "5 판독 어려움: 직전 값 오래됨"
    if not np.isfinite(e["dst_pre"]):
        return "5 판독 어려움: 목표가 직전 이웃 목록에 없음"
    if e["pp_out"] or e["pp_back"]:
        return "4 핑퐁"
    mc = e["m_pre"] + CORR
    if mc >= 3:
        return "1 쉬움: 목표가 분명히 셈"
    if mc > -3:
        return "2 비슷한 세기"
    return "3 약한 셀로 이동"


def classify_post(e):
    """HO 직후 행(이벤트로 바로 찍혀 셀 정보가 비교적 신선)으로 본 유형: 새 서빙 − (원래 셀 이웃값 + 보정)"""
    if not e["same"]:
        return "주파수 간"
    if e["pp_out"] or e["pp_back"]:
        return "핑퐁"
    if not np.isfinite(e["src_post"]):
        return "원래 셀 사라짐"
    mc = e["m_post"] - CORR
    if mc >= 3:
        return "새 셀이 분명히 셈"
    if mc > -3:
        return "비슷한 세기"
    return "새 셀이 약함"


def main():
    ss = C.load_sessions()
    out = {}
    df = ho_events(ss)
    df["cls"] = df.apply(classify, axis=1)
    df["cls_post"] = df.apply(classify_post, axis=1)
    df["weak_src"] = df["src_pre"] <= C.WEAK
    sm = df[df.same]

    # ── 2. 역할 차이 (공개 데이터와 같은 정의) ──
    both = sm[np.isfinite(sm.m_pre) & np.isfinite(sm.m_post)].copy()
    both["fresh"] = pd.cut(np.maximum(both.pre_stale - both.gap, both.post_age), [-1, 1, 3, 1e9], labels=["<1s", "1-3s", "3s+"])
    role = {}
    for lab, g in [("all", both)] + [(str(k), g) for k, g in both.groupby("fresh", observed=True)]:
        role[lab] = dict(m_pre=q(g.m_pre), m_post=q(g.m_post), d_new=q(g.d_new), d_old=q(g.d_old),
                         role=q((g.d_new - g.d_old) / 2), target_weaker_share=round(float(np.mean(g.m_pre < 0)), 3))
    out["role_effect"] = role
    # 대조군: HO 없는 인접 행 (같은 간격대)
    cs, cn = [], []
    for s in ss:
        R = s.rows
        for a, b in zip(R, R[1:]):
            if a.sk != b.sk or b.t - a.t > 6:
                continue
            cs.append(b.m[b.sk][0] - a.m[a.sk][0])
            for k in set(a.m) & set(b.m):
                if k != a.sk and k[0] == a.sk[0]:
                    cn.append(b.m[k][0] - a.m[k][0])
    out["control"] = dict(serv_serv=q(cs), nbr_nbr=q(cn))

    # 약한 셀로 HO하는 현상: 원래 값 vs +3 보정, 신선도별
    w = sm[np.isfinite(sm.m_pre)].copy()
    w["stale_bin"] = pd.cut(w.pre_stale, [-1, 1, 2, 5, 1e9], labels=["<1s", "1-2s", "2-5s", "5s+"])
    out["weaker_target"] = {str(k): dict(n=int(len(g)), raw_weaker=round(float(np.mean(g.m_pre < 0)), 3),
                                         corr_weaker=round(float(np.mean(g.m_pre + CORR < 0)), 3),
                                         raw_med=float(np.median(g.m_pre)))
                            for k, g in w.groupby("stale_bin", observed=True)}
    out["target_missing_share"] = round(float(np.mean(~np.isfinite(sm.m_pre))), 3)

    # ── 2-4. 샘플링: 행 간격, HO 직전 셀 정보의 묵은 정도, HO 직전 신호 변화 속도 ──
    gaps = np.concatenate([np.diff(s.t) for s in ss])
    ages = np.array([r.age for s in ss for r in s.rows])
    out["sampling"] = dict(row_gap=q(gaps, (10, 50, 90)), cell_info_age=q(ages, (10, 50, 90)),
                           age_lt1_share=round(float(np.mean(ages < 1)), 3),
                           ho_pre_stale=q(sm.pre_stale, (10, 25, 50, 75, 90)),
                           ho_pre_stale_le1=round(float(np.mean(sm.pre_stale <= 1)), 3),
                           ho_pre_stale_gt5=round(float(np.mean(sm.pre_stale > 5)), 3))
    # HO 직전 15초 안의 (목표 − 서빙) 차이가 초당 얼마나 변하나: 서로 다른 셀 정보 스냅숏 두 개 사이
    slopes = []
    for _, e in sm.iterrows():
        s = next(x for x in ss if x.name == e.sess)
        i = int(e.row)
        pts = []
        for j in range(i - 1, -1, -1):
            r = s.rows[j]
            if e.t - r.t > 15:
                break
            if r.sk == e.src and e.dst in r.m:
                pts.append((r.t - r.age, r.m[e.dst][0] - r.m[e.src][0]))
        pts = sorted(set(pts))
        if len(pts) >= 2 and pts[-1][0] - pts[0][0] >= 2:
            x, y = np.array(pts).T
            slopes.append(np.polyfit(x, y, 1)[0])
    slopes = np.array(slopes)
    out["margin_slope_db_per_s"] = q(slopes, (25, 50, 75))
    out["margin_slope_abs_med"] = round(float(np.median(np.abs(slopes))), 2)
    med_stale = float(np.median(sm.pre_stale))
    out["stale_error_est_db"] = round(float(np.median(np.abs(slopes)) * med_stale), 1)

    # ── 3. 망이 실제로 옮긴 기준 (신선한 HO만, 보정 전/후) ──
    fr = sm[(sm.pre_stale <= 1.0) & np.isfinite(sm.m_pre)]
    out["a3_implied"] = dict(n=int(len(fr)), raw=q(fr.m_pre, (10, 25, 50, 75, 90)),
                             corr3=q(fr.m_pre + CORR, (10, 25, 50, 75, 90)))

    # ── 4. 유형 분류 ──
    cnt = df.cls.value_counts().sort_index()
    out["classes"] = {k: dict(n=int(v), share=round(float(v / len(df)), 3),
                              weak_src=round(float(df[df.cls == k].weak_src.mean()), 3),
                              by_act={a: int(x) for a, x in df[df.cls == k].act.value_counts().items()})
                      for k, v in cnt.items()}
    out["classes_post"] = {k: dict(n=int(v), share=round(float(v / len(df)), 3)) for k, v in df.cls_post.value_counts().items()}
    out["post_age"] = q(df[df.same].post_age, (25, 50, 75, 90))
    out["n_ho"] = int(len(df))
    out["n_same"] = int(len(sm))
    out["pp_share"] = round(float(np.mean(df.pp_out | df.pp_back)), 3)
    # 대표 사례: 유형마다 m_pre가 유형 중앙값에 가장 가까운 건 3개
    ex = {}
    for k, g in df.groupby("cls"):
        g = g.copy()
        med = g.m_pre.median() if g.m_pre.notna().any() else 0
        g["d"] = (g.m_pre - med).abs().fillna(99) + (g.pre_stale > 3) * 5
        ex[k] = [dict(sess=r.sess, row=int(r.row) + 2, src=list(r.src), dst=list(r.dst),   # row: CSV 줄 번호(머리줄 1)
                      m_pre=None if not np.isfinite(r.m_pre) else float(r.m_pre), pre_stale=round(float(r.pre_stale), 1),
                      src_pre=float(r.src_pre), dst_post=float(r.dst_post))
                 for r in g.nsmallest(3, "d").itertuples()]
    out["examples"] = ex
    od = C.OUT / "diag"
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / "ho_events.csv", index=False, encoding="utf-8-sig")
    C.dump(od / "measurement.json", out)
    import json
    print(json.dumps(out, ensure_ascii=False, indent=1, default=C._default))


if __name__ == "__main__":
    main()

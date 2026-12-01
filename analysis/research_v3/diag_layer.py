"""교수님 피드백 2·3 다시: (2) 모뎀(물리 계층) 값과 앱(OS API) 값 차이의 성격, (3) 망 설정(히스테리시스 등)으로 설명되나.
보정 없는 원래 값. diag_measurement.py의 ho_events.csv를 쓴다.

python -B analysis/research_v3/diag_layer.py
출력: analysis_output/research_v3/c0/diag/layer.json
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["RV3_CORR"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C
from diag_measurement import q

ROLE = 2.0   # 앞뒤 측정 1초 미만에서 잰 역할 차이


def boot_med(v, n=2000):
    v = np.asarray(v, float)
    b = [np.median(np.random.default_rng(i).choice(v, len(v))) for i in range(n)]
    return [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]


def main():
    ss = C.load_sessions()
    ev = pd.read_csv(C.OUT / "diag" / "ho_events.csv")
    out = {}
    s = ev[ev.same & ev.m_pre.notna() & ev.m_post.notna()].copy()
    near = s[s.snap_gap < 1.5].copy()
    near["role"] = (near.d_new - near.d_old) / 2
    near["band"] = near.src.map(lambda x: C.band_of(int(x.strip("()").split(",")[0])))
    near["lvl"] = pd.cut(near.src_pre, [-200, -100, -90, -80, 0], labels=["≤−100", "−100~−90", "−90~−80", ">−80"])

    # (2-a) 차이가 일정한 값인지 (대역·세기·이동수단별)
    out["role_by"] = {
        "all": dict(n=int(len(near)), med=float(near.role.median()), ci=boot_med(near.role)),
        "band": {str(b): dict(n=int(len(g)), med=float(g.role.median())) for b, g in near.groupby("band") if len(g) >= 8},
        "level": {str(b): dict(n=int(len(g)), med=float(g.role.median())) for b, g in near.groupby("lvl", observed=True) if len(g) >= 8},
        "act": {a: dict(n=int(len(g)), med=float(g.role.median())) for a, g in near.groupby("act") if len(g) >= 8},
        "new_side_med": float(near.d_new.median()), "old_side_med": float(near.d_old.median()),
    }
    # (2-b) RSRQ도 같은 차이가 있나 (같은 HO 쌍에서)
    rq = []
    for e in near.itertuples():
        S_ = next(x for x in ss if x.name == e.sess)
        a, b = S_.rows[int(e.row) - 1], S_.rows[int(e.row)]
        A = tuple(int(v) for v in e.src.strip("()").split(","))
        B = tuple(int(v) for v in e.dst.strip("()").split(","))
        if B in a.m and A in b.m:
            rq.append(((b.m[B][1] - a.m[B][1]) - (b.m[A][1] - a.m[A][1])) / 2)
    rq = np.array([x for x in rq if np.isfinite(x)])
    out["rsrq_role"] = dict(n=int(len(rq)), med=float(np.median(rq)) if len(rq) else None, ci=boot_med(rq) if len(rq) else None)

    # (2-c) 갱신 빈도: 서로 다른 시각에 측정된 신선한 스냅숏 두 개 사이에 값이 그대로인 비율 (서빙 vs 같은 주파수 이웃)
    same_s, same_n, ds, dn = [], [], [], []
    for S_ in ss:
        R = S_.rows
        for a, b in zip(R, R[1:]):
            if a.sk != b.sk or a.age > 1 or b.age > 1:
                continue
            g = (b.t - b.age) - (a.t - a.age)
            if not 0.5 <= g <= 3:
                continue
            same_s.append(b.m[b.sk][0] == a.m[a.sk][0])
            ds.append(abs(b.m[b.sk][0] - a.m[a.sk][0]))
            for k in set(a.m) & set(b.m):
                if k != a.sk and k[0] == a.sk[0]:
                    same_n.append(b.m[k][0] == a.m[k][0])
                    dn.append(abs(b.m[k][0] - a.m[k][0]))
    out["update"] = dict(n_serv=len(same_s), serv_unchanged=round(float(np.mean(same_s)), 3), serv_absdiff_med=float(np.median(ds)),
                         n_nbr=len(same_n), nbr_unchanged=round(float(np.mean(same_n)), 3), nbr_absdiff_med=float(np.median(dn)))

    # (3) 망 쪽 설정으로 설명되나: 같은 순간 비교(직후 행) 기준 약한 셀 HO가 특정 셀 쌍에 몰리나
    post = ev[ev.same & ev.src_post.notna() & (ev.post_age < 1)].copy()
    post["m_true"] = post.dst_post - (post.src_post + ROLE)       # 같은 순간, 역할 차이 보정
    post["weak"] = post.m_true <= -3
    post["pair"] = post.src + ">" + post.dst
    out["post_margin"] = dict(n=int(len(post)), dist=q(post.m_true, (10, 25, 50, 75, 90)),
                              weak3=round(float(post.weak.mean()), 3), stronger=round(float((post.m_true > 0).mean()), 3))
    pr = post.groupby("pair").agg(n=("weak", "size"), w=("weak", "sum"))
    rep = pr[pr.n >= 3]
    # 약한 HO가 우연히 흩어져 있다면 기대되는 '같은 쌍에서 또 약함' 비율 vs 실제
    base = post.weak.mean()
    wk = post[post.weak]
    again = []
    for e in wk.itertuples():
        others = post[(post.pair == e.pair) & (post.index != e.Index)]
        if len(others):
            again.append(others.weak.mean())
    out["weak_pairs"] = dict(n_weak=int(post.weak.sum()), pairs_ge3=int(len(rep)),
                             pairs_mostly_weak=int(((rep.w / rep.n) >= 0.5).sum()),
                             same_pair_weak_again=round(float(np.mean(again)), 3) if again else None,
                             base_rate=round(float(base), 3), n_with_repeat=len(again),
                             top=[dict(pair=p, n=int(r.n), weak=int(r.w)) for p, r in rep.sort_values("w", ascending=False).head(6).iterrows()])
    # 약한 HO 때 서빙 세기 (약전계면 절대 기준 HO일 가능성)
    out["weak_src_level"] = dict(weak=q(wk.src_post + ROLE, (25, 50, 75)), other=q(post[~post.weak].src_post + ROLE, (25, 50, 75)))
    C.dump(C.OUT / "diag" / "layer.json", out)
    import json
    print(json.dumps(out, ensure_ascii=False, indent=1, default=C._default))


if __name__ == "__main__":
    main()

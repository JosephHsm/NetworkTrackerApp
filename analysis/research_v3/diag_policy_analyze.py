"""diag_policy_runs.py 결과 분석: 모델이 상황을 어떻게 나누나 / 유형·이동수단별로 결과가 어떤가 / 따로 학습하면?

python -B analysis/research_v3/diag_policy_analyze.py
출력: analysis_output/research_v3/c3/diag/policy_analysis.json
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C
import env as E

RUNS = C.OUT / "diag" / "runs"
HO_EV = C.BASE_OUT / "c0" / "diag" / "ho_events.csv"
WIN = 10.0     # 실제 망 HO ±10초 안에 모델도 같은 셀로 갔으면 '따라감'


def load(name):
    out = {}
    for k in range(C.N_FOLDS):
        p = RUNS / f"{name}_k{k}.pkl"
        if p.exists():
            out[k] = pickle.load(open(p, "rb"))
    return out


def summ(res, which="T", acts=None, act_of=None):
    Ts = [r[which] for n, r in res.items() if acts is None or act_of[n] in acts]
    Bs = [r["Tnet"] for n, r in res.items() if acts is None or act_of[n] in acts]
    if not Ts:
        return None
    T, B = E.total(Ts), E.total(Bs)
    v = E.versus(T, B)
    return dict(ho_net=B["ho"], pp_net=B["pp"], ho=T["ho"], pp=T["pp"], forced=T["forced"],
                ho_red=round(v["ho_red"], 3), pp_red=round(v["pp_red"], 3),
                weak=round(v["weak_delta_pp"], 3), loss=round(v["rsrp_loss"], 3), util=round(E.utility(T, B), 3))


def main():
    ss = {s.name: s for s in C.load_sessions()}
    act_of = {n: s.act for n, s in ss.items()}
    joint = load("joint")
    out = {}
    allres = {n: r for k in joint for n, r in joint[k]["res"].items()}
    out["joint_total"] = summ(allres)
    out["a3_total"] = summ(allres, "Ta3")
    out["joint_by_act"] = {a: summ(allres, acts={a}, act_of=act_of) for a in ("car", "subway", "walking", "home")}

    # ── 따로 학습 vs 함께 학습 (같은 시험 세션에서) ──
    sep = {}
    for a in ("car", "subway", "walking"):
        rs = load(f"sep_{a}")
        sres = {n: r for k in rs for n, r in rs[k]["res"].items()}
        jres = {n: allres[n] for n in sres}
        sep[a] = dict(sep=summ(sres), joint_same_sessions=summ(jres), folds=sorted(rs),
                      val_is_train=[k for k in rs if rs[k].get("val_is_train")])
    out["separate_vs_joint"] = sep

    # ── 유형별: 실제 망 HO마다 모델이 따라갔나 / 생략했나, 생략 뒤 30초 신호 손해 ──
    ev = pd.read_csv(HO_EV)
    rows = []
    for n, r in allres.items():
        tr = r["trace"]
        t = np.array([x[0] for x in tr])
        e_s = ev[ev.sess == n]
        for e in e_s.itertuples():
            dst = tuple(int(v) for v in e.dst.strip("()[]").split(","))
            lo, hi = np.searchsorted(t, e.t - WIN), np.searchsorted(t, e.t + WIN, side="right")
            kinds = [x[5] for x in tr[lo:hi] if x[5] is not None and tuple(x[1]) == dst]
            followed = len(kinds) > 0
            j0, j1 = np.searchsorted(t, e.t), np.searchsorted(t, e.t + 30)
            loss = [x[4] - x[3] for x in tr[j0:j1] if x[3] is not None]
            rows.append(dict(sess=n, act=e.act, cls=e.cls, cls_post=e.cls_post, followed=followed,
                             how=kinds[0] if kinds else "skip", loss30=np.mean(loss) if loss else np.nan))
    d = pd.DataFrame(rows)
    by = {}
    for c, g in d.groupby("cls"):
        by[c] = dict(n=int(len(g)), followed=round(float(g.followed.mean()), 3),
                     skipped=round(float(1 - g.followed.mean()), 3),
                     how=dict(collections.Counter(g.how)),
                     loss30_med=round(float(np.nanmedian(g.loss30)), 2) if g.loss30.notna().any() else None,
                     loss30_mean=round(float(np.nanmean(g.loss30)), 2) if g.loss30.notna().any() else None)
    out["by_class"] = by
    out["by_class_post"] = {c: dict(n=int(len(g)), followed=round(float(g.followed.mean()), 3), how=dict(collections.Counter(g.how)),
                                    loss30_mean=round(float(np.nanmean(g.loss30)), 2) if g.loss30.notna().any() else None)
                            for c, g in d.groupby("cls_post")}
    out["by_act_follow"] = {a: round(float(g.followed.mean()), 3) for a, g in d.groupby("act")}

    # ── 모델이 상황을 어떻게 나누나: 결정 기록에 얕은 결정나무를 맞춰 규칙으로 읽기 ──
    dec = pd.DataFrame([dict(margin=x["margin"], cur_rsrp=x["cur_rsrp"], cur_rsrq=x["cur_rsrq"], dwell=x["dwell"],
                             ho30=x["ho30"], recent=int(x["recent_b"]), speed=x["speed"], age=x["age"],
                             act=x["act_name"], a=x["a"], qgap=x["q"][1] - x["q"][0])
                        for k in joint for x in joint[k]["decisions"] if x["mask"][1]])
    dec["speed"] = dec.speed.fillna(-1)
    dec["cur_rsrq"] = dec.cur_rsrq.fillna(-99)
    for a in ("car", "subway", "walking", "home"):
        dec[f"is_{a}"] = (dec.act == a).astype(int)
    feats = ["margin", "cur_rsrp", "cur_rsrq", "dwell", "ho30", "recent", "speed", "age", "is_car", "is_subway", "is_walking"]
    from sklearn.tree import DecisionTreeClassifier, export_text
    tree = {}
    for depth in (2, 3, 4):
        m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=30, random_state=0).fit(dec[feats], dec.a)
        tree[depth] = dict(fidelity=round(float(m.score(dec[feats], dec.a)), 3), text=export_text(m, feature_names=feats, show_weights=True))
    out["decisions_n"] = int(len(dec))
    out["move_rate"] = round(float(dec.a.mean()), 3)
    out["tree"] = tree
    imp = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=0).fit(dec[feats], dec.a).feature_importances_
    out["tree_importance"] = {f: round(float(v), 3) for f, v in sorted(zip(feats, imp), key=lambda x: -x[1]) if v > 0}
    # 이웃 − 지금 셀 차이 구간 × 최근 떠난 셀 여부별 '옮김' 비율
    dec["mbin"] = pd.cut(dec.margin, [-99, 3, 5, 7, 10, 15, 99], right=False)
    out["move_by_margin"] = {f"{iv.left:g}~{iv.right:g}": dict(n=int(len(g)), move=round(float(g.a.mean()), 3),
                                                            recent_move=round(float(g[g.recent == 1].a.mean()), 3) if (g.recent == 1).any() else None,
                                                            other_move=round(float(g[g.recent == 0].a.mean()), 3) if (g.recent == 0).any() else None)
                             for iv, g in dec.groupby("mbin", observed=True)}
    dec["dbin"] = pd.cut(dec.dwell, [0, 5, 10, 20, 40, 1e9], right=False)
    out["move_by_dwell"] = {f"{iv.left:g}~{iv.right:g}s": dict(n=int(len(g)), move=round(float(g.a.mean()), 3))
                            for iv, g in dec.groupby("dbin", observed=True)}
    out["move_by_act"] = {a: dict(n=int(len(g)), move=round(float(g.a.mean()), 3)) for a, g in dec.groupby("act")}
    C.dump(C.OUT / "diag" / "policy_analysis.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "tree"}, ensure_ascii=False, indent=1, default=C._default))
    for dp in (2, 3):
        print(f"--- 결정나무 깊이 {dp} (모델 결정 재현률 {tree[dp]['fidelity']:.1%})")
        print(tree[dp]["text"])


if __name__ == "__main__":
    main()

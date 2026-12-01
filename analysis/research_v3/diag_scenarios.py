"""교수님 피드백 1: 대표 장면을 따라가며 모델(DQN, 구성 A)이 왜 그렇게 판단했는지.
diag_policy_runs.py(joint) 결과 + diag_measurement.py 유형(cls_post)을 쓴다.

- 장면 고르기: 유형(핑퐁/새 셀이 분명히 셈/비슷한 세기/새 셀이 약함) × 모델 결과(따라감/생략)마다
  모델 결정이 2번 이상 있었던 실제 망 HO 중 30초 신호 손해가 그 묶음 중앙값에 가장 가까운 것 1건.
- 이유: 결정마다 입력을 묶음별로 '보통 값'(전체 결정의 중앙값)으로 바꿨을 때 (옮김 점수 − 머묾 점수)가
  얼마나 바뀌는지. 크게 바뀌는 입력이 그 결정을 이끈 입력.

python -B analysis/research_v3/diag_scenarios.py
출력: analysis_output/research_v3/c3/diag/scenarios.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C
import policy as PO

RUNS = C.OUT / "diag" / "runs"
HO_EV = C.BASE_OUT / "c0" / "diag" / "ho_events.csv"
GROUPS = {   # obs_vector 순서 (policy.obs_vector)
    "이웃−지금 셀 차이": [5],
    "지금 셀 RSRP": [0],
    "지금 셀 RSRQ": [1],
    "지금 셀 SINR": [2, 3, 4],
    "후보 RSRQ": [6],
    "같은 주파수 이웃 수": [7],
    "지금 대역": [8, 9, 10],
    "다른 대역 이웃": list(range(11, 23)),
    "지금 셀에 머문 시간": [23],
    "최근 30초 HO 수": [24],
    "후보가 최근 떠난 셀인지": [25, 26],
    "셀 정보 묵은 정도": [27],
    "이동수단": [28, 29, 30, 31],
    "속도": [32, 33],
}
CLASSES = ("핑퐁", "새 셀이 분명히 셈", "비슷한 세기", "새 셀이 약함")


def net_of(run):
    torch = PO._torch()
    st = run["state"]
    n_in = st["body.0.weight"].shape[1]
    net = PO.build_net(n_in, 2, run["hp"]["hidden"])
    net.load_state_dict(st)
    net.eval()

    def q(X):
        with torch.no_grad():
            return net(torch.tensor(np.asarray(X, np.float32))).numpy()
    return q


def main():
    ev = pd.read_csv(HO_EV)
    runs = {k: pickle.load(open(RUNS / f"joint_k{k}.pkl", "rb")) for k in range(C.N_FOLDS)}
    allobs = np.stack([d["obs"] for r in runs.values() for d in r["decisions"] if d["mask"][1]])
    ref = np.median(allobs, 0)
    # 결정마다 이유 계산
    for k, r in runs.items():
        q = net_of(r)
        D = [d for d in r["decisions"]]
        X = np.stack([d["obs"] for d in D])
        base = q(X)
        gap0 = base[:, 1] - base[:, 0]
        for d, g in zip(D, gap0):
            d["gap"] = float(g)
        for name, idx in GROUPS.items():
            Xp = X.copy()
            Xp[:, idx] = ref[idx]
            qp = q(Xp)
            gp = qp[:, 1] - qp[:, 0]
            for d, a, b in zip(D, gap0, gp):
                d.setdefault("why", {})[name] = float(a - b)    # +: 이 입력 때문에 옮기는 쪽으로
    # 전체 결정 기준 입력별 영향 크기
    whys = pd.DataFrame([d["why"] for r in runs.values() for d in r["decisions"] if d["mask"][1]])
    out = {"global_importance": whys.abs().mean().sort_values(ascending=False).round(3).to_dict()}

    # 장면 후보
    rows = []
    for k, r in runs.items():
        decs = pd.DataFrame([dict(sess=d["sess"], t=d["t"], i=d["i"]) for d in r["decisions"]])
        for n, res in r["res"].items():
            tr = res["trace"]
            t = np.array([x[0] for x in tr])
            for e in ev[(ev.sess == n) & ev.cls_post.isin(CLASSES)].itertuples():
                dst = tuple(int(v) for v in e.dst.strip("()[]").split(","))
                lo, hi = np.searchsorted(t, e.t - 10), np.searchsorted(t, e.t + 10, side="right")
                kinds = [x[5] for x in tr[lo:hi] if x[5] is not None and tuple(x[1]) == dst]
                j0, j1 = np.searchsorted(t, e.t), np.searchsorted(t, e.t + 30)
                loss = [x[4] - x[3] for x in tr[j0:j1] if x[3] is not None]
                nd = int(((decs.sess == n) & (decs.t >= e.t - 5) & (decs.t <= e.t + 30)).sum()) if len(decs) else 0
                rows.append(dict(k=k, sess=n, t=e.t, cls=e.cls_post, src=e.src, dst=e.dst, out="따라감" if kinds else "생략",
                                 how=kinds[0] if kinds else "skip", loss30=np.mean(loss) if loss else np.nan, nd=nd))
    cand = pd.DataFrame(rows)
    out["outcome_table"] = {c: {o: int(len(g2)) for o, g2 in g.groupby("out")} for c, g in cand.groupby("cls")}
    scenes = []
    for (c, o), g in cand[cand.nd >= 2].groupby(["cls", "out"]):
        g = g.dropna(subset=["loss30"])
        if g.empty:
            continue
        med = g.loss30.median()
        e = g.iloc[(g.loss30 - med).abs().argsort().iloc[0]]
        r = runs[int(e.k)]
        tr = r["res"][e.sess]["trace"]
        steps = []
        for x in tr:
            if e.t - 15 <= x[0] <= e.t + 35:
                steps.append(dict(dt=round(x[0] - e.t, 1), net=list(x[2]), model=list(x[1]), model_val=x[3], net_serv=x[4], move=x[5]))
        decs = []
        for d in r["decisions"]:
            if d["sess"] == e.sess and e.t - 15 <= d["t"] <= e.t + 35 and d["mask"][1]:
                top = sorted(d["why"].items(), key=lambda kv: -abs(kv[1]))[:3]
                decs.append(dict(dt=round(d["t"] - e.t, 1), cur=list(d["cur"]), cand=list(d["b"]), cur_rsrp=d["cur_rsrp"],
                                 cur_rsrq=d["cur_rsrq"], cand_rsrp=d["b_rsrp"], margin=round(d["margin"], 1),
                                 dwell=round(d["dwell"], 1), recent=d["recent_b"], held=tuple(d["cur"]) != tuple(d["net_sk"]),
                                 age=round(d["age"], 1), action="옮김" if d["a"] == 1 else "머묾", gap=round(d["gap"], 3),
                                 why=[(n, round(v, 3)) for n, v in top]))
        scenes.append(dict(cls=c, out=o, n_in_group=int(len(g)), loss30_group_med=round(float(med), 2), sess=e.sess,
                           t=float(e.t), clock=pd.to_datetime(e.t, unit="s").tz_localize("UTC").tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S"),
                           src=e.src, dst=e.dst, loss30=round(float(e.loss30), 2), how=e.how, steps=steps, decisions=decs))
    out["scenes"] = scenes
    C.dump(C.OUT / "diag" / "scenarios.json", out)
    print("입력별 평균 영향 (옮김−머묾 점수 변화 절댓값):")
    for n, v in out["global_importance"].items():
        print(f"  {n}: {v}")
    print("유형 × 결과:", json.dumps(out["outcome_table"], ensure_ascii=False))
    for s in scenes:
        print(f"\n■ {s['cls']} / 모델 {s['out']} ({s['how']})  {s['sess']} {s['clock']}  {s['src']}→{s['dst']}  30초 손해 {s['loss30']} dB (묶음 {s['n_in_group']}건 중앙 {s['loss30_group_med']})")
        for d in s["decisions"]:
            print(f"   {d['dt']:+6.1f}s 지금 {d['cur'][1]}({d['cur_rsrp']:.0f}, RSRQ {d['cur_rsrq']}) {'[망은 이미 떠남]' if d['held'] else ''} 후보 {d['cand'][1]}({d['cand_rsrp']:.0f}) 차이 {d['margin']:+.0f} 머문 {d['dwell']:.0f}s 최근떠남 {int(d['recent'])} 묵음 {d['age']}s → {d['action']} (점수차 {d['gap']:+.2f}) 이유 {d['why']}")


if __name__ == "__main__":
    main()

"""4차 재확인 (12/19 사용자 요청): 새로 학습한 모델로 피드백 1·2번을 다시 본다.

1번 — 모델이 혼자 먼저 옮기는가 (케이스 ② 같은 결정)
  모델 단독 이동 = 모델이 스스로 옮겼는데(a=1) 앞뒤 10초 안에 실제 망은 그 셀로 가지 않은 결정.
  3차(diag_cases)에서는 모델 스스로 옮김 712번 중 55번(7.7%).
  단독 이동마다 입력 묶음을 중앙값으로 바꿔 점수 변화(옮기는 쪽 +)를 구하고, 평균으로 무엇이 미는지 본다.
  그중 옮긴 뒤 10초 동안 모델 셀이 망 셀보다 가장 많이 약했던 결정을 대표 장면으로 뽑는다.
2번 — 보상별로 손해가 강제 이동에서 오는가: policy/v4_summary.json (summarize_v4.py)에서 읽음.

python -B analysis/research_v4/diag_v4_check.py
출력: analysis_output/research_v4/c3/diag/v4_check.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import policy as PO

RUNS = C.OUT / "diag" / "runs"
GROUPS = {   # 4차 obs_vector 순서
    "이웃−지금 셀 차이": [5], "지금 셀 RSRP": [0], "지금 셀 RSRQ": [1], "지금 셀 SINR": [2, 3, 4], "후보 RSRQ": [6],
    "같은 주파수 이웃 수": [7], "지금 대역": [8, 9, 10], "다른 대역 이웃": list(range(11, 23)),
    "지금 셀에 머문 시간": [23], "최근 30초 HO 수": [24], "후보가 최근 떠난 셀인지": [25, 26],
    "셀 정보 묵은 정도": [27], "이동수단": list(range(28, 33)), "속도": [33, 34], "새 데이터 표시": [35],
    "두 번째 후보": list(range(36, 42)),
}
WIN = 10.0


def net_of(run):
    torch = PO._torch()
    st = run["state"]
    net = PO.build_net(st["body.0.weight"].shape[1], 2, run["hp"]["hidden"])
    net.load_state_dict(st)
    net.eval()

    def q(X):
        with torch.no_grad():
            return net(torch.tensor(np.asarray(X, np.float32))).numpy()
    return q


def analyse(name):
    runs = {k: pickle.load(open(RUNS / f"{name}_k{k}.pkl", "rb")) for k in range(C.N_FOLDS)
            if (RUNS / f"{name}_k{k}.pkl").exists()}
    if not runs:
        return None
    ref = np.median(np.stack([d["obs"] for r in runs.values() for d in r["decisions"]]), 0)
    rows = []
    for k, r in runs.items():
        q = net_of(r)
        tr = {s: np.array([(x[0], x[3] if x[3] is not None else np.nan, x[4]) for x in v["trace"]], float)
              for s, v in r["res"].items()}
        trk = {s: [(x[1], x[2]) for x in v["trace"]] for s, v in r["res"].items()}
        for d in r["decisions"]:
            if d["a"] != 1:
                continue
            T = tr[d["sess"]]
            ts = T[:, 0]
            lo, hi = np.searchsorted(ts, d["t"] - WIN), np.searchsorted(ts, d["t"] + WIN, side="right")
            net_went = any(trk[d["sess"]][j][1] == d["b"] for j in range(lo, hi))
            a1 = np.searchsorted(ts, d["t"], side="right")
            seg = T[a1:np.searchsorted(ts, d["t"] + WIN, side="right")]
            loss10 = float(np.nanmean(seg[:, 2] - seg[:, 1])) if len(seg) and np.isfinite(seg[:, 1]).any() else np.nan
            rows.append(dict(k=k, sess=d["sess"], act=d["act_name"], t=d["t"], solo=not net_went, margin=d["margin"],
                             cur=d["cur_rsrp"], kmh=(d["speed"] or np.nan) * 3.6, age=d["age"], loss10=loss10,
                             obs=d["obs"], qi=k))
    df = pd.DataFrame(rows)
    out = {"model_moves": int(len(df)), "solo": int(df.solo.sum()), "solo_share": round(float(df.solo.mean()), 3)}
    out["solo_by_act"] = {a: [int(g.solo.sum()), int(len(g))] for a, g in df.groupby("act")}
    out["loss10_solo_vs_follow"] = [round(float(df[df.solo].loss10.mean()), 2), round(float(df[~df.solo].loss10.mean()), 2)]
    # 단독 이동을 민 입력 (평균)
    why = []
    for k, g in df[df.solo].groupby("k"):
        q = net_of(runs[k])
        X = np.stack(g.obs.to_list())
        q0 = q(X)
        g0 = q0[:, 1] - q0[:, 0]
        w = {}
        for n, idx in GROUPS.items():
            Xp = X.copy()
            Xp[:, idx] = ref[idx]
            qp = q(Xp)
            w[n] = g0 - (qp[:, 1] - qp[:, 0])
        why.append(pd.DataFrame(w, index=g.index))
    W = pd.concat(why) if why else pd.DataFrame()
    if len(W):
        out["solo_why_mean"] = W.mean().sort_values(ascending=False).round(3).to_dict()
        out["solo_top1_count"] = W.idxmax(axis=1).value_counts().to_dict()
        s = df[df.solo].dropna(subset=["loss10"]).sort_values("loss10", ascending=False)
        if len(s):
            e = s.iloc[0]
            out["worst_example"] = dict(sess=e.sess, act=e.act, t=float(e.t), margin=float(e.margin), cur=float(e.cur),
                                        kmh=None if np.isnan(e.kmh) else round(float(e.kmh), 1), age=round(float(e.age), 1),
                                        loss10=round(float(e.loss10), 2),
                                        why=W.loc[e.name].sort_values(key=abs, ascending=False).round(3).to_dict())
    out["solo_inputs_median"] = df[df.solo][["margin", "cur", "kmh", "age"]].median().round(1).to_dict()
    out["follow_inputs_median"] = df[~df.solo][["margin", "cur", "kmh", "age"]].median().round(1).to_dict()
    return out


def main():
    out = {n: analyse(n) for n in ("ho", "combo1")}
    sp = C.OUT / "policy" / "v4_summary.json"
    if sp.exists():
        S = json.loads(sp.read_text(encoding="utf-8"))["by"]
        out["reward_forced"] = {k: dict(rsrp_loss=v["rsrp_loss"], neg_red=v["neg_red"], ho_red=v["ho_red"],
                                        forced_share=v["forced_share"]) for k, v in S.items()}
    C.dump(C.OUT / "diag" / "v4_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()

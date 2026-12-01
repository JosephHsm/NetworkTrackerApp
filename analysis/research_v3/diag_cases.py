"""교수님 피드백 1 상세: 실제 망 HO마다 모델(DQN, 구성 A, 반복 0, 회차별 시험 세션)이 어떻게 반응했는지 케이스로 나누고,
케이스마다 대표 장면을 시간순으로 따라가며 판단 이유를 뽑는다.

케이스 (실제 망이 A→B로 옮긴 순간 기준, 모델이 B에 언제 어떻게 갔나):
  같이 이동        : 2초 안에 모델도 B
  모델이 먼저      : 망보다 먼저 B에 가 있었음
  늦게 따라감      : 2~60초 사이 모델 판단으로 B
  버티다 강제 이동 : 2~60초 사이 원래 셀이 목록에서 사라져서 B
  핑퐁 피함        : 60초 안에 B에 안 갔고, 망이 모델 셀로 돌아옴
  건너뜀           : B에 안 가고 모델이 다른 셀로 갔는데 망도 나중에 그 셀로 감
  안 따라감(기타)  : 나머지
  + 모델 단독 이동 : 망은 안 옮겼는데(±10초) 모델이 옮긴 경우 (따로 셈)
이유: 결정마다 입력 묶음을 다른 결정의 값으로 섞었을 때 (옮김−머묾) 점수 변화 (diag_scenarios.py와 같은 방법).

python -B analysis/research_v3/diag_cases.py
출력: analysis_output/research_v3/c3/diag/cases.json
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
from diag_scenarios import GROUPS, net_of

RUNS = C.OUT / "diag" / "runs"
HO_EV = C.BASE_OUT / "c0" / "diag" / "ho_events.csv"
CASES = ("같이 이동", "합류", "모델이 먼저", "늦게 따라감", "버티다 강제 이동", "주파수 간 따라감", "핑퐁 피함", "건너뜀", "안 따라감(기타)")


def add_why(runs):
    ref = np.median(np.stack([d["obs"] for r in runs.values() for d in r["decisions"]]), 0)
    for r in runs.values():
        q = net_of(r)
        X = np.stack([d["obs"] for d in r["decisions"]])
        b = q(X)
        g0 = b[:, 1] - b[:, 0]
        for d, g in zip(r["decisions"], g0):
            d["gap"], d["why"] = float(g), {}
        for name, idx in GROUPS.items():
            Xp = X.copy()
            Xp[:, idx] = ref[idx]
            p = q(Xp)
            for d, a, c in zip(r["decisions"], g0, p[:, 1] - p[:, 0]):
                d["why"][name] = float(a - c)


def classify_session(name, act, tr, cls_map):
    t = np.array([x[0] for x in tr])
    model = [tuple(x[1]) for x in tr]
    net = [tuple(x[2]) for x in tr]
    kinds = [x[5] for x in tr]
    out = []
    for j in range(1, len(tr)):
        if net[j] == net[j - 1]:
            continue
        A, B, tj = net[j - 1], net[j], t[j]
        lo = np.searchsorted(t, tj - 2)
        hi = np.searchsorted(t, tj + 60, side="right")
        j0, j1 = j, np.searchsorted(t, tj + 30)
        loss = [x[4] - x[3] for x in tr[j0:j1] if x[3] is not None]
        rec = dict(sess=name, act=act, t=float(tj), A=A, B=B, model_before=model[j - 1], held_before=model[j - 1] != A,
                   cls=cls_map.get((name, round(float(tj), 3)), "?"), loss30=float(np.mean(loss)) if loss else np.nan, delay=np.nan)
        if model[lo] == B and lo < j:
            rec["case"] = "모델이 먼저"
        else:
            reach = next((i for i in range(lo, hi) if model[i] == B), None)
            if reach is not None and t[reach] - tj <= 2:
                if kinds[reach] == "net":
                    rec["case"] = "주파수 간 따라감"
                elif model[j - 1] != A:          # 모델은 다른 셀에서 버티던 중 → 망 이동 순간 같은 셀로 맞춰짐
                    rec["case"] = "합류"
                    rec["how"] = kinds[reach]
                else:
                    rec["case"] = "같이 이동"
            elif reach is not None:
                k = kinds[reach]
                rec["case"] = {"policy": "늦게 따라감", "forced": "버티다 강제 이동", "net": "주파수 간 따라감"}.get(k, "늦게 따라감")
                rec["delay"] = float(t[reach] - tj)
            else:
                mcell = model[j]
                back = any(net[i] == mcell for i in range(j + 1, hi))
                moved = [model[i] for i in range(j, hi) if kinds[i] is not None and model[i] != mcell]
                if back and not moved:
                    rec["case"] = "핑퐁 피함"
                elif moved and any(net[i] == moved[0] for i in range(j, min(len(net), hi + 30))):
                    rec["case"] = "건너뜀"
                else:
                    rec["case"] = "안 따라감(기타)"
        out.append(rec)
    # 모델 단독 이동
    solo = 0
    for i in range(1, len(tr)):
        if kinds[i] == "policy":
            dst = model[i]
            w = range(np.searchsorted(t, t[i] - 10), np.searchsorted(t, t[i] + 10, side="right"))
            if not any(net[k] == dst for k in w):
                solo += 1
    return out, solo


def main():
    ev = pd.read_csv(HO_EV)
    cls_map = {(r.sess, round(float(r.t), 3)): r.cls_post for r in ev.itertuples()}
    runs = {k: pickle.load(open(RUNS / f"joint_k{k}.pkl", "rb")) for k in range(C.N_FOLDS)}
    add_why(runs)
    act_of = {s.name: s.act for s in C.load_sessions()}
    recs, solo, moves = [], 0, 0
    for k, r in runs.items():
        for n, res in r["res"].items():
            o, sl = classify_session(n, act_of[n], res["trace"], cls_map)
            for x in o:
                x["k"] = k
            recs += o
            solo += sl
            moves += sum(1 for x in res["trace"] if x[5] == "policy")
    d = pd.DataFrame(recs)
    out = dict(n_net_ho=int(len(d)), model_policy_moves=moves, model_solo_moves=solo)
    tab = {}
    for c in CASES:
        g = d[d.case == c]
        if g.empty:
            continue
        tab[c] = dict(n=int(len(g)), share=round(len(g) / len(d), 3), loss30_mean=round(float(np.nanmean(g.loss30)), 2),
                      delay_med=round(float(np.nanmedian(g.delay)), 1) if g.delay.notna().any() else None,
                      held_before=round(float(g.held_before.mean()), 3),
                      by_act={a: int(v) for a, v in g.act.value_counts().items()},
                      by_cls={a: int(v) for a, v in g.cls.value_counts().items()})
    out["cases"] = tab
    out["merge_how"] = {k: int(v) for k, v in d[d.case == "합류"].get("how", pd.Series(dtype=str)).value_counts().items()}
    out["cls_x_case"] = {c: {k: int(v) for k, v in g.case.value_counts().items()} for c, g in d.groupby("cls")}
    # 늦게 따라감 지연 분포
    lf = d[d.case == "늦게 따라감"].delay
    out["late_delay"] = {f"p{p}": round(float(np.percentile(lf, p)), 1) for p in (25, 50, 75, 90)}
    # 케이스별 '결정 순간' 입력 평균 (그 HO 앞뒤로 모델이 내린 결정들)
    dec = []
    for k, r in runs.items():
        for x in r["decisions"]:
            if x["mask"][1]:
                dec.append(dict(k=k, sess=x["sess"], t=x["t"], margin=x["margin"], dwell=x["dwell"], recent=x["recent_b"], a=x["a"],
                                gap=x["gap"], cur_rsrp=x["cur_rsrp"], age=x["age"], held=tuple(x["cur"]) != tuple(x["net_sk"]),
                                why=x["why"]))
    dec = pd.DataFrame(dec)
    prof = {}
    for c in CASES:
        g = d[d.case == c]
        if g.empty:
            continue
        sel = []
        for e in g.itertuples():
            m = dec[(dec.sess == e.sess) & (dec.t >= e.t - 2) & (dec.t <= e.t + 30)]
            sel.append(m)
        m = pd.concat(sel) if sel else pd.DataFrame()
        if m.empty:
            continue
        w = pd.DataFrame(list(m.why)).abs().mean().sort_values(ascending=False)
        prof[c] = dict(n_dec=int(len(m)), move_rate=round(float(m.a.mean()), 3), margin_med=float(m.margin.median()),
                       dwell_med=round(float(m.dwell.median()), 1), recent_share=round(float(m.recent.mean()), 3),
                       close_call=round(float((m.gap.abs() < 0.3).mean()), 3), top_inputs=w.head(4).round(2).to_dict())
    out["decision_profile"] = prof

    # 대표 장면: 케이스마다 결정이 1개 이상 있고 30초 손해가 케이스 중앙값에 가장 가까운 것 2건 (서로 다른 세션)
    scenes = []
    for c in CASES:
        g = d[(d.case == c)].dropna(subset=["loss30"]).copy()
        if g.empty:
            continue
        g["nd"] = [int(((dec.sess == e.sess) & (dec.t >= e.t - 15) & (dec.t <= e.t + 30)).sum()) for e in g.itertuples()]
        g = g[g.nd >= 1]
        if g.empty:
            continue
        med = g.loss30.median()
        g = g.iloc[(g.loss30 - med).abs().argsort()]
        picked, seen = [], set()
        for e in g.itertuples():
            if e.sess in seen:
                continue
            picked.append(e)
            seen.add(e.sess)
            if len(picked) == 2:
                break
        for e in picked:
            r = runs[e.k]
            tr = r["res"][e.sess]["trace"]
            steps = [dict(dt=round(x[0] - e.t, 1), net=x[2][1], net_rsrp=x[4], model=x[1][1], model_val=x[3], move=x[5])
                     for x in tr if e.t - 20 <= x[0] <= e.t + 45]
            ds = []
            for x in r["decisions"]:
                if x["sess"] == e.sess and e.t - 20 <= x["t"] <= e.t + 45 and x["mask"][1]:
                    top = sorted(x["why"].items(), key=lambda kv: -abs(kv[1]))[:3]
                    ds.append(dict(dt=round(x["t"] - e.t, 1), cur=x["cur"][1], cand=x["b"][1], cur_rsrp=x["cur_rsrp"],
                                   cand_rsrp=x["b_rsrp"], margin=round(x["margin"], 1), dwell=round(x["dwell"], 1),
                                   recent=bool(x["recent_b"]), held=tuple(x["cur"]) != tuple(x["net_sk"]),
                                   action="옮김" if x["a"] == 1 else "머묾", gap=round(x["gap"], 2),
                                   why=[(n, round(v, 2)) for n, v in top]))
            clock = pd.to_datetime(e.t, unit="s").tz_localize("UTC").tz_convert("Asia/Seoul").strftime("%m-%d %H:%M:%S")
            scenes.append(dict(case=c, sess=e.sess, act=e.act, clock=clock, A=e.A[1], B=e.B[1], cls=e.cls,
                               loss30=round(float(e.loss30), 2), delay=None if np.isnan(e.delay) else round(float(e.delay), 1),
                               steps=steps, decisions=ds))
    out["scenes"] = scenes
    C.dump(C.OUT / "diag" / "cases.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "scenes"}, ensure_ascii=False, indent=1, default=C._default))
    for s in scenes:
        print(f"\n■ [{s['case']}] {s['sess']} {s['clock']} 망 {s['A']}→{s['B']} (유형 {s['cls']}) 지연 {s['delay']} 30초 손해 {s['loss30']} dB")
        for st in s["steps"]:
            mv = f" ← 모델 이동({st['move']})" if st["move"] else ""
            print(f"    {st['dt']:+6.1f}s 망 {st['net']}({st['net_rsrp']:.0f})  모델 {st['model']}({'' if st['model_val'] is None else round(st['model_val'])}){mv}")
        for x in s["decisions"]:
            print(f"    · {x['dt']:+6.1f}s 결정: 지금 {x['cur']}({x['cur_rsrp']:.0f}){' [망은 이미 떠남]' if x['held'] else ''} 후보 {x['cand']}({x['cand_rsrp']:.0f}) 차이 {x['margin']:+.0f} 머문 {x['dwell']:.0f}s 최근떠남 {int(x['recent'])} → {x['action']} (점수차 {x['gap']:+.2f}) 이유 {x['why']}")


if __name__ == "__main__":
    main()

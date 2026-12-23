"""5차 2-6: 판단 과정을 시나리오별로 추적한다. run.py --mode main이 저장한 모델(구성 A·Ddw·Tac, 예측을 벌점으로 쓴 Sac는 final.jsonl)과 규칙 2개(thr_one·pred10)를 시험 묶음에 다시 돌려 판단 하나하나를 본다.

1. 장면별: 실제 망이 핸드오버한 순간(같은 주파수)을 결과별로 나누고, 그때 같은 셀에 있던 모델이 무엇을 했나
   망의 결과: 핑퐁 / 약해진 이동 / 좋아진 이동(머문 동안 +3 dB 이상) / 조금 좋아짐 / 원래 셀 사라짐(머문 동안 원래 셀이 절반도 안 보임)
   모델의 행동: 먼저 옮김(망보다 앞서) / 같이(±2초) / 늦게(2~30초 뒤 스스로) / 안 옮김(30초 안에 망이 되돌아와 다시 같은 셀) / 끊겨서 옮김 / 계속 머묾
   신호 = 그 뒤 30초 동안 (모델 셀 − 망 셀) 평균 dB
2. 판단이 기대는 입력: 입력 묶음을 다른 판단 순간 것과 바꿔치기했을 때 판단이 바뀌는 비율
3. 옮긴 비율: 신호 차이 × 최근 떠난 셀인지 × 이동수단
4. 장면 예시: 시나리오마다 '중앙값에 가장 가까운 장면'과 '모델이 가장 손해 본 장면' (골라 보이지 않게 규칙으로 뽑음)
python -B analysis/research_v5/trace.py → trace.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import bisect, collections, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents as A
import common as C
import contexts as X
import data as D
import env as E
import run as R
from summ import act as act_of

GROUPS = {"신호 차이": ["margin"], "지금 셀 신호": ["cur_rsrp", "cur_rsrq", "cur_sinr", "cur_sinr_none", "cur_sinr_measured"], "후보 셀 품질(RSRQ)": ["cand_rsrq"],
          "이동 이력(머문 시간·최근 떠난 셀)": ["dwell", "ho30", "recent_b", "since_left"], "이동수단·속도": [f"act_{a}" for a in C.ACTS] + ["speed", "speed_none"],
          "다른 주파수 이웃": [o for o in X.OBS if o.startswith("other")], "지금 주파수": [f"band{b}" for b in C.BANDS], "같은 주파수 셀 수": ["n_same"], "셀 정보 나이": ["info_age"]}
EX = "ppo"            # 장면 예시에 쓸 판단 모델
SCN = ("핑퐁", "약해진 이동", "좋아진 이동", "조금 좋아짐", "원래 셀 사라짐")


def logits(ag, O):
    n = {"dqn": lambda: ag.q, "sac": lambda: ag.pi, "ppo": lambda: ag.net}[ag.kind]()
    return n.f(O)


def scene_kind(v, h, i_end):
    i, _, a, b, un, _, pp, _ = h
    if pp:
        return "핑퐁"
    if un:
        return "약해진 이동"
    n = seen = 0
    g = []
    for j in range(i, i_end):
        if v.t[j] - v.t[i] > 30:
            break
        n += 1
        if a in v.v[j]:
            seen += 1
            if b in v.v[j]:
                g.append(v.v[j][b] - v.v[j][a])
    if not n or seen * 2 < n or not g:
        return "원래 셀 사라짐"
    return "좋아진 이동" if np.mean(g) >= 3 else "조금 좋아짐"


def path(v, hos):
    """행마다 모델이 있던 셀"""
    out, cur, q = [], v.sk[0], 0
    ev = {h[0]: h[3] for h in hos}
    for i in range(v.n):
        cur = ev.get(i, cur)
        out.append(cur)
    return out


def make(k, pol, cfgn, seed, jid, hp):
    """저장한 모델 또는 규칙(hp 자리에 고른 값) → (판단하는 것, 입력)"""
    if pol == "rule":
        if cfgn == "thr_one":
            return R.Rule(*({a: hp[n] for a in C.ACTS} for n in ("extra", "ttt", "recent"))), None
        return R.PredRule(R.pred_arr(k, "tgt", cfgn[4:]), hp["P"], hp["G"]), None
    inp, _ = R.inputs_of(cfgn, k)
    ag = A.KINDS[pol](inp, hp, seed)
    ag.load(np.load(R.MOD / f"{jid}.npy"))
    ag.train = False
    return ag, inp


def job(a):
    k, pol, cfgn, seed, jid, hp = a
    G = D.ctx(k)
    ag, inp = make(*a)
    cfg = E.Cfg(w_sig=R.W0)
    scenes, obs, rows = [], [], []
    for v in G["test"]:
        tr = []
        keep = []
        act0 = ag.act

        def spy(c):
            x = act0(c)
            keep.append(ag.last_obs)
            return x
        ag.act = spy
        T, _ = E.run(v, ag, cfg, trace=tr)
        del ag.act
        N, _ = E.run(v, None, E.Cfg(network=True), trace=[])
        am = act_of(v.name)
        obs += keep
        rows += [(am, x[6], x[9], x[5], x[2] == x[10]) for x in tr]
        P, nh, mh = path(v, T["_hos"]), N["_hos"], T["_hos"]
        mt = [h[1] for h in mh]
        for q, h in enumerate(nh):
            i, t, frm, to = h[:4]
            if frm[0] != to[0]:
                continue
            i_end = nh[q + 1][0] if q + 1 < len(nh) else v.n
            kind = scene_kind(v, h, i_end)
            pre = P[i - 1] if i else None
            w = s = 0.0
            for j in range(i, v.n):
                if v.t[j] - t > 30:
                    break
                if v.fresh[j] and P[j] in v.v[j]:
                    w += v.dt[j]
                    s += v.dt[j] * (v.v[j][P[j]] - v.v[j][v.sk[j]])
            sig = s / w if w else None
            if pre != frm:
                # 모델이 이미 to에 있으면 먼저 옮긴 것(2초 넘게 앞), 다른 셀이면 비교 불가
                first = None
                if pre == to:
                    z = bisect.bisect_left(mt, t) - 1
                    first = "먼저 옮김" if z >= 0 and t - mt[z] <= 30 and mh[z][2] == frm else None
                    if first and t - mt[z] <= 2:
                        first = "같이 옮김"
                scenes.append((v.name, i, kind, first or "다른 셀에 있었음", sig, am))
                continue
            z = bisect.bisect_left(mt, t)
            back = next((nh[r][1] for r in range(q + 1, len(nh)) if nh[r][3] == frm and nh[r][1] - t <= 30), None)
            nxt = mh[z] if z < len(mh) and mh[z][1] - t <= 30 else None
            if nxt and nxt[7] == "policy" and nxt[1] - t <= 2:
                d = "같이 옮김"
            elif nxt and (back is None or nxt[1] < back):
                d = {"policy": "늦게 옮김", "forced": "끊겨서 옮김", "net": "망 따라 주파수 바뀜"}[nxt[7]]
            elif back is not None:
                d = "안 옮김(망이 되돌아옴)"
            else:
                d = "계속 머묾"
            scenes.append((v.name, i, kind, d, sig, am))
    if inp is None:
        return dict(k=k, policy=pol, config=cfgn, seed=seed, scenes=scenes, rows=rows, flip={}, n=len(rows))
    O = np.stack(obs)
    base = logits(ag, O).argmax(1)
    rng = np.random.default_rng(0)
    flip = {}
    gr = {g: [X.OBS.index(x) for x in xs] for g, xs in GROUPS.items()}
    if inp.n0 > X.N_OBS:
        gr["최근 평균 신호 차이"] = list(range(X.N_OBS, inp.n0))
    if inp.dim > inp.n0:
        gr["예측 모델 값"] = list(range(inp.n0, inp.dim))
    A_ = np.array([r[0] for r in rows])
    for g, ix in gr.items():
        f = []
        for _ in range(5):
            Q = O.copy()
            Q[:, ix] = O[rng.permutation(len(O))][:, ix]
            f.append(logits(ag, Q).argmax(1) != base)
        f = np.mean(f, 0)
        flip[g] = dict(all=float(f.mean()), **{a: float(f[A_ == a].mean()) for a in ("car", "subway", "ktx") if (A_ == a).any()})
    return dict(k=k, policy=pol, config=cfgn, seed=seed, scenes=scenes, rows=rows, flip=flip, n=len(rows))


def timeline(k, who, name, i0):
    """장면 하나의 −15 ~ +35초: 망 셀·판단하는 것마다 있던 셀·신호. who = {이름: make 인자}"""
    v = D.ctx(k)["views"][name]
    PS, DEC, t0 = {}, {}, v.t[i0]
    for w, a in who.items():
        tr = []
        T, _ = E.run(v, make(*a)[0], E.Cfg(), trace=tr)
        PS[w], DEC[w] = path(v, T["_hos"]), tr
    ix = [j for j in range(v.n) if -15 <= v.t[j] - t0 <= 35]
    cells = collections.Counter(c for j in ix for c in [P[j] for P in PS.values()] + [v.sk[j]])
    nm = {c: "ABCDEFGHIJ"[q] if q < 10 else "?" for q, c in enumerate(dict.fromkeys([v.sk[i0 - 1], v.sk[i0]] + [c for c, _ in cells.most_common()]))}
    return dict(session=name, t=[round(v.t[j] - t0, 1) for j in ix], fresh=[bool(v.fresh[j]) for j in ix], net=[nm[v.sk[j]] for j in ix], model={w: [nm[P[j]] for j in ix] for w, P in PS.items()},
                rsrp={n: [v.v[j].get(c) for j in ix] for c, n in nm.items()}, dec={w: [(round(x[1] - t0, 1), nm.get(x[3], "?"), round(x[6], 1), x[5]) for x in tr if -15 <= x[1] - t0 <= 35] for w, tr in DEC.items()})


def main():
    from summ import load
    rs = [r for r in load("main") if r["config"] in ("A", "Ddw", "Tac")] + load("final")
    rs = [r for r in rs if (R.MOD / f"{r['id']}.npy").exists()]
    if os.environ.get("TRACE_TEST"):
        rs = [r for r in rs if r["policy"] == EX and r["seed"] == 0]
    J = [(r["k"], r["policy"], r["config"], r["seed"], r["id"], r["hp"]) for r in rs]
    J += [(r["k"], "rule", r["name"], 0, None, r["params"]) for r in load("base") if r["name"] in ("thr_one", "pred10")]
    with ProcessPoolExecutor(int(os.environ.get("TRACE_WORKERS", 18))) as ex:
        Q = list(ex.map(job, J, chunksize=2))
    out = {}
    for pol in ("rule", "dqn", "ppo", "sac"):
        for c in ("thr_one", "pred10", "A", "Ddw", "Tac", "Sac"):
            q = [x for x in Q if x["policy"] == pol and x["config"] == c]
            if not q:
                continue
            S = [s for x in q for s in x["scenes"]]
            o = dict(n_models=len(q), scenes={}, scenes_act={})
            for kd in SCN:
                m = [s for s in S if s[2] == kd]
                cnt = collections.Counter(s[3] for s in m)
                o["scenes"][kd] = dict(n=len(m) / max(len({x["seed"] for x in q}), 1), act={d: [round(n / max(len(m), 1), 4), round(float(np.mean([s[4] for s in m if s[3] == d and s[4] is not None] or [0])), 2)] for d, n in cnt.most_common()},
                                       sig=round(float(np.mean([s[4] for s in m if s[4] is not None] or [0])), 3))
                for a in ("car", "subway", "ktx"):
                    ma = [s for s in m if s[5] == a]
                    if ma:
                        o["scenes_act"][f"{a}|{kd}"] = dict(n=len(ma) / max(len({x["seed"] for x in q}), 1), act={d: round(n / len(ma), 4) for d, n in collections.Counter(s[3] for s in ma).items()}, sig=round(float(np.mean([s[4] for s in ma if s[4] is not None] or [0])), 3))
            w = np.array([x["n"] for x in q], float)
            o["flip"] = {g: {a: round(float(np.average([x["flip"][g].get(a, np.nan) for x in q if a in x["flip"][g]], weights=[x["n"] for x in q if a in x["flip"][g]])), 4) for a in ("all", "car", "subway", "ktx")} for g in q[0]["flip"]}
            rows = [r for x in q for r in x["rows"]]
            am, mg, rc, ac = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
            o["move"] = {}
            for a in ("all", "car", "subway", "ktx"):
                for rcv in (0, 1):
                    m0 = (rc == rcv) & ((am == a) | (a == "all"))
                    o["move"][f"{a}|{'최근 떠난 셀' if rcv else '처음 보는 셀'}"] = [[lo, int((m := m0 & (mg >= lo) & (mg < hi)).sum()), round(float(ac[m].mean()), 4) if m.any() else None] for lo, hi in ((3, 4), (4, 5), (5, 6), (6, 8), (8, 10), (10, 15), (15, 99))]
            out[f"{pol}|{c}"] = o
    # 장면 예시: 기준은 EX 모델의 Sac(없으면 A) 시드 0. 같은 장면에서 예측 없는 모델과 규칙이 한 일도 같이 저장
    ex_ = []
    main_c = "Sac" if any(x["config"] == "Sac" for x in Q) else "A"
    args = {(a[0], a[1], a[2]): a for a in J if a[3] == 0}
    for kd in SCN:
        S = [(x["k"], s) for x in Q if x["policy"] == EX and x["config"] == main_c and x["seed"] == 0 for s in x["scenes"] if s[2] == kd and s[3] != "다른 셀에 있었음" and s[4] is not None]
        if not S:
            continue
        top = collections.Counter(s[3] for _, s in S).most_common(1)[0][0]
        T_ = [z for z in S if z[1][3] == top]
        med = np.median([z[1][4] for z in T_])
        for tag, (k, s) in (("대표", min(T_, key=lambda z: abs(z[1][4] - med))), ("가장 손해", min(S, key=lambda z: z[1][4]))):
            who = {w: args[(k, p, c)] for w, p, c in (("벌점으로", EX, main_c), ("예측 없음", EX, "A"), ("단순 규칙", "rule", "thr_one")) if (k, p, c) in args}
            ex_.append(dict(scene=kd, tag=tag, did=s[3], sig=round(s[4], 2), act=s[5], **timeline(k, who, s[0], s[1])))
    out["examples"] = ex_
    C.dump(C.OUT / ("trace_test.json" if os.environ.get("TRACE_TEST") else "trace.json"), out)
    for q_, o in out.items():
        if q_ == "examples":
            continue
        print("==", q_, o["n_models"])
        for kd, s in o["scenes"].items():
            print(f"  {kd:8s} n{s['n']:.0f} 신호{s['sig']:+.2f}", {d: f"{v[0]:.0%}/{v[1]:+.1f}" for d, v in s["act"].items()})
        print("  입력 바꿔치기:", {g: f"{v['all']:.0%}" for g, v in sorted(o["flip"].items(), key=lambda z: -z[1]["all"])})
        for a in ("all|처음 보는 셀", "all|최근 떠난 셀"):
            print("  옮긴 비율", a, [(x[0], x[2]) for x in o["move"][a]])


if __name__ == "__main__":
    main()

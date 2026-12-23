"""5차 실행기. 작업 하나 = (묶음 k, 판단 모델, 입력 구성, 보상, 설정, 시드) 학습 + 시험. 결과는 policy/{mode}.jsonl에 한 줄씩, 다시 돌리면 끝난 것은 건너뜀.

입력 구성(config):
  A 예측 없음 | B{h} 신호 예측 | C 핑퐁 위험 | D{h} 둘 다(= 원래 선행 모델 2개) | T{h} 이동 쓸모 예측 | CT{h} 위험+쓸모 | OS{h}·OT{h} 정답을 알려줌(최대치)
  {h} = 10·20·30 전체 같은 범위 | dw 수단별(머문 시간 중앙값에 가까운 범위) | ac 수단별(학습 데이터에서 가장 잘 맞은 범위)
  M 최근 5·15·30·60초 평균 신호 차이(과거 값만) | M+위 이름: 평균과 예측을 같이 (예: MTac)
  S{h} 옮기는 순간 예측 확률만큼 바로 벌점(입력은 A)
모드: base 규칙 기준선 | hp 설정 고르기 | main 입력 구성 비교 | reward 보상 비교 | oracle 정답 실험 | lite 가벼운 모델 | corr 보정값(RV3_CORR 환경변수) | only 학습 데이터 바꾸기
python -B analysis/research_v5/run.py --mode main --seeds 5 --workers 22
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("RV5_NO_TORCH", "1")
import argparse, hashlib, json, pickle, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents as A
import common as C
import contexts as X
import data as D
import env as E

POL = C.OUT / "policy"
MOD = C.OUT / "models"
ETA = dict(weak=0.05, rsrp=0.01)
HPS = {p: [dict(hidden=64, lr=l) for l in (1e-4, 3e-4, 1e-3)] for p in ("dqn", "ppo", "sac")}      # 크기 비교는 lite에서
W0 = 0.17            # 신호 비중: 학습 벌점의 '신호 1 dB : 불필요 1건' 비율을 평가 점수(1 dB = 20%p)와 같게 한 값(계산 0.163, wsel 검증 최고도 0.17)
lam_of = lambda w: round(E.SCORE_DB * w / W0, 4)
HS = (10, 20, 30)


# ── 수단별 예측 범위 ─────────────────────────────────────────────────────

def dwell_map(k):
    """학습 세션에서 이동수단별 '한 셀에 머문 시간' 중앙값(10초 안 핑퐁은 합침) → 10·20·30 중 가장 가까운 값"""
    key = ("dw", k)
    if key not in D._G:
        by = {}
        for v in D.ctx(k)["trainval"]:
            seg = []
            for t, s in zip(v.t, v.sk):
                if not seg or seg[-1][0] != s:
                    seg.append([s, t])
            j = 1
            while j + 1 < len(seg):
                if seg[j - 1][0] == seg[j + 1][0] and seg[j + 1][1] - seg[j][1] <= 10:
                    del seg[j:j + 2]
                    j = max(j - 1, 1)
                else:
                    j += 1
            by.setdefault(v.act, []).extend(b[1] - a[1] for a, b in zip(seg[1:], seg[2:]))
        med = {a: float(np.median(x)) for a, x in by.items() if len(x) >= 5}
        D._G[key] = {a: min(HS, key=lambda h: abs(h - med.get(a, 15.0))) for a in C.ACTS}
        D._G[("dwmed", k)] = med
    return D._G[key]


def acc_map(k, what):
    """학습 묶음에서(안 본 데이터 예측) 이동수단별로 가장 잘 맞은 범위. sig: 누가 더 셀지 − 그대로 가정, tgt: 구별력 − 신호 차이만"""
    key = ("ac", k, what)
    if key not in D._G:
        from sklearn.metrics import roc_auc_score
        z = np.load(X.D / "samp.npz")
        L = D.arr("labels")
        m0 = z["samp"] & z["serv"] & (z["fold"] != k)
        out = {}
        for a in C.ACTS:
            best = (-9, 10)
            for q, h in enumerate(HS):
                m = m0 & (z["act"] == a)
                if what == "tgt":
                    y = L[:, q * 3]
                    m &= ~np.isnan(y)
                    if m.sum() < 60 or len(set(y[m])) < 2:
                        continue
                    s = roc_auc_score(y[m], D.arr(f"tgt_w{h}_k{k}")[m, 0]) - roc_auc_score(y[m], -z["margin"][m])
                else:
                    ts = D.arr(f"true_sig_h{h}")
                    m &= ~np.isnan(ts).any(1)
                    if m.sum() < 60:
                        continue
                    P_ = D.arr(f"sig_h{h}_k{k}")
                    d, p = (z["margin"] + ts[:, 1] - ts[:, 0])[m], (z["margin"] + P_[:, 1] - P_[:, 0])[m]
                    s = 1 - np.abs(p - d).mean() / np.abs(z["margin"][m] - d).mean()       # 그대로 가정보다 오차가 몇 % 줄었나
                best = max(best, (float(s), h))
            out[a] = best[1]
        D._G[key] = out
    return D._G[key]


def pred_arr(k, kind, h):
    """kind: sig·tgt·orc_sig·orc_tgt. h: 10·20·30·dw·ac"""
    pre = {"sig": "sig_h", "tgt": "tgt_w", "orc_sig": "orc_sig_h", "orc_tgt": "orc_tgt_w"}[kind]
    one = lambda q: D.arr(f"{pre}{q}" + ("" if kind.startswith("orc") else f"_k{k}"))
    if h in ("dw", "ac"):
        key = ("mix", k, kind, h)
        if key not in D._G:
            mp = dwell_map(k) if h == "dw" else acc_map(k, kind[-3:])
            D.base()
            o = np.array(one(10))
            for a, q in mp.items():
                m = D._G["g_act"] == a
                o[m] = one(q)[m]
            D._G[key] = o
        return D._G[key]
    return one(int(h))


def risk_of(k):
    key = ("risk", k)
    if key not in D._G:
        import risk
        D.base()
        D._G[key] = risk.Risk(k, np.load(X.D / f"feat_k{k}.npy", mmap_mode="r"), D._G["g_fold"])
    return D._G[key]


def inputs_of(cfgn, k):
    """구성 이름 → (Inputs, shape 배열)"""
    b = D.ctx(k)["obs"]
    if ("ram", k) not in D._G:
        D._G[("ram", k)] = np.array(b)
    b = D._G[("ram", k)]
    if cfgn.startswith("M"):
        if ("ramM", k) not in D._G:
            D._G[("ramM", k)] = np.hstack([b, np.load(X.D / "avg.npy") / 10]).astype(np.float32)
        b, cfgn = D._G[("ramM", k)], cfgn[1:] or "A"
    if cfgn == "A":
        return A.Inputs(b), None
    if cfgn == "C":
        return A.Inputs(b, risk=risk_of(k)), None
    for p in ("OS", "OT", "CT", "B", "D", "T", "S"):
        if cfgn.startswith(p):
            h = cfgn[len(p):]
            if p == "S":
                return A.Inputs(b), pred_arr(k, "tgt", h)[:, 0]
            return A.Inputs(b, sig=pred_arr(k, "orc_sig" if p == "OS" else "sig", h) if p in ("OS", "B", "D") else None,
                            risk=risk_of(k) if p in ("CT", "D") else None,
                            tgt=pred_arr(k, "orc_tgt" if p == "OT" else "tgt", h) if p in ("OT", "CT", "T") else None), None
    raise KeyError(cfgn)


# ── 학습·평가 ────────────────────────────────────────────────────────────

def evaluate(ag, views, cfg):
    ag.train = False
    out = {v.name: E.run(v, ag, cfg)[0] for v in views}
    ag.train = True
    return out


def train(kind, inp, cfg, tr, va, Bv, hp, seed, epochs=30, slam=None):
    ag = A.KINDS[kind](inp, hp, seed)
    lam, best, hist, order, rng, ntr = [0.0, 0.0], None, [], list(tr), np.random.default_rng(seed), 0
    for ep in range(epochs):
        if kind == "dqn":
            ag.eps = max(0.05, 1.0 - ep / max(epochs - 1, 1) / 0.7 * 0.95)
        rng.shuffle(order)
        for v in order:
            t = E.run(v, ag, cfg, collect=True)[1]
            ntr += len(t)
            ag.learn(t, lam, E.GAMMA)
        if kind == "ppo":
            ag.update(lam, E.GAMMA)
        ob, m = E.score(E.total(evaluate(ag, va, cfg).values()), Bv, cfg.reward)
        if slam is not None:                     # 비중 w를 바꾼 실험은 고르는 기준도 같은 비율로
            ob = (ob[0], ob[1], m["un_red"] + slam * m["sig"])
        hist.append([round(float(x), 4) for x in (ob[2], m["un_red"], m["sig"], m["weak_delta_pp"])])
        if best is None or ob > best[0]:
            best = (ob, ag.state(), ep)
        lam = [max(0.0, lam[0] + ETA["weak"] * (m["weak_delta_pp"] - E.ALLOW["weak"])),
               max(0.0, lam[1] + ETA["rsrp"] * (-m["sig"] - E.ALLOW["rsrp"]))]
    ag.load(best[1])
    return ag, dict(best_val=[float(x) for x in best[0]], best_ep=best[2], hist=hist, transitions=ntr)


def rj(d):
    return {n: {q: round(float(v), 3) for q, v in T.items() if q in E.KEYS} for n, T in d.items()}


class Shuffled:
    """시험 때만 예측값을 다른 순간 것으로 섞음 → 모델이 예측을 실제로 쓰는지"""

    def __init__(self, inp, seed=0):
        self.inp, self.dim = inp, inp.dim
        r = np.random.default_rng(seed)
        g = D._G["g_act"]
        self.pm = np.arange(len(g))
        for a in np.unique(g):
            i = np.where(g == a)[0]
            self.pm[i] = r.permutation(i)
        self.pool, self.r = [], r

    def __call__(self, c):
        inp, g = self.inp, c.gid
        s2, t2 = inp.sig, inp.tgt
        o = inp(c)
        n = inp.n0
        if s2 is not None:
            a, b = s2[self.pm[g]]
            o[n], o[n + 1], o[n + 2] = a / 10, b / 10, (c.margin + b - a) / 10
            n += 3
        if inp.risk is not None:
            self.pool.append(float(o[n]))
            o[n] = self.pool[self.r.integers(len(self.pool))]
            n += 1
        if t2 is not None:
            p, q, v = t2[self.pm[g]]
            o[n], o[n + 1], o[n + 2] = p, q / 10, v
        return o


def cfg_of(j):
    return E.Cfg(reward=j.get("reward", "goal"), w_sig=j.get("w", 1.0))


def run_policy(j):
    t0, k = time.time(), j["k"]
    G = D.ctx(k)
    inp, shape = inputs_of(j["config"], k)
    cfg = cfg_of(j)
    cfg.shape = shape
    tr = G["train"]
    if j.get("data") == "new":
        tr = [v for v in tr if G["era"][v.name] == "new"]
    elif j.get("data") in ("ktx", "noktx"):
        tr = [v for v in tr if (v.act == "ktx") == (j["data"] == "ktx")]
    Bv = E.total(D.net_totals(k, G["val"]).values())
    ag, info = train(j["policy"], inp, cfg, tr, G["val"], Bv, j["hp"], j["seed"], j.get("epochs", 30), j.get("slam"))
    cfg.shape = None
    te = evaluate(ag, G["test"], cfg)
    out = dict(j, info=info, test=rj(te), net=rj(D.net_totals(k, G["test"])))
    if inp.sig is not None or inp.risk is not None or inp.tgt is not None:
        ag.inp = Shuffled(inp)
        out["test_shuf"] = rj(evaluate(ag, G["test"], cfg))
    if j.get("save"):
        MOD.mkdir(parents=True, exist_ok=True)
        np.save(MOD / f"{j['id']}.npy", ag.state())
    out["sec"] = round(time.time() - t0, 1)
    return out


# ── 규칙 기준선 ──────────────────────────────────────────────────────────

class Rule:
    """후보가 3 + extra dB(최근 30초 안에 떠난 셀이면 + recent dB) 이상 센 상태가 ttt초 이어지면 옮김. 값은 이동수단별"""
    last_obs = last_extra = None

    def __init__(self, extra, ttt, recent):
        self.e, self.w, self.r = extra, ttt, recent

    def reset(self, v):
        self.a, self.b, self.t0 = v.act, None, None

    def idle(self, i):
        self.b = None

    def act(self, c):
        if c.margin < 3 + self.e[self.a] + (self.r[self.a] if c.recent_b else 0):
            self.b = None
            return 0
        if self.b != c.b:
            self.b, self.t0 = c.b, c.t
        if c.t - self.t0 >= self.w[self.a]:
            self.b = None
            return 1
        return 0


class AvgRule:
    """최근 win초 평균 신호 차이가 3 + extra dB 이상이면 옮김 (예측 모델이 '평균만 낸 것'보다 나은지 보는 기준선)"""
    last_obs = last_extra = None

    def __init__(self, extra, win, recent):
        self.e, self.w, self.r = extra, win, recent

    def reset(self, v):
        self.v, self.a = v, v.act

    def act(self, c):
        V, g, j = self.v, [], c.i
        while j >= 0 and c.t - V.t[j] <= self.w[self.a]:
            if V.fresh[j]:
                m = V.v[j]
                if c.cur in m and c.b in m:
                    g.append(m[c.b] - m[c.cur])
            j -= 1
        return int(sum(g) / max(len(g), 1) >= 3 + self.e[self.a] + (self.r[self.a] if c.recent_b else 0))


class PredRule:
    """예측만으로 판단: p_bad < P 이고 gain > G면 옮김"""
    last_obs = last_extra = None

    def __init__(self, tgt, P, G):
        self.t, self.P, self.G = tgt, P, G

    def act(self, c):
        p, g, _ = self.t[c.gid]
        return int(p < self.P and g > self.G)


def run_base(j):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0, k, G, cfg, nm = time.time(), j["k"], D.ctx(j["k"]), cfg_of(j), j["name"]
    z = {a: 0.0 for a in C.ACTS}
    TV, B = G["trainval"], E.total(D.net_totals(k, G["trainval"]).values())
    out = dict(j)

    lam = E.SCORE_DB
    if "@" in nm:                             # 이름@비중: 학습 모델과 같은 비중(w)으로 조정
        nm, w_ = nm.split("@")
        lam = lam_of(float(w_))

    def tune(make, trials):
        def obj(tr):
            ag = make(tr)
            ob, m = E.score(E.total(E.run(v, ag, cfg)[0] for v in TV), B, "goal")
            return m["un_red"] + lam * m["sig"] if ob[0] else -1 + ob[1]
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=j["seed"]))
        st.optimize(obj, n_trials=trials)
        out["params"], out["best"] = st.best_params, st.best_value
        return make(optuna.trial.FixedTrial(st.best_params))
    if nm == "a3":
        ag = Rule(z, z, z)
    elif nm == "stay":
        ag = Rule({a: 999.0 for a in z}, z, z)
    elif nm == "a3_ban":                      # 3 dB + 최근 30초 안에 떠난 셀로는 안 돌아감
        ag = Rule(z, z, {a: 999.0 for a in z})
    elif nm == "rule_one":                    # 이동수단 구분 없이 값 3개만
        def mk(tr):
            e, w, r = tr.suggest_float("extra", 0, 10), tr.suggest_float("ttt", 0, 15), tr.suggest_float("recent", 0, 20)
            return Rule({a: e for a in z}, {a: w for a in z}, {a: r for a in z})
        ag = tune(mk, 100)
    elif nm == "rule_act":
        ag = tune(lambda tr: Rule(*({a: tr.suggest_float(f"{p}_{a}", 0, hi) for a in z} for p, hi in (("extra", 10), ("ttt", 15), ("recent", 20)))), 250)
    elif nm == "thr_one":                     # rule_one은 대기 시간이 정확히 0인 값을 못 골라 항상 한 박자 늦었음 → 정수 초(0 포함)로 다시
        def mk(tr):
            e, w, r = tr.suggest_float("extra", 0, 10), tr.suggest_int("ttt", 0, 10), tr.suggest_float("recent", 0, 20)
            return Rule({a: e for a in z}, {a: w for a in z}, {a: r for a in z})
        ag = tune(mk, 100)
    elif nm == "thr_act":                     # 수단별 값 3개씩: 점수(불필요 감소 + 0.2 × 신호 변화)가 수단별 합이라 따로 고를 수 있음
        P_ = ({}, {}, {})
        for a in C.ACTS:
            vs = [v for v in TV if v.act == a]
            if not vs:
                for q in P_:
                    q[a] = 0.0
                continue

            def ob(tr):
                x = tr.suggest_float("extra", 0, 10), tr.suggest_int("ttt", 0, 10), tr.suggest_float("recent", 0, 20)
                T = E.total(E.run(v, Rule(*({a: y} for y in x)), cfg)[0] for v in vs)
                return -T["un"] / B["un"] + E.SCORE_DB * (T["rsrp_w"] - T["serv_w"]) / B["w"]
            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=j["seed"]))
            st.optimize(ob, n_trials=80)
            for q, n_ in zip(P_, ("extra", "ttt", "recent")):
                q[a] = st.best_params[n_]
        ag = Rule(*P_)
        out["params"] = dict(zip(("extra", "ttt", "recent"), P_))
    elif nm == "avg_one":
        def mk(tr):
            e, w, r = tr.suggest_float("extra", -3, 10), tr.suggest_float("win", 0, 60), tr.suggest_float("recent", 0, 20)
            return AvgRule({a: e for a in z}, {a: w for a in z}, {a: r for a in z})
        ag = tune(mk, 100)
    elif nm == "avg_act":
        ag = tune(lambda tr: AvgRule(*({a: tr.suggest_float(f"{p}_{a}", lo, hi) for a in z} for p, lo, hi in (("extra", -3, 10), ("win", 0, 60), ("recent", 0, 20)))), 250)
    elif nm.startswith("pred"):
        T = pred_arr(k, "tgt", nm[4:])
        ag = tune(lambda tr: PredRule(T, tr.suggest_float("P", 0.2, 0.9), tr.suggest_float("G", -2, 6)), 80)
    out.update(test=rj({v.name: E.run(v, ag, cfg)[0] for v in G["test"]}), net=rj(D.net_totals(k, G["test"])), sec=round(time.time() - t0, 1))
    return out


def run_job(j):
    try:
        return run_base(j) if j["mode"] == "base" else run_policy(j)
    except Exception:
        return dict(j, error=traceback.format_exc())


# ── 작업 목록 ─────────────────────────────────────────────────────────────

def best_hp(k, pol, src=None):
    rows = [r for r in C.read_jsonl((src or POL) / "hp.jsonl") if r["k"] == k and r["policy"] == pol and "error" not in r]
    if not rows:
        return HPS[pol][1]
    g = {}
    for r in rows:
        g.setdefault(json.dumps(r["hp"], sort_keys=True), []).append(r["info"]["best_val"])
    return json.loads(max(g, key=lambda h: (np.mean([v[0] for v in g[h]]), np.mean([v[1] for v in g[h]]), np.mean([v[2] for v in g[h]]))))


MAIN = ["A", "M", "C", "Ddw", "B10", "B20", "B30", "Bdw", "Bac", "T10", "T20", "T30", "Tdw", "Tac", "CTac", "Sac", "MDdw", "MTdw", "MTac", "MCTac"]
WS = (0.05, 0.1, 0.3, 0.5, 1.0)
REW = [("goal", w) for w in WS] + [("ho", 1.0), ("neg", 1.0), ("signal", 1.0), ("old", 1.0)]


def jobs(a):
    J, F, PS, SD = [], a.folds, a.policies, range(a.seed0, a.seed0 + a.seeds)
    src = (C.BASE_OUT / "c3" / "policy")
    if a.mode == "base":
        return [dict(mode="base", k=k, name=n, seed=0) for n in ("rule_act", "pred30", "pred20", "pred10", "predac", "rule_one", "a3", "a3_ban", "stay", "avg_one", "avg_act", "thr_one", "thr_act", *(f"{n}@{w}" for n in ("thr_one", "predac") for w in WS)) for k in F]
    hp = {(k, p): best_hp(k, p, src) for k in F for p in PS} if a.mode != "hp" else {}
    J0 = lambda k, p, s, **q: dict(dict(mode=a.mode, k=k, policy=p, config="A", hp=hp.get((k, p)), seed=s, epochs=a.epochs, reward="goal", w=W0), **q)
    for s in SD:
        for k in F:
            for p in PS:
                if a.mode == "hp":
                    J += [J0(k, p, s, hp=h) for h in HPS[p]]
                elif a.mode == "wsel":                # 신호 비중 고르기 (구성 A, 검증 점수로만)
                    J += [J0(k, p, s, w=w) for w in a.ws]
                elif a.mode == "main":
                    J += [J0(k, p, s, config=c, save=a.save_all or c in ("A", "M", "Ddw", "Tac", "MCTac")) for c in (a.configs or MAIN)]
                elif a.mode == "reward":
                    J += [J0(k, p, s, reward=r, w=w, slam=lam_of(w) if r == "goal" else None) for r, w in REW]
                elif a.mode == "oracle":
                    J += [J0(k, p, s, config=c) for c in ("OS10", "OS30", "OT10", "OT30")]
                elif a.mode == "lite":
                    J += [J0(k, p, s, hp=dict(hidden=h, lr=hp[(k, p)]["lr"])) for h in (4, 8, 16, 32, 128)]
                elif a.mode == "corr":
                    J += [J0(k, p, s, corr=C.CORR)]
                elif a.mode == "only":
                    J += [J0(k, p, s, data="new")] + ([J0(k, p, s, data="ktx"), J0(k, p, s, data="noktx")] if k in (1, 4) else [])
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--policies", nargs="+", default=["dqn", "ppo", "sac"])
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--ws", type=float, nargs="+", default=[0.1, 0.17, 0.3, 0.5, 1.0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save_all", action="store_true", help="모델 가중치를 모두 저장 (판단 추적용)")
    a = ap.parse_args()
    path = POL / f"{a.out or a.mode}.jsonl"
    J, done = jobs(a), {r["id"] for r in C.read_jsonl(path) if "error" not in r}
    for j in J:
        j["id"] = hashlib.sha1(json.dumps({q: v for q, v in j.items() if q != "id"}, sort_keys=True).encode()).hexdigest()[:16]
    todo = [j for j in J if j["id"] not in done][: a.limit]
    print(f"[{a.mode}] 전체 {len(J)} 이번 {len(todo)}", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(run_job, j) for j in todo]), 1):
            r = f.result()
            C.append_jsonl(path, r)
            if "error" in r:
                bad += 1
                print("실패", r["error"].splitlines()[-1], flush=True)
            if n % 25 == 0 or n == len(todo):
                el = (time.time() - t0) / 60
                print(f"  {n}/{len(todo)} {el:.1f}분, 남은 {el / n * (len(todo) - n):.0f}분", flush=True)
    print(f"끝 {a.mode} {(time.time() - t0) / 60:.1f}분 실패 {bad}", flush=True)


if __name__ == "__main__":
    main()

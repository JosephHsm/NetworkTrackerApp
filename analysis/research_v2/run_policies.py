"""3단계 실행기: 기준선 · 전체 조합 탐색(7-1절) · 주 실험(7절) · 보조 실험 · 확장 S2 · 최종 검증.

python -B analysis/research_v2/run_policies.py --mode baselines            # 실제 망·고정 A3·자동 최적 규칙·표 Q (S1, S2)
python -B analysis/research_v2/run_policies.py --mode hp                   # A 구성에서 정책 설정 고르기 (전체 조합용 고정값)
python -B analysis/research_v2/run_policies.py --mode grid  --seeds 2      # 72구성 × 5분할 × 시드 2
python -B analysis/research_v2/run_policies.py --mode main  --seeds 5      # A·B·C·D × 정책 2 (대표 예측기)
python -B analysis/research_v2/run_policies.py --mode aux                  # 대표 교체 · G2·G3 · 직접 읽기(E) · 표 Q+위험 · 핑퐁 벌점 2·8
python -B analysis/research_v2/run_policies.py --mode s2                   # A-S2 · D-S2
공통 옵션: --folds, --workers, --epochs, --trials, --dry (작업 목록만)
결과: analysis_output/research_v2/policy/{mode}.jsonl (작업마다 한 줄, 중단 후 다시 돌리면 끝난 작업은 건너뜀)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E
import predictors as P
import prep
import rules

POL = C.OUT / "policy"
HP_DQN = [dict(hidden=h, lr=lr) for h in (64, 128) for lr in (3e-4, 1e-3)]
HP_PPO = [dict(hidden=h, lr=lr) for h in (64, 128) for lr in (1e-4, 3e-4)]
_G = {}


def stage0_fixed():
    p = C.OUT / "stage0" / "stage0.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["fixed"]
    return dict(g2_offset=0.0, sinr_model="lgbm")


def ctx_k(k):
    """작업자 프로세스 안에서 묶음 k 준비물 (프로세스마다 한 번)"""
    if k not in _G:
        if "ss" not in _G:
            _G["ss"] = C.load_sessions()
            _G["fold"] = C.make_folds(_G["ss"])
        ss, fold = _G["ss"], _G["fold"]
        tabs = prep.sinr_tables(ss, fold, k)
        tr_folds, v = C.split(fold, k)
        by = {s.name: s for s in ss}
        _G[k] = dict(ss=ss, fold=fold, tabs=tabs,
                     train=[by[n] for n in C.names_in(fold, [j for j in tr_folds if j != v])],
                     val=[by[n] for n in C.names_in(fold, v)],
                     trainval=[by[n] for n in C.names_in(fold, tr_folds)],
                     test=[by[n] for n in C.names_in(fold, k)])
    return _G[k]


def bank(stage, name, k):
    import policy as PO
    key = ("bank", stage, name, k)
    if key not in _G:
        _G[key] = PO.Bank(stage, name, k, ctx_k(k)["fold"])
    return _G[key]


def cfg_of(job):
    fx = stage0_fixed()
    return E.EnvCfg(hold=job.get("hold", "G1"), g2_offset=fx["g2_offset"], space=job.get("space", "S1"),
                    pp_extra=job.get("pp_extra", E.PEN_PP), a3_db=FREE_GATE if job.get("gate") == "free" else C.A3_DB)


FREE_GATE = -99.0    # 후보 기준을 푼 실행: 같은 주파수 이웃이 보이기만 하면 정책에 묻는다
FREE_EXTRA_LO = -13.0  # 자동 최적 규칙: 3 dB − 13 = −10 dB까지 일찍 옮기는 문턱도 탐색


class MarginLog:
    """평가 때 결정마다 (이웃−지금 셀 dB 차이, 행동)을 기록 → 모델이 찾은 '옮기는 기준' 추정"""

    def __init__(self, ag):
        self.ag, self.log = ag, []

    def reset(self, s):
        if hasattr(self.ag, "reset"):
            self.ag.reset(s)

    def idle(self, i):
        if hasattr(self.ag, "idle"):
            self.ag.idle(i)

    def act(self, c):
        a = self.ag.act(c)
        if c.mask[1]:
            self.log.append((int(round(max(min(c.margin, 20), -15))), int(a == 1)))
        return a


def evaluate_logged(ag, sessions, cfg, tabs):
    import policy as PO
    if hasattr(ag, "train"):
        ag.train = False
    lg = MarginLog(ag)
    rep = E.Replay(cfg)
    out = {s.name: rep.run(s, lg, tabs[s.name])[0] for s in sessions}
    if hasattr(ag, "train"):
        ag.train = True
    hist = {}
    for m, a in lg.log:
        h = hist.setdefault(m, [0, 0])
        h[0] += 1
        h[1] += a
    return out, {str(k): v for k, v in sorted(hist.items())}


def job_id(job):
    return hashlib.sha1(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


def _tot_json(d):
    return {n: {k: round(float(v), 4) for k, v in T.items()} for n, T in d.items()}


# ── 기준선 ───────────────────────────────────────────────────────────────

def run_baseline(job):
    import optuna
    import policy as PO
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    k, space, trials = job["k"], job.get("space", "S1"), job.get("trials", 200)
    G = ctx_k(k)
    cfg = cfg_of(job)
    tabs = G["tabs"]
    out = dict(job)
    base_test = PO.network_totals(G["test"], cfg, tabs)
    out["network_test"] = _tot_json(base_test)
    t0 = time.time()
    name = job["baseline"]
    if name == "network":
        out["test"] = out["network_test"]
    elif name == "a3":
        ag = rules.a3_fixed()
        out["test"] = _tot_json(PO.evaluate(ag, G["test"], cfg, tabs))
    elif name == "rule":
        B = E.total(PO.network_totals(G["trainval"], cfg, tabs).values())
        rep = E.Replay(cfg)

        def obj(tr):
            ag = rules.RuleAgent(rules.suggest_rule(tr, space, FREE_EXTRA_LO if job.get("gate") == "free" else 0.0))
            T = E.total(rep.run(s, ag, tabs[s.name])[0] for s in G["trainval"])
            ob, v = E.score(T, B, space)
            tr.set_user_attr("v", {kk: v[kk] for kk in ("ho_red", "pp_red", "weak_delta_pp", "rsrp_loss", "sinr_loss")})
            return (ob[2] if ob[0] else -1.0 + ob[1])
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=job.get("seed", 0)))
        st.optimize(obj, n_trials=trials)
        fr = optuna.trial.FixedTrial(st.best_params)
        params = rules.suggest_rule(fr, space, FREE_EXTRA_LO if job.get("gate") == "free" else 0.0)
        out["params"] = params
        out["search"] = [dict(value=t.value, **t.user_attrs.get("v", {})) for t in st.trials]
        te, out["margins"] = evaluate_logged(rules.RuleAgent(params), G["test"], cfg, tabs)
        out["test"] = _tot_json(te)
    elif name in ("tableq", "tableq_risk"):
        risk = bank(1, job["risk"], k) if name == "tableq_risk" else None
        col = PO.Ctxs(risk)
        rep = E.Replay(cfg)
        for s in G["train"]:
            rep.run(s, col, tabs[s.name])

        def obj(tr):
            nb = {v: tr.suggest_int(f"bins_{v}", 3, 7) for v in ("margin", "dwell", "ho30")}
            edges = {v: PO.quantile_edges(col.vals[v], nb[v]) for v in nb}
            if risk is not None:
                edges["risk"] = PO.quantile_edges(col.vals["risk"], 3)
            hp = dict(alpha=tr.suggest_float("alpha", 0.02, 0.3, log=True), eps=tr.suggest_float("eps", 0.05, 0.3))
            spec = PO.InputSpec(risk_bank=risk)
            ag, info = PO.train_policy("tableq", spec, cfg, G["train"], G["val"], tabs, hp, job.get("seed", 0),
                                       epochs=job.get("epochs_q", 15), table_edges=edges)
            tr.set_user_attr("info", dict(best_val=info["best_val"], lam=info["lam_at_best"]))
            tr.set_user_attr("agent_Q", None)
            ob = info["best_val"]
            _G["_tq"] = _G.get("_tq", {})
            _G["_tq"][tr.number] = ag
            return ob[2] if ob[0] else -1.0 + ob[1]
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=job.get("seed", 0)))
        st.optimize(obj, n_trials=trials)
        ag = _G["_tq"][st.best_trial.number]
        _G["_tq"] = {}
        out["params"] = st.best_params
        out["search"] = [dict(value=t.value) for t in st.trials]
        out["states"] = len(ag.Q)
        te, out["margins"] = evaluate_logged(ag, G["test"], cfg, tabs)
        out["test"] = _tot_json(te)
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


# ── 정책 ────────────────────────────────────────────────────────────────

def spec_of(job, k):
    import policy as PO
    risk = bank(1, job["risk"], k) if job.get("risk") else None
    sig = bank(2, job["signal"], k) if job.get("signal") else None
    return PO.InputSpec(risk, sig, seq=job.get("config") == "E")


def run_policy(job):
    import policy as PO
    k = job["k"]
    G = ctx_k(k)
    cfg = cfg_of(job)
    spec = spec_of(job, k)
    ag, info = PO.train_policy(job["policy"], spec, cfg, G["train"], G["val"], G["tabs"], job["hp"], job["seed"],
                               epochs=job.get("epochs", 30))
    t0 = time.time()
    test, margins = evaluate_logged(ag, G["test"], cfg, G["tabs"])
    base = PO.network_totals(G["test"], cfg, G["tabs"])
    out = dict(job)
    out.update(info=info, test=_tot_json(test), network_test=_tot_json(base), eval_s=round(time.time() - t0, 1),
               margins=margins)
    obj, v = E.score(E.total(test.values()), E.total(base.values()), cfg.space)
    out["test_summary"] = {kk: v[kk] for kk in ("ho_red", "pp_red", "weak_delta_pp", "rsrp_loss", "sinr_loss", "sinr_le0_delta_pp")}
    return out


def run_job(job):
    try:
        if job["mode"] == "baselines":
            return run_baseline(job)
        return run_policy(job)
    except Exception:
        return dict(job, error=traceback.format_exc())


# ── 작업 목록 ─────────────────────────────────────────────────────────────

def reps(stage):
    p = C.OUT / "pred" / f"stage{stage}_summary.json"
    if not p.exists():
        raise SystemExit(f"{p} 없음: run_predictors.py 먼저")
    return {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8"))["representatives"].items()}


def chosen_hp(k, policy, space="S1", tag=""):
    rows = [r for r in C.read_jsonl(POL / f"hp{tag}.jsonl") if r["k"] == k and r["policy"] == policy and "error" not in r
            and r.get("space", "S1") == space]
    if not rows:
        return (HP_DQN if policy == "dqn" else HP_PPO)[0]
    best = max(rows, key=lambda r: tuple(r["info"]["best_val"][:2]) + (r["info"]["best_val"][2] or -9,))
    return best["hp"]


def jobs_for(a):
    J = []
    folds = a.folds
    if a.mode == "baselines":
        for k in folds:
            for space in ("S1", "S2"):
                for b in ("network", "a3", "rule", "tableq"):
                    if space == "S2" and b == "tableq":
                        continue
                    J.append(dict(mode="baselines", k=k, space=space, baseline=b, trials=a.trials, seed=0))
    elif a.mode == "hp":
        for k in folds:
            for pol, hps in (("dqn", HP_DQN), ("ppo", HP_PPO)):
                for hp in hps:
                    J.append(dict(mode="hp", k=k, policy=pol, config="A", hp=hp, seed=0, epochs=a.epochs))
    elif a.mode == "grid":
        r1, r2 = P.STAGE1, P.STAGE2
        for k in folds:
            for pol in ("dqn", "ppo"):
                hp = chosen_hp(k, pol, tag=a.tag)
                combos = [("A", None, None)] + [("B", None, s) for s in r2] + [("C", r, None) for r in r1] + \
                         [("D", r, s) for r in r1 for s in r2]
                for cfgn, r, s in combos:
                    for seed in range(a.seeds):
                        J.append(dict(mode="grid", k=k, policy=pol, config=cfgn, risk=r, signal=s, hp=hp,
                                      seed=seed, epochs=a.epochs))
    elif a.mode in ("main", "aux", "s2"):
        R1, R2 = reps(1), reps(2)
        for k in folds:
            rr, ss_ = R1[k]["representative"], R2[k]["representative"]
            r2nd, s2nd = R1[k]["second"], R2[k]["second"]
            if s2nd == "persist":
                s2nd = next((n for n in R2[k]["rank"] if n not in ("persist", ss_)), s2nd)
            for pol in ("dqn", "ppo"):
                hp = chosen_hp(k, pol, tag=a.tag)
                base = dict(k=k, policy=pol, hp=hp, epochs=a.epochs)
                if a.mode == "main":
                    for cfgn, r, s in (("A", None, None), ("B", None, ss_), ("C", rr, None), ("D", rr, ss_)):
                        for seed in range(a.seeds):
                            J.append(dict(base, mode="main", config=cfgn, risk=r, signal=s, seed=seed))
                elif a.mode == "aux":
                    for seed in range(a.seeds):
                        for cfgn, r, s in (("B", None, s2nd), ("C", r2nd, None), ("D", r2nd, s2nd)):
                            J.append(dict(base, mode="aux", aux="second", config=cfgn, risk=r, signal=s, seed=seed))
                        for hold in ("G2", "G3"):
                            for cfgn, r, s in (("A", None, None), ("B", None, ss_), ("C", rr, None), ("D", rr, ss_)):
                                J.append(dict(base, mode="aux", aux=hold, hold=hold, config=cfgn, risk=r, signal=s, seed=seed))
                        J.append(dict(base, mode="aux", aux="E", config="E", risk=None, signal=None, seed=seed))
                        for ppx in (2.0, 8.0):
                            J.append(dict(base, mode="aux", aux=f"pp{int(ppx)}", pp_extra=ppx, config="D", risk=rr,
                                          signal=ss_, seed=seed))
                else:
                    hp2 = chosen_hp(k, pol, "S2", a.tag)
                    for seed in range(a.seeds):
                        J.append(dict(base, hp=hp2, mode="s2", space="S2", config="A", risk=None, signal=None, seed=seed))
                        J.append(dict(base, hp=hp2, mode="s2", space="S2", config="D", risk=rr, signal=ss_, seed=seed))
            if a.mode == "aux":
                J.append(dict(mode="baselines", aux="tableq_risk", k=k, baseline="tableq_risk", risk=rr,
                              trials=a.trials, seed=0, space="S1"))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["baselines", "hp", "grid", "main", "aux", "s2"])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(C.N_FOLDS)))
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N개 작업만 (시간 측정용)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--gate", choices=["3", "free"], default="3", help="free: 3 dB 후보 기준을 풀고 모델이 찾게 함")
    a = ap.parse_args()
    if a.seeds is None:
        a.seeds = {"grid": 2}.get(a.mode, 5)
    a.tag = "_free" if a.gate == "free" else ""
    J = jobs_for(a)
    if a.gate == "free":
        for j in J:
            j["gate"] = "free"
        if a.mode == "baselines":       # 실제 망·고정 A3는 후보 기준과 무관 (A3는 3 dB 그대로가 정의)
            J = [j for j in J if j["baseline"] not in ("network", "a3")]
    path = POL / f"{a.mode}{a.tag}.jsonl"
    done = {r["id"] for r in C.read_jsonl(path) if "error" not in r}
    todo = []
    for j in J:
        j["id"] = job_id({k: v for k, v in j.items() if k != "id"})
        if j["id"] not in done:
            todo.append(j)
    if a.limit:
        todo = todo[: a.limit]
    print(f"[{a.mode}] 전체 {len(J)}  끝남 {len(J) - len([j for j in J if j['id'] not in done])}  이번 {len(todo)}  동시 {a.workers}", flush=True)
    if a.dry or not todo:
        return
    ss = C.load_sessions()
    prep.prepare_all(ss, C.make_folds(ss), stages=())
    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for f in as_completed(futs):
            r = f.result()
            n += 1
            C.append_jsonl(path, r)
            el = time.time() - t0
            eta = el / n * (len(todo) - n)
            if "error" in r:
                print(f"  실패 {r.get('baseline') or r.get('config')} k{r['k']}: {r['error'].splitlines()[-1]}", flush=True)
            else:
                tag = r.get("baseline") or f"{r['policy']}-{r['config']}-{r.get('risk')}-{r.get('signal')}-s{r['seed']}"
                ts = r.get("test_summary")
                extra = f"HO{ts['ho_red']:+.0%} PP{ts['pp_red']:+.0%} 약{ts['weak_delta_pp']:+.2f} 손실{ts['rsrp_loss']:+.2f}" if ts else ""
                print(f"  [{n}/{len(todo)}] k{r['k']} {tag} {extra}  ({el / 60:.1f}분, 남은 {eta / 60:.0f}분)", flush=True)
    print(f"끝 {(time.time() - t0) / 60:.1f}분 → {path}")


if __name__ == "__main__":
    main()

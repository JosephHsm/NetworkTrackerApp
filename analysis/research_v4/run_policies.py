"""4차 실행기 (3차 run_policies.py 복사 + --mode v4).

python -B analysis/research_v4/run_policies.py --mode v4 --workers 20
  모델 3개(DQN·PPO·SAC) × 구성 A × 보상 6개(ho·neg·combo w=0.5/1/2·signal) × 5묶음 × 시드 0.
  학습 = 기존 5초 데이터 + 새 데이터 학습 묶음, 검증·평가 = 새 데이터 묶음. 결정 1초 간격(dec_s).
  설정(hidden·lr)은 3차 설정 고르기 결과(research_v3/c3/policy/hp.jsonl)에서 모델별로 가장 많이 뽑힌 값.
결과: analysis_output/research_v4/c3/policy/v4.jsonl

RV4_H=20 python -B analysis/research_v4/run_policies.py --mode v4oracle --workers 20
  진단 ①: 구성 O = 구성 B 자리에 예측 대신 실제 h초 뒤 값(답). 예측이 완벽할 때의 상한선. 결과 policy/v4oracle_h{H}.jsonl

python -B analysis/research_v4/run_policies.py --mode v4tgt --workers 20      (먼저 targets.py)
  ②·③: 목표 맞춘 예측(부정적 HO 확률·30초 평균 이득·지금 셀 사라질 확률)을 연결하는 방식 비교. 보상 combo w=1 기준.
    tgt_rule : 예측만으로 판단하는 규칙 (p_neg < P 그리고 이득 > G면 옮김, P·G는 검증 묶음에서 고름) — 판단 모델 없음
    tgt_gate : 같은 P·G를 게이트로 두고 그 안에서 판단 모델이 고름
    tgt_in   : 세 예측값을 입력에 넣기 (지금까지 방식)
    tgt_shape: 학습할 때 부정적 HO 벌점을 30초 뒤 판정 대신 옮기는 순간 "예측 확률 × 5"로 바로 줌 (평가는 실제 판정)
  결과: policy/v4tgt.jsonl

RV4_H=20 python -B analysis/research_v4/run_policies.py --mode v4pred --workers 20
  피드백 5번: 구성 B(2단계 LightGBM 예측, 예측 범위 RV4_H초) × 보상 ho·combo w=1 × 모델 3 × 5묶음.
  먼저 같은 RV4_H로 run_predictors.py --stage 2 --models persist lgbm 를 돌려 둔다.
  결과: policy/v4pred_h{RV4_H}.jsonl (구성 A는 v4.jsonl의 같은 보상과 비교)

아래는 3차 설명 (경로만 research_v4로 바뀜):

python -B analysis/research_v3/run_policies.py --mode baselines   # 실제 망 · A3 3 dB · 값 맞춘 A3 (S1, S2)
python -B analysis/research_v3/run_policies.py --mode hp          # 예측 없음(A) 구성에서 설정 고르기: 3모델 × 후보 4
python -B analysis/research_v3/run_policies.py --mode main        # A·B·C·D × Double DQN·PPO·SAC × 5회차 × 반복 5
python -B analysis/research_v3/run_policies.py --mode aux         # 2단계 방법 비교 · SINR 벌점
python -B analysis/research_v3/run_policies.py --mode s2          # 다른 주파수 이동 (참고용)
python -B analysis/research_v3/run_policies.py --mode seq --seeds 3  # 판단 모델에 60초 시계열 직접 입력 (구성 A·D)
python -B analysis/research_v3/run_policies.py --mode corr        # 보정값 민감도 (RV3_CORR=0/2/4/5로 실행, 설정은 --hp_from c3)
결과: analysis_output/research_v3/<보정값>/policy/{mode}.jsonl (aux는 aux_runs.jsonl, 작업마다 한 줄, 중단 후 다시 돌리면 끝난 작업은 건너뜀)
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
HP_SAC = [dict(hidden=h, lr=lr) for h in (64, 128) for lr in (3e-4, 1e-3)]
HPS = dict(dqn=HP_DQN, ppo=HP_PPO, sac=HP_SAC)
POLS = ("dqn", "ppo", "sac")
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
    return E.EnvCfg(hold="G1", space=job.get("space", "S1"), pp_extra=job.get("pp_extra", E.PEN_PP),
                    sinr_pen=bool(job.get("sinr_pen", False)),
                    reward=job.get("reward", "ho"), w_sig=job.get("w_sig", 1.0), dec_s=job.get("dec_s", 1.0),
                    a3_db=FREE_GATE if job.get("gate") == "free" else C.A3_DB)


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
    elif name in ("tableq", "tableq_risk"):   # 3차에서는 쓰지 않음 (2차 코드 보존)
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
    if job.get("signal") == "oracle":           # 4차 진단 ①: 실제 미래 값
        sig = PO.OracleSignal(job.get("h", C.H))
    else:
        sig = bank(2, job["signal"], k) if job.get("signal") else None
    tgt = tbank(k) if job.get("tgt_in") else None
    return PO.InputSpec(risk, sig, seq=bool(job.get("seq", False)), tgt_bank=tgt)


def tbank(k):
    import targets as TG
    key = ("tbank", k)
    if key not in _G:
        _G[key] = TG.TargetBank(k, ctx_k(k)["fold"])
    return _G[key]


GATE_P = (0.3, 0.4, 0.5, 0.6, 0.7)
GATE_G = (0.0, 2.0, 4.0)


class MoveAll:
    """예측 규칙용: 게이트를 통과한 후보가 있으면 늘 옮김"""

    def act(self, c):
        return 1 if c.mask[1] else 0


def gate_of(k, P_, G_):
    tb = tbank(k)
    return lambda c: (lambda v: v[0] < P_ and v[1] > G_)(tb(c))


def pick_gate(job, k):
    """검증 묶음에서 예측 규칙(게이트 + 늘 옮김)의 P·G 고르기 (combo 효용 기준)"""
    import policy as PO
    G = ctx_k(k)
    best = None
    for P_ in GATE_P:
        for G_ in GATE_G:
            cfg = cfg_of(dict(job, reward="combo"))
            cfg.gate = gate_of(k, P_, G_)
            Tv = E.total(PO.evaluate(MoveAll(), G["val"], cfg, G["tabs"]).values())
            Bv = E.total(PO.network_totals(G["val"], cfg, G["tabs"]).values())
            obj, v = E.score(Tv, Bv, cfg.space, reward="combo")
            key = (obj[0], obj[1], obj[2])
            if best is None or key > best[0]:
                best = (key, P_, G_)
    return best[1], best[2]    # 3차: 판단 모델은 지금 상태 요약값 + 1·2단계 예측 (시계열 입력은 학습 시간이 7~9배라 뺌)


def run_policy(job):
    import policy as PO
    k = job["k"]
    G = ctx_k(k)
    cfg = cfg_of(job)
    spec = spec_of(job, k)
    var = job.get("variant")
    extra = {}
    if var in ("tgt_rule", "tgt_gate"):
        P_, G_ = pick_gate(job, k)
        cfg.gate = gate_of(k, P_, G_)
        extra["gate"] = dict(p_max=P_, gain_min=G_)
    if var == "tgt_shape":
        tb = tbank(k)
        cfg.neg_pred = lambda c: tb(c)[0]
    if var == "tgt_rule":
        ag, info = MoveAll(), {}
    else:
        ag, info = PO.train_policy(job["policy"], spec, cfg, G["train"], G["val"], G["tabs"], job["hp"], job["seed"],
                                   epochs=job.get("epochs", 30))
    if var == "tgt_shape":      # 평가는 실제 부정적 판정 기준 (보상 방식만 combo로 되돌림, 학습된 모델은 그대로)
        cfg.reward = "combo"
    t0 = time.time()
    test, margins = evaluate_logged(ag, G["test"], cfg, G["tabs"])
    base = PO.network_totals(G["test"], cfg, G["tabs"])
    out = dict(job)
    out.update(info=info, test=_tot_json(test), network_test=_tot_json(base), eval_s=round(time.time() - t0, 1),
               margins=margins, **extra)
    obj, v = E.score(E.total(test.values()), E.total(base.values()), cfg.space)
    out["test_summary"] = {kk: v[kk] for kk in ("ho_red", "pp_red", "neg_red", "weak_delta_pp", "rsrp_loss", "sinr_loss", "sinr_le0_delta_pp", "ho", "neg", "forced", "decisions")}
    out["test_pass"] = bool(obj[0])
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
    p = C.OUT / f"pred_h{C.H:g}" / f"stage{stage}_summary.json"
    if not p.exists():
        raise SystemExit(f"{p} 없음: run_predictors.py 먼저")
    return {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8"))["representatives"].items()}


def chosen_hp(k, policy, space="S1", tag="", hp_from=None):
    pol_dir = (C.BASE_OUT / hp_from / "policy") if hp_from else POL
    rows = [r for r in C.read_jsonl(pol_dir / f"hp{tag}.jsonl") if r["k"] == k and r["policy"] == policy and "error" not in r
            and r.get("space", "S1") == space]
    if not rows:
        return HPS[policy][0]
    best = max(rows, key=lambda r: tuple(r["info"]["best_val"][:2]) + (r["info"]["best_val"][2] or -9,))
    return best["hp"]


V3_HP = C.ROOT / "analysis_output" / "research_v3" / "c3" / "policy" / "hp.jsonl"
V4_REWARDS = [("ho", None), ("neg", None), ("combo", 0.5), ("combo", 1.0), ("combo", 2.0), ("signal", None)]


def v3_hp(policy):
    """3차 설정 고르기에서 묶음별로 뽑힌 설정 중 가장 많이 뽑힌 것 (4차는 묶음 구성이 달라 묶음별 값을 그대로 못 씀)"""
    import collections
    rows = [r for r in C.read_jsonl(V3_HP) if r["policy"] == policy and "error" not in r and r.get("space", "S1") == "S1"]
    best = {}
    for r in rows:
        key = tuple(r["info"]["best_val"][:2]) + (r["info"]["best_val"][2] or -9,)
        if r["k"] not in best or key > best[r["k"]][0]:
            best[r["k"]] = (key, r["hp"])
    if not best:
        return HPS[policy][0]
    cnt = collections.Counter(json.dumps(h, sort_keys=True) for _, h in best.values())
    return json.loads(cnt.most_common(1)[0][0])


def jobs_for(a):
    J = []
    folds = a.folds
    if a.mode == "v4":
        for k in folds:
            for pol in a.policies:
                hp = v3_hp(pol)
                for rw, w in V4_REWARDS:
                    j = dict(mode="v4", k=k, policy=pol, config="A", risk=None, signal=None, hp=hp, seed=0,
                             epochs=a.epochs, reward=rw, dec_s=1.0)
                    if w is not None:
                        j["w_sig"] = w
                    J.append(j)
        return J
    if a.mode == "v4tgt":
        for k in folds:
            J.append(dict(mode="v4tgt", k=k, variant="tgt_rule", policy="rule", config="T", hp={}, seed=0,
                          reward="combo", w_sig=1.0, dec_s=1.0))
            for pol in a.policies:
                hp = v3_hp(pol)
                base = dict(mode="v4tgt", k=k, policy=pol, hp=hp, seed=0, epochs=a.epochs, w_sig=1.0, dec_s=1.0,
                            risk=None, signal=None)
                J.append(dict(base, variant="tgt_gate", config="A", reward="combo"))
                J.append(dict(base, variant="tgt_in", config="T", tgt_in=True, reward="combo"))
                J.append(dict(base, variant="tgt_shape", config="A", reward="combo_pred"))
        return J
    if a.mode == "v4oracle":     # 진단 ①: 구성 B와 같은 자리에 예측 대신 실제 미래 값
        for k in folds:
            for pol in a.policies:
                hp = v3_hp(pol)
                for rw, w in (("ho", None), ("combo", 1.0)):
                    j = dict(mode="v4oracle", k=k, policy=pol, config="O", risk=None, signal="oracle", h=C.H, hp=hp,
                             seed=0, epochs=a.epochs, reward=rw, dec_s=1.0)
                    if w is not None:
                        j["w_sig"] = w
                    J.append(j)
        return J
    if a.mode == "v4pred":
        for k in folds:
            for pol in a.policies:
                hp = v3_hp(pol)
                for rw, w in (("ho", None), ("combo", 1.0)):
                    j = dict(mode="v4pred", k=k, policy=pol, config="B", risk=None, signal="lgbm", h=C.H, hp=hp, seed=0,
                             epochs=a.epochs, reward=rw, dec_s=1.0)
                    if w is not None:
                        j["w_sig"] = w
                    J.append(j)
        return J
    if a.mode == "baselines":
        for k in folds:
            for space in ("S1", "S2"):
                for b in ("network", "a3", "rule"):
                    J.append(dict(mode="baselines", k=k, space=space, baseline=b, trials=a.trials, seed=0))
    elif a.mode == "hp":
        for k in folds:
            for pol in POLS:
                for hp in HPS[pol]:
                    J.append(dict(mode="hp", k=k, policy=pol, config="A", hp=hp, seed=0, epochs=a.epochs))
    elif a.mode == "grid":      # 모든 조합: 1단계 5개 × 2단계 7개 (+ 각각만, 예측 없음) = 48구성
        for k in folds:
            for pol in a.policies:
                hp = chosen_hp(k, pol, tag=a.tag, hp_from=a.hp_from)
                combos = [("A", None, None)] + [("B", None, x) for x in P.STAGE2] + [("C", r, None) for r in P.STAGE1] +                          [("D", r, x) for r in P.STAGE1 for x in P.STAGE2]
                for cfgn, r, x in combos:
                    for seed in range(a.seeds):
                        J.append(dict(mode="grid", k=k, policy=pol, config=cfgn, risk=r, signal=x, hp=hp,
                                      seed=seed, epochs=a.epochs))
    elif a.mode == "seq":       # 판단 모델에 60초 시계열을 직접 넣으면? (구성 A·D, 주 실험과 같은 설정·대표 예측기)
        R1, R2 = reps(1), reps(2)
        for k in folds:
            rr, sg = R1[k]["representative"], R2[k]["representative"]
            for pol in a.policies:
                hp = chosen_hp(k, pol, tag=a.tag, hp_from=a.hp_from)
                for cfgn, r, sgn in (("A", None, None), ("D", rr, sg)):
                    for seed in range(a.seeds):
                        J.append(dict(k=k, policy=pol, hp=hp, epochs=a.epochs, mode="seq", seq=True,
                                      config=cfgn, risk=r, signal=sgn, seed=seed))
    elif a.mode in ("main", "aux", "s2", "corr"):
        R1, R2 = reps(1), reps(2)
        for k in folds:
            rr, sg = R1[k]["representative"], R2[k]["representative"]
            other = R2[k]["rep_method2"] if sg == R2[k]["rep_method1"] else R2[k]["rep_method1"]
            for pol in POLS:
                hp = chosen_hp(k, pol, tag=a.tag, hp_from=a.hp_from)
                base = dict(k=k, policy=pol, hp=hp, epochs=a.epochs)
                if a.mode == "main":
                    for cfgn, r, sgn in (("A", None, None), ("B", None, sg), ("C", rr, None), ("D", rr, sg)):
                        for seed in range(a.seeds):
                            J.append(dict(base, mode="main", config=cfgn, risk=r, signal=sgn, seed=seed))
                elif a.mode == "corr":
                    for cfgn, r, sgn in (("A", None, None), ("D", rr, sg)):
                        for seed in range(a.seeds):
                            J.append(dict(base, mode="corr", corr=C.CORR, config=cfgn, risk=r, signal=sgn, seed=seed))
                elif a.mode == "aux":
                    for seed in range(a.seeds):
                        if other:
                            J.append(dict(base, mode="aux", aux="method_other", config="B", risk=None, signal=other, seed=seed))
                            J.append(dict(base, mode="aux", aux="method_other", config="D", risk=rr, signal=other, seed=seed))
                        J.append(dict(base, mode="aux", aux="sinr", sinr_pen=True, config="A", risk=None, signal=None, seed=seed))
                        J.append(dict(base, mode="aux", aux="sinr", sinr_pen=True, config="D", risk=rr, signal=sg, seed=seed))
                else:
                    for seed in range(a.seeds):
                        J.append(dict(base, mode="s2", space="S2", config="A", risk=None, signal=None, seed=seed))
                        J.append(dict(base, mode="s2", space="S2", config="D", risk=rr, signal=sg, seed=seed))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["baselines", "hp", "main", "aux", "s2", "corr", "grid", "seq", "v4", "v4pred", "v4oracle", "v4tgt"])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(C.N_FOLDS)))
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N개 작업만 (시간 측정용)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--gate", choices=["3", "free"], default="3", help="free: 3 dB 후보 기준을 풀고 모델이 찾게 함")
    ap.add_argument("--policies", nargs="+", default=list(POLS), help="grid에서 돌릴 판단 모델")
    ap.add_argument("--hp_from", default=None, help="설정 고르기 결과를 다른 보정값 폴더에서 가져옴 (예: c3)")
    a = ap.parse_args()
    if a.seeds is None:
        a.seeds = {"main": 5, "hp": 1}.get(a.mode, 3 if a.mode != "corr" else 2)
    a.tag = "_free" if a.gate == "free" else ""
    J = jobs_for(a)
    if a.gate == "free":
        for j in J:
            j["gate"] = "free"
        if a.mode == "baselines":       # 실제 망·고정 A3는 후보 기준과 무관 (A3는 3 dB 그대로가 정의)
            J = [j for j in J if j["baseline"] not in ("network", "a3")]
    path = POL / f"{a.mode}{a.tag}{'_runs' if a.mode == 'aux' else ''}{f'_h{C.H:g}' if a.mode in ('v4pred', 'v4oracle') else ''}.jsonl"    # aux는 윈도우 예약 이름이라 aux_runs.jsonl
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
                tag = r.get("baseline") or f"{r['policy']}-{r['config']}-{r.get('variant') or r.get('risk')}-{r.get('signal')}-s{r['seed']}"
                ts = r.get("test_summary")
                extra = f"{r.get('reward', '')}{r.get('w_sig', '')} HO{ts['ho_red']:+.0%} PP{ts['pp_red']:+.0%} 부정{ts.get('neg_red', 0):+.0%} 약{ts['weak_delta_pp']:+.2f} 손실{ts['rsrp_loss']:+.2f}" if ts else ""
                print(f"  [{n}/{len(todo)}] k{r['k']} {tag} {extra}  ({el / 60:.1f}분, 남은 {eta / 60:.0f}분)", flush=True)
    print(f"끝 {(time.time() - t0) / 60:.1f}분 → {path}")


if __name__ == "__main__":
    main()

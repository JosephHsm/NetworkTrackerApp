"""교수님 피드백 1·4 / 상황별 성능 점검용: 판단 모델(DQN, 구성 A)을 회차별로 다시 학습하고
시험 세션을 재생하며 결정마다 입력·행동·Q값과 행별 궤적을 남긴다.

- joint: 주 실험과 같은 설정(고른 설정, 반복 0, 30바퀴) — 모든 이동수단 함께 학습
- sep_<act>: 같은 설정으로 해당 이동수단 세션만 학습·검증·시험 (상황별로 따로 학습하면 나아지는지)

python -B analysis/research_v3/diag_policy_runs.py --workers 20
출력: analysis_output/research_v3/<보정값>/diag/runs/<name>_k<k>.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E
import policy as PO
import run_policies as RP

OUTD = C.OUT / "diag" / "runs"


class Logger:
    def __init__(self, ag):
        self.ag, self.log = ag, []

    def reset(self, s):
        self.sess = s
        if hasattr(self.ag, "reset"):
            self.ag.reset(s)

    def idle(self, i):
        if hasattr(self.ag, "idle"):
            self.ag.idle(i)

    def act(self, c):
        import torch
        a = self.ag.act(c)
        o = self.ag.last_obs
        with torch.no_grad():
            q = self.ag.q(torch.tensor(o[None]))[0].numpy().tolist()
        r = c.row
        self.log.append(dict(sess=c.sess.name, act_name=c.sess.act, i=c.i, t=c.t, cur=c.cur, b=c.b,
                             cur_rsrp=c.cur_val[0], cur_rsrq=c.cur_val[1], b_rsrp=c.b_val[0] if c.b_val else None,
                             margin=c.margin, dwell=c.dwell, ho30=c.ho30, recent_b=bool(c.recent_b),
                             speed=r.speed, age=r.age, net_sk=r.sk, sinr=c.cur_sinr, mask=c.mask.tolist(),
                             a=int(a), q=q, obs=o))
        return a


def run(job):
    try:
        k, name = job["k"], job["name"]
        G = RP.ctx_k(k)
        act = job.get("act")
        pick = (lambda L: [s for s in L if s.act == act]) if act else (lambda L: L)
        tr, va, te = pick(G["train"]), pick(G["val"]), pick(G["test"])
        if not tr or not te:
            return dict(job, skipped="no sessions")
        if not va:               # 검증 묶음에 해당 이동수단이 없으면 학습 세션으로 고른다(표시해 둠)
            va = tr
            job["val_is_train"] = True
        rj = dict(mode="main", k=k, policy="dqn", config="A", hp=RP.chosen_hp(k, "dqn"), seed=0)
        cfg = RP.cfg_of(rj)
        spec = RP.spec_of(rj, k)
        t0 = time.time()
        ag, info = PO.train_policy("dqn", spec, cfg, tr, va, G["tabs"], rj["hp"], 0, epochs=job.get("epochs", 30))
        ag.train = False
        lg = Logger(ag)
        res = {}
        for s in te:
            trace = []
            T, _ = E.Replay(cfg).run(s, lg, G["tabs"][s.name], trace=trace)
            Tn, _ = E.Replay(E.EnvCfg(network=True)).run(s, None, G["tabs"][s.name])
            Ta, _ = E.Replay(cfg).run(s, RP.rules.a3_fixed(), G["tabs"][s.name])
            res[s.name] = dict(T=T, Tnet=Tn, Ta3=Ta, trace=trace)
        out = dict(job, res=res, decisions=lg.log, info={kk: info[kk] for kk in ("best_val", "lam_at_best", "train_s")},
                   state=ag.state(), hp=rj["hp"], elapsed=time.time() - t0)
        OUTD.mkdir(parents=True, exist_ok=True)
        with open(OUTD / f"{name}_k{k}.pkl", "wb") as fp:
            pickle.dump(out, fp)
        return dict(job, ok=True, elapsed=round(time.time() - t0))
    except Exception:
        return dict(job, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--drop", default="", help="입력 빼기 실험: other_band,act,speed,band 중 쉼표로 (통합 모델만 돌림)")
    a = ap.parse_args()
    jobs = []
    if a.drop:
        import os
        os.environ["RV3_DROP"] = a.drop          # 작업 프로세스가 policy를 불러올 때 읽는다
        for k in range(C.N_FOLDS):
            jobs.append(dict(name="joint_drop-" + a.drop.replace(",", "+"), k=k, epochs=a.epochs, drop=a.drop))
    else:
        for k in range(C.N_FOLDS):
            jobs.append(dict(name="joint", k=k, epochs=a.epochs))
            for act in ("car", "subway", "walking"):
                jobs.append(dict(name=f"sep_{act}", act=act, k=k, epochs=a.epochs))
    jobs = [j for j in jobs if not (OUTD / f"{j['name']}_k{j['k']}.pkl").exists()]
    print("작업", len(jobs), flush=True)
    ss = C.load_sessions()
    import prep
    prep.prepare_all(ss, C.make_folds(ss), stages=())
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, j) for j in jobs]):
            r = f.result()
            msg = r.get("error", "").splitlines()[-1:] if "error" in r else (r.get("skipped") or f"{r.get('elapsed')}s")
            print(f"  {r['name']} k{r['k']}: {msg}  ({(time.time() - t0) / 60:.1f}분)", flush=True)
    print("끝")


if __name__ == "__main__":
    main()

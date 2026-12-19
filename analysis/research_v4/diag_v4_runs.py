"""4차 재확인용 (12/19 사용자 요청: 새로 학습한 뒤 1·2번 다시 확인).
DQN 구성 A를 4차 설정(기존+새 데이터 학습, 새 데이터 평가, 1초 결정)으로 묶음마다 다시 학습하고,
시험 세션을 재생하며 결정마다 입력·행동·Q값을 남긴다 (3차 diag_policy_runs.py와 같은 방식).

- ho    : 기존 보상 (3차 그림 10과 같은 보상) → 케이스 ②처럼 모델이 혼자 먼저 옮기는지
- combo1: 새 보상 (부정적 HO + 강제 이동 + 신호 w=1)

python -B analysis/research_v4/diag_v4_runs.py --workers 10
출력: analysis_output/research_v4/c3/diag/runs/<name>_k<k>.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E
import policy as PO
import run_policies as RP

OUTD = C.OUT / "diag" / "runs"
SETS = {"ho": dict(reward="ho"), "combo1": dict(reward="combo", w_sig=1.0)}


class Logger:
    def __init__(self, ag):
        self.ag, self.log = ag, []

    def reset(self, s):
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
                             speed=r.speed, age=r.age, net_sk=r.sk, mask=c.mask.tolist(), a=int(a), q=q, obs=o))
        return a


def run(job):
    try:
        k, name = job["k"], job["name"]
        G = RP.ctx_k(k)
        rj = dict(mode="v4", k=k, policy="dqn", config="A", hp=RP.v3_hp("dqn"), seed=0, dec_s=1.0, **SETS[name])
        cfg = RP.cfg_of(rj)
        spec = RP.spec_of(rj, k)
        t0 = time.time()
        ag, info = PO.train_policy("dqn", spec, cfg, G["train"], G["val"], G["tabs"], rj["hp"], 0, epochs=job.get("epochs", 30))
        ag.train = False
        lg = Logger(ag)
        res = {}
        for s in G["test"]:
            trace = []
            T, _ = E.Replay(cfg).run(s, lg, G["tabs"][s.name], trace=trace)
            Tn, _ = E.Replay(E.EnvCfg(network=True)).run(s, None, G["tabs"][s.name])
            res[s.name] = dict(T=T, Tnet=Tn, trace=trace)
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
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    jobs = [dict(name=n, k=k, epochs=a.epochs) for n in SETS for k in range(C.N_FOLDS)]
    jobs = [j for j in jobs if not (OUTD / f"{j['name']}_k{j['k']}.pkl").exists()]
    print("작업", len(jobs), flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, j) for j in jobs]):
            r = f.result()
            msg = r.get("error", "").splitlines()[-1:] if "error" in r else f"{r.get('elapsed')}s"
            print(f"  {r['name']} k{r['k']}: {msg}  ({(time.time() - t0) / 60:.1f}분)", flush=True)
    print("끝")


if __name__ == "__main__":
    main()

"""판단 장면 예시: 주 실험과 같은 설정(구성 A, 고른 설정, 반복 0)으로 판단 모델을 다시 학습하고,
시험 세션 하나를 재생하면서 행마다 기록을 남긴다.

python -B analysis/research_v3/run_examples.py --policy dqn --k 3 --session network_log_20260924_140453_subway.csv
출력: analysis_output/research_v3/<보정값>/examples/<policy>_<session>.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E
import policy as PO
import run_policies as RP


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
        a = self.ag.act(c)
        self.log.append(dict(t=c.t, cur=list(c.cur), b=list(c.b) if c.b else None,
                             cur_val=c.cur_val[0], b_val=c.b_val[0] if c.b_val else None, margin=c.margin,
                             dwell=c.dwell, recent_b=bool(c.recent_b), a=int(a)))
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    t0 = time.time()
    G = RP.ctx_k(a.k)
    job = dict(mode="example", k=a.k, policy=a.policy, config="A", hp=RP.chosen_hp(a.k, a.policy), seed=0)
    cfg = RP.cfg_of(job)
    spec = RP.spec_of(job, a.k)
    ag, info = PO.train_policy(a.policy, spec, cfg, G["train"], G["val"], G["tabs"], job["hp"], 0, epochs=a.epochs)
    ag.train = False
    s = next(x for x in G["test"] if x.name == a.session)
    out = {}
    for name, agent, c in (("policy", Logger(ag), cfg), ("network", None, E.EnvCfg(network=True)),
                           ("a3", Logger(RP.rules.a3_fixed()), cfg)):
        tr = []
        T, _ = E.Replay(c).run(s, agent, G["tabs"][s.name], trace=tr)
        out[name] = dict(totals={k: float(v) for k, v in T.items()},
                         trace=[dict(t=x[0], cur=list(x[1]), net=list(x[2]), val=x[3], serv=x[4], kind=x[5]) for x in tr],
                         decisions=agent.log if agent is not None else None)
    out["job"] = job
    out["info"] = {k: info[k] for k in ("best_val", "lam_at_best", "train_s")}
    C.dump(C.OUT / "examples" / f"{a.policy}_{Path(a.session).stem}.json", out)
    print(a.policy, "끝", round(time.time() - t0), "s", {n: (out[n]["totals"]["ho"], out[n]["totals"]["pp"]) for n in ("policy", "network", "a3")})


if __name__ == "__main__":
    main()

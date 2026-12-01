"""조합별(판단 모델 3개 × 구성 A·B·C·D) 시험 세션 궤적 남기기 — '줄인 핸드오버 중 핑퐁·불필요한 것 비율'용.
주 실험과 같은 설정(회차별로 고른 설정, 반복 0, 30바퀴, 보정 +3 dB). 결과 숫자는 main.jsonl의 seed 0과 같은 조건.

python -B analysis/research_v3/diag_combo_runs.py --workers 20
출력: analysis_output/research_v3/c3/diag/combo/<policy>_<config>_k<k>.pkl  (궤적 + 요약)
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
import run_policies as RP

OUTD = C.OUT / "diag" / "combo"


def run(job):
    try:
        import policy as PO
        k = job["k"]
        G = RP.ctx_k(k)
        cfg = RP.cfg_of(job)
        spec = RP.spec_of(job, k)
        t0 = time.time()
        ag, info = PO.train_policy(job["policy"], spec, cfg, G["train"], G["val"], G["tabs"], job["hp"], 0, epochs=30)
        if hasattr(ag, "train"):
            ag.train = False
        rep = E.Replay(cfg)
        res, tots = {}, []
        for s in G["test"]:
            trace = []
            T, _ = rep.run(s, ag, G["tabs"][s.name], trace=trace)
            res[s.name] = trace
            tots.append(T)
        base = PO.network_totals(G["test"], cfg, G["tabs"])
        _, v = E.score(E.total(tots), E.total(base.values()), cfg.space)
        OUTD.mkdir(parents=True, exist_ok=True)
        with open(OUTD / f"{job['policy']}_{job['config']}_k{k}.pkl", "wb") as fp:
            pickle.dump(dict(job, res=res, summary={kk: v[kk] for kk in ("ho_red", "pp_red", "weak_delta_pp", "rsrp_loss", "forced")},
                             lam_at_best=info.get("lam_at_best")), fp)
        return dict(job, ok=True, elapsed=round(time.time() - t0))
    except Exception:
        return dict(job, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    R1, R2 = RP.reps(1), RP.reps(2)
    jobs = []
    for k in range(C.N_FOLDS):
        rr, sg = R1[k]["representative"], R2[k]["representative"]
        for pol in RP.POLS:
            hp = RP.chosen_hp(k, pol)
            for cfgn, r, sgn in (("A", None, None), ("B", None, sg), ("C", rr, None), ("D", rr, sg)):
                jobs.append(dict(k=k, policy=pol, config=cfgn, risk=r, signal=sgn, hp=hp, mode="main"))
    jobs = [j for j in jobs if not (OUTD / f"{j['policy']}_{j['config']}_k{j['k']}.pkl").exists()]
    print("작업", len(jobs), flush=True)
    ss = C.load_sessions()
    import prep
    prep.prepare_all(ss, C.make_folds(ss), stages=())
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, j) for j in jobs]):
            r = f.result()
            msg = r["error"].splitlines()[-1] if "error" in r else f"{r.get('elapsed')}s"
            print(f"  {r['policy']}-{r['config']} k{r['k']}: {msg}  ({(time.time() - t0) / 60:.1f}분)", flush=True)
    print("끝")


if __name__ == "__main__":
    main()

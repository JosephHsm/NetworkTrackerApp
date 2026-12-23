"""단순 규칙(값 3개)을 AI가 받는 벌점과 같은 기준(불필요 5 + 끊김 3 + 신호)으로 다시 골라 시험. 끊김 비교가 공정한지 확인용.
RV3_CORR=2|2.5|(없음) python -B -X utf8 analysis/research_v5/rulef.py → policy/rulef.jsonl"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("RV5_NO_TORCH", "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, data as D, env as E, run as R


def job(k):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    G = D.ctx(k)
    TV = G["trainval"]
    cfg = E.Cfg(w_sig=R.W0)
    B = E.total(D.net_totals(k, TV).values())

    def obj(tr):
        e, w, r = tr.suggest_float("extra", 0, 10), tr.suggest_int("ttt", 0, 10), tr.suggest_float("recent", 0, 20)
        T = E.total(E.run(v, R.Rule(*({a: x for a in C.ACTS} for x in (e, w, r))), cfg)[0] for v in TV)
        return -(T["un"] + E.PEN_FORCED / E.PEN_UN * T["forced"]) / B["un"] + E.SCORE_DB * (T["rsrp_w"] - T["serv_w"]) / B["w"]
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(obj, n_trials=100)
    p = st.best_params
    ag = R.Rule(*({a: p[q] for a in C.ACTS} for q in ("extra", "ttt", "recent")))
    return dict(mode="base", k=k, name="thr_forced", seed=0, params=p, test=R.rj({v.name: E.run(v, ag, cfg)[0] for v in G["test"]}), net=R.rj(D.net_totals(k, G["test"])), sec=round(time.time() - t0, 1))


if __name__ == "__main__":
    P = R.POL
    with ProcessPoolExecutor(2) as ex, open(P / "rulef.jsonl", "w", encoding="utf-8") as f:
        for r in ex.map(job, range(5)):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(P.parent.name, r["k"], r["params"], r["sec"], flush=True)

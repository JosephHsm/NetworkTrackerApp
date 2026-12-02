"""시험 실행 (12/02): 기존 5초 데이터로 학습한 판단 모델을 앱 v1.5 1초 세션(12/02 걷기·차)에 적용해 본다.

- 학습: 기존 run_policies와 같음 (회차 k의 학습·검증 묶음, c3 설정 고르기 결과, 30바퀴, 반복 0).
- 조합: DQN·PPO·SAC × 구성 A·B·C·D × 보상 ho·neg·signal × 5회차 = 180회.
- 평가 세 가지 (모두 같은 망 기준선 대비):
    old  : 그 회차의 원래 시험 세션 (5초) — 기존 결과와 같은 값이 나오는지 확인용
    v15  : 12/02 세션 1초 행 그대로
    v15d5: 같은 12/02 세션을 5행마다 하나만 남겨 5초로 만든 것 — 1초 vs 5초 비교용
- 12/02 세션은 잠금 세션이지만 20분짜리 시험이라 최종 평가로 치지 않는다 (최종 평가는 v1.5 본 측정 후).

python -B analysis/research_v3/run_test_v15.py --workers 20
python -B analysis/research_v3/run_test_v15.py --summary
출력: analysis_output/research_v3/c3/test_v15/runs.jsonl, summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C
import env as E
import run_policies as RP

ODIR = C.OUT / "test_v15"
OUT = ODIR / "runs.jsonl"
NEW = ["20261202_064936", "20261202_070257"]
KEYS = ("ho_red", "pp_red", "neg_red", "rsrp_loss", "weak_delta_pp", "ho", "pp", "neg", "forced", "decisions", "hours")
_N = {}


def new_files():
    return [f for f in C.locked_files() if any(s in f for s in NEW)]


def make_d5():
    """5행마다 하나만 남긴 사본 (이름에 d5)"""
    out = []
    (ODIR / "d5").mkdir(parents=True, exist_ok=True)
    for f in new_files():
        p = Path(f)
        parts = p.name.split("_")                     # network_log_YYYYMMDD_HHMMSS_act.csv
        dst = ODIR / "d5" / "_".join(parts[:3] + [parts[3] + "d5"] + parts[4:])
        if not dst.exists():
            d = pd.read_csv(f, low_memory=False)
            d.iloc[::5].to_csv(dst, index=False)
        out.append(str(dst))
    return out


def new_ctx(k):
    """작업자 안에서: 12/02 세션(1초·5초 사본)과 회차 k SINR 추정기로 만든 SINR 표"""
    import prep
    G = RP.ctx_k(k)
    if "ss" not in _N:
        _N["v15"] = [C.Session(f) for f in new_files()]
        _N["v15d5"] = [C.Session(f) for f in make_d5()]
        _N["ss"] = True
        for s in _N["v15"] + _N["v15d5"]:
            G["fold"][s.name] = -1                    # Bank: 학습에 안 쓴 세션 → 바깥 모델
    key = ("tabs", k)
    if key not in _N:
        m = prep.sinr_model(G["ss"], G["fold"], k)
        tabs = dict(G["tabs"])
        for s in _N["v15"] + _N["v15d5"]:
            tabs[s.name] = m.table(s)
        _N[key] = tabs
    return G, _N[key]


def evalset(ag, sessions, cfg, tabs):
    import policy as PO
    rep = E.Replay(cfg)
    T = E.total(rep.run(s, ag, tabs[s.name])[0] for s in sessions)
    B = E.total(PO.network_totals(sessions, cfg, tabs).values())
    v = E.versus(T, B)
    return {kk: float(v[kk]) for kk in KEYS}, dict(ho=B["ho"], pp=B["pp"], neg=B["neg"], decisions=B["decisions"])


def run(job):
    try:
        import policy as PO
        k = job["k"]
        G, tabs = new_ctx(k)
        cfg = RP.cfg_of(job)
        t0 = time.time()
        if job["policy"] == "a3":
            import rules
            ag = rules.a3_fixed()
            info = {}
        else:
            spec = RP.spec_of(job, k)
            ag, info = PO.train_policy(job["policy"], spec, cfg, G["train"], G["val"], tabs, job["hp"], 0, epochs=30)
        if hasattr(ag, "train"):
            ag.train = False
        out = dict(job, elapsed=round(time.time() - t0), best_val=info.get("best_val"))
        for nm, ss in (("old", G["test"]), ("v15", _N["v15"]), ("v15d5", _N["v15d5"])):
            out[nm], out[nm + "_net"] = evalset(ag, ss, cfg, tabs)
        return out
    except Exception:
        return dict(job, error=traceback.format_exc())


def summarize():
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8") if '"error"' not in l]
    out = {}
    for r in rows:
        key = f"{r['reward']}/{r['policy']}/{r['config']}"
        out.setdefault(key, []).append(r)
    res = {}
    for key, g in sorted(out.items()):
        o = dict(n=len(g))
        for nm in ("old", "v15", "v15d5"):
            ho = sum(r[nm]["ho"] for r in g); hon = sum(r[nm + "_net"]["ho"] for r in g)
            pp = sum(r[nm]["pp"] for r in g); ppn = sum(r[nm + "_net"]["pp"] for r in g)
            ng = sum(r[nm]["neg"] for r in g); ngn = sum(r[nm + "_net"]["neg"] for r in g)
            o[nm] = dict(ho_red=round(1 - ho / max(hon, 1), 3), pp_red=round(1 - pp / max(ppn, 1), 3) if ppn else None,
                         neg_red=round(1 - ng / max(ngn, 1), 3),
                         rsrp_loss=round(float(np.mean([r[nm]["rsrp_loss"] for r in g])), 3),
                         weak=round(float(np.mean([r[nm]["weak_delta_pp"] for r in g])), 3),
                         ho=ho / len(g), net_ho=hon / len(g), pp=pp / len(g), net_pp=ppn / len(g),
                         neg=ng / len(g), net_neg=ngn / len(g),
                         decisions=float(np.mean([r[nm]["decisions"] for r in g])),
                         forced=float(np.mean([r[nm]["forced"] for r in g])))
        res[key] = o
    C.dump(ODIR / "summary.json", res)
    print(f"{'보상/모델/구성':18} | {'기존 5초 시험: HO감소 핑퐁 부정적 손해':^36} | {'12/02 1초: HO감소 부정적 손해 결정':^36} | {'12/02 5초로: HO감소 부정적 손해 결정':^36}")
    for key, o in res.items():
        a, b, c = o["old"], o["v15"], o["v15d5"]
        print(f"{key:18} | {a['ho_red']*100:6.1f}% {(a['pp_red'] or 0)*100:6.1f}% {a['neg_red']*100:6.1f}% {a['rsrp_loss']:5.2f} | "
              f"{b['ho_red']*100:6.1f}% {b['neg_red']*100:6.1f}% {b['rsrp_loss']:5.2f} {b['decisions']:5.0f} | "
              f"{c['ho_red']*100:6.1f}% {c['neg_red']*100:6.1f}% {c['rsrp_loss']:5.2f} {c['decisions']:5.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.summary:
        return summarize()
    R1, R2 = RP.reps(1), RP.reps(2)
    jobs = []
    for k in range(C.N_FOLDS):
        rr, sg = R1[k]["representative"], R2[k]["representative"]
        for rw in ("ho", "neg", "signal"):
            jobs.append(dict(k=k, policy="a3", config="-", risk=None, signal=None, hp=None, mode="main", reward=rw))
            for pol in RP.POLS:
                hp = RP.chosen_hp(k, pol)
                for cfgn, r, s in (("A", None, None), ("B", None, sg), ("C", rr, None), ("D", rr, sg)):
                    jobs.append(dict(k=k, policy=pol, config=cfgn, risk=r, signal=s, hp=hp, mode="main", reward=rw))
    done = set()
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            r = json.loads(l)
            if "error" not in r:
                done.add(json.dumps({kk: r[kk] for kk in ("k", "policy", "config", "reward")}, sort_keys=True))
    jobs = [j for j in jobs if json.dumps({kk: j[kk] for kk in ("k", "policy", "config", "reward")}, sort_keys=True) not in done]
    jobs.sort(key=lambda j: j["policy"] != "a3")            # 빠른 A3 먼저 (점검용)
    if a.limit:
        jobs = jobs[: a.limit]
    print("작업", len(jobs), "12/02 파일", new_files(), flush=True)
    ss = C.load_sessions()
    import prep
    prep.prepare_all(ss, C.make_folds(ss), stages=())
    make_d5()
    ODIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(OUT, "a", encoding="utf-8") as fp:
        for n, f in enumerate(as_completed([ex.submit(run, j) for j in jobs]), 1):
            r = f.result()
            fp.write(json.dumps(r, ensure_ascii=False, default=str) + "\n"); fp.flush()
            if "error" in r:
                msg = r["error"].strip().splitlines()[-1]
            else:
                b = r["v15"]
                msg = f"old HO{r['old']['ho_red']:+.0%} | 1초 HO{b['ho_red']:+.0%} 부정적{b['neg_red']:+.0%} 손해{b['rsrp_loss']:+.2f} 결정{b['decisions']:.0f}"
            print(f"  [{n}/{len(jobs)}] {r['reward']}/{r['policy']}-{r['config']} k{r['k']}: {msg}  ({(time.time() - t0) / 60:.1f}분)", flush=True)
    summarize()


if __name__ == "__main__":
    main()

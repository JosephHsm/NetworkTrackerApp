"""12/01 보상 방식 비교 (측정 나가기 전 최종 실험).
  ho     : 기존 — 핸드오버 1 + 핑퐁 4 + 강제 이동 3 (+ 신호 허용선 λ)
  neg    : 부정적 핸드오버(핑퐁·잠깐 들른 셀·이득 작음)일 때만 벌점 5, 일반 핸드오버·핑퐁 따로 벌점 없음 (+ 같은 λ)
  signal : 핸드오버 벌점 없이 신호 세기만 — (망 서빙 − 내 셀) dB·초를 비용으로 (망보다 좋으면 보상)
판단 모델 3개 × 구성 A × 5회차, 반복 0, 30바퀴, 보정 +3 dB. 시험 세션에서 핸드오버·핑퐁·부정적 핸드오버가 망 대비 얼마나 줄었나.

python -B analysis/research_v3/diag_reward_runs.py --workers 20
출력: analysis_output/research_v3/c3/diag/reward_runs.jsonl, reward_summary.json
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

import common as C
import env as E
import run_policies as RP

OUT = C.OUT / "diag" / "reward_runs.jsonl"
KEYS = ("ho_red", "pp_red", "neg_red", "rsrp_loss", "weak_delta_pp", "ho", "pp", "neg", "forced")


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
        T = E.total(rep.run(s, ag, G["tabs"][s.name])[0] for s in G["test"])
        B = E.total(PO.network_totals(G["test"], cfg, G["tabs"]).values())
        v = E.versus(T, B)
        return dict(job, test={kk: float(v[kk]) for kk in KEYS}, net=dict(ho=B["ho"], pp=B["pp"], neg=B["neg"]),
                    lam_at_best=info.get("lam_at_best"), best_val=info.get("best_val"), elapsed=round(time.time() - t0))
    except Exception:
        return dict(job, error=traceback.format_exc())


def summarize():
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8") if '"error"' not in l]
    out = {}
    for rw in ("ho", "neg", "signal"):
        for pol in RP.POLS:
            g = [r for r in rows if r["reward"] == rw and r["policy"] == pol]
            if not g:
                continue
            ho = sum(r["test"]["ho"] for r in g); hon = sum(r["net"]["ho"] for r in g)
            pp = sum(r["test"]["pp"] for r in g); ppn = sum(r["net"]["pp"] for r in g)
            ng = sum(r["test"]["neg"] for r in g); ngn = sum(r["net"]["neg"] for r in g)
            out[f"{rw}/{pol}"] = dict(n=len(g), ho_red=round(1 - ho / hon, 3), pp_red=round(1 - pp / ppn, 3), neg_red=round(1 - ng / ngn, 3),
                                      rsrp_loss=round(float(np.mean([r["test"]["rsrp_loss"] for r in g])), 3),
                                      weak=round(float(np.mean([r["test"]["weak_delta_pp"] for r in g])), 3),
                                      ho=ho, pp=pp, neg=ng, net_ho=hon, net_pp=ppn, net_neg=ngn)
    C.dump(C.OUT / "diag" / "reward_summary.json", out)
    print(f"{'보상/모델':12} {'HO감소':>7} {'핑퐁감소':>7} {'부정적감소':>8} {'RSRP손해':>8} {'약한신호pp':>9}")
    for k, o in out.items():
        print(f"{k:12} {o['ho_red']*100:6.1f}% {o['pp_red']*100:6.1f}% {o['neg_red']*100:7.1f}% {o['rsrp_loss']:7.2f}  {o['weak']:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summarize()
    done = set()
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["reward"], r["policy"], r["k"]))
    jobs = []
    for k in range(C.N_FOLDS):
        for pol in RP.POLS:
            hp = RP.chosen_hp(k, pol)
            for rw in ("ho", "neg", "signal"):
                if (rw, pol, k) not in done:
                    jobs.append(dict(k=k, policy=pol, config="A", risk=None, signal=None, hp=hp, mode="main", reward=rw))
    print("작업", len(jobs), flush=True)
    ss = C.load_sessions()
    import prep
    prep.prepare_all(ss, C.make_folds(ss), stages=())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(OUT, "a", encoding="utf-8") as fp:
        for f in as_completed([ex.submit(run, j) for j in jobs]):
            r = f.result()
            fp.write(json.dumps(r, ensure_ascii=False, default=str) + "\n"); fp.flush()
            msg = r["error"].splitlines()[-1] if "error" in r else \
                f"HO{r['test']['ho_red']:+.0%} PP{r['test']['pp_red']:+.0%} 부정적{r['test']['neg_red']:+.0%} 손해{r['test']['rsrp_loss']:+.2f}"
            print(f"  {r['reward']}/{r['policy']} k{r['k']}: {msg}  ({(time.time() - t0) / 60:.1f}분)", flush=True)
    summarize()


if __name__ == "__main__":
    main()

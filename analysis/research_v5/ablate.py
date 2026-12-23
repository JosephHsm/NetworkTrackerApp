"""'예측을 벌점으로'(S)가 좋아진 이유를 가르는 비교. run.py의 학습·시험을 그대로 쓰고 벌점 배열만 바꾼다.
  Kac  옮길 때마다 바로 주는 벌점을 이동수단별 평균으로 고정 (평균 크기는 Sac와 같고, 순간마다 다른 예측 내용만 없앰)
  Zac  예측 대신 같은 범위의 정답(정말 불필요해지는지)으로 바로 벌점 (최대치)
python -B analysis/research_v5/ablate.py --seeds 5 --workers 18 → policy/ablate.jsonl"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("RV5_NO_TORCH", "1")
import argparse, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents as A
import common as C
import contexts as X
import data as D
import run as R

_orig = R.inputs_of


def inputs_of(cfgn, k):
    if cfgn not in ("Kac", "Zac"):
        return _orig(cfgn, k)
    inp, _ = _orig("A", k)
    if cfgn == "Zac":
        y = np.array(R.pred_arr(k, "orc_tgt", "ac")[:, 0], float)
        return inp, np.where(np.isnan(y), np.nanmean(y), y)
    p = np.array(R.pred_arr(k, "tgt", "ac")[:, 0], float)
    z = np.load(X.D / "samp.npz")
    m0, act, o = z["samp"] & z["serv"] & (z["fold"] != k), D._G["g_act"], np.full(len(p), np.nan)   # 평균은 학습 묶음의 판단 순간에서만
    for a in np.unique(act):
        m = m0 & (act == a)
        o[act == a] = p[m].mean() if m.any() else p[m0].mean()
    return inp, o


R.inputs_of = inputs_of


def run_job(j):
    return R.run_job(j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--configs", nargs="+", default=["Kac", "Zac"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="ablate")
    a = ap.parse_args()
    path = R.POL / f"{a.out}.jsonl"
    J = [dict(mode="main", k=k, policy=p, config=c, hp=R.best_hp(k, p, C.BASE_OUT / "c3" / "policy"), seed=s, epochs=a.epochs, reward="goal", w=R.W0)
         for s in range(a.seeds) for k in range(5) for p in ("dqn", "ppo", "sac") for c in a.configs]
    for j in J:
        j["id"] = hashlib.sha1(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16]
    done = {r["id"] for r in C.read_jsonl(path) if "error" not in r}
    todo = [j for j in J if j["id"] not in done][: a.limit]
    t0, bad = time.time(), 0
    print(f"[ablate] 전체 {len(J)} 이번 {len(todo)}", flush=True)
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
    print(f"끝 ablate {(time.time() - t0) / 60:.1f}분 실패 {bad}", flush=True)


if __name__ == "__main__":
    main()

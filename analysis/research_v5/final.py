"""최종 재학습 (피드백 2-6): 묶음을 남기지 않고 기존 31 + 새 16세션 전부로 학습해 가중치를 저장한다.
- 남겨 둔 데이터가 없으므로 이 모델의 성능 숫자는 내지 않는다. 기대 성능은 날짜별 5묶음 시험 결과(main.jsonl·final.jsonl)로 본다.
- 학습 길이 = 5묶음 × 시드 5개에서 검증 점수가 가장 좋았던 시점의 중앙값. 탐험 비율 일정은 30회 기준 그대로 두고 거기서 멈춘다.
- 예측(벌점)은 그 세션을 안 보고 학습한 예측 모델의 값만 쓴다. SINR 추정표는 묶음 0의 것(학습 묶음에서 만든 표)을 쓴다.
python -B analysis/research_v5/final.py --workers 18 → c3/final_models/{모델}_{구성}_s{시드}.npy, final_models/info.json"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("RV5_NO_TORCH", "1")
import argparse, collections, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents as A
import common as C
import data as D
import env as E
import run as R

OUT = C.OUT / "final_models"


def shape_all():
    """판단 순간마다 '그 세션을 안 본' 예측 모델의 불필요 확률"""
    parts, folds = {}, None
    for k in range(5):
        D.ctx(k)
        parts[k] = np.array(R.pred_arr(k, "tgt", "ac")[:, 0], float)
        folds = np.array(D._G["g_fold"])
    o = parts[0].copy()                       # 기존 데이터(묶음 번호 −1): 묶음 0의 값 = 안쪽 교차 예측
    for k in range(5):
        o[folds == k] = parts[k][folds == k]
    return o


def job(a):
    pol, cfgn, seed, hp, ep_stop, epochs, shape = a
    t0, G = time.time(), D.ctx(0)
    views = G["train"] + G["val"] + G["test"]
    inp, _ = R.inputs_of("A", 0)
    cfg = E.Cfg(w_sig=R.W0)
    cfg.shape = shape if cfgn == "Sac" else None
    B = E.total(D.net_totals(0, views).values())
    ag, lam, rng, order = A.KINDS[pol](inp, hp, seed), [0.0, 0.0], np.random.default_rng(seed), list(views)
    for ep in range(ep_stop + 1):
        if pol == "dqn":
            ag.eps = max(0.05, 1.0 - ep / max(epochs - 1, 1) / 0.7 * 0.95)
        rng.shuffle(order)
        for v in order:
            ag.learn(E.run(v, ag, cfg, collect=True)[1], lam, E.GAMMA)
        if pol == "ppo":
            ag.update(lam, E.GAMMA)
        m = E.score(E.total(R.evaluate(ag, views, cfg).values()), B)[1]
        lam = [max(0.0, lam[0] + R.ETA["weak"] * (m["weak_delta_pp"] - E.ALLOW["weak"])), max(0.0, lam[1] + R.ETA["rsrp"] * (-m["sig"] - E.ALLOW["rsrp"]))]
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{pol}_{cfgn}_s{seed}.npy", ag.state())
    return dict(policy=pol, config=cfgn, seed=seed, hp=hp, epochs=ep_stop + 1, sessions=len(views), params=int(len(ag.state())), sec=round(time.time() - t0, 1),
                on_train=dict(un_red=round(m["un_red"], 4), sig=round(m["sig"], 4)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--stop", type=int, default=None, help="시험용: 학습 횟수 강제")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    ep, hps = collections.defaultdict(list), collections.defaultdict(collections.Counter)
    for r in C.read_jsonl(R.POL / "main.jsonl"):
        if "error" not in r and r["config"] in ("A", "Sac"):
            ep[(r["policy"], r["config"])].append(r["info"]["best_ep"])
            hps[r["policy"]][json.dumps(r["hp"], sort_keys=True)] += 1
    sh = shape_all()
    J = [(p, c, s, json.loads(hps[p].most_common(1)[0][0]), a.stop if a.stop is not None else int(np.median(ep[(p, c)])), 30, sh) for s in range(a.seeds) for p in ("dqn", "ppo", "sac") for c in ("A", "Sac")][: a.limit]
    print({f"{p}|{c}": (int(np.median(v)), min(v), max(v)) for (p, c), v in ep.items()}, {p: dict(v) for p, v in hps.items()}, "예측 평균 %.3f nan %d" % (np.nanmean(sh), np.isnan(sh).sum()), flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        R_ = list(ex.map(job, J))
    for r in R_:
        print(r, flush=True)
    if a.stop is None:
        C.dump(OUT / "info.json", R_)
    print("FINAL_DONE", flush=True)


if __name__ == "__main__":
    main()

"""5차 '이 이동이 쓸모 있을까' 예측 (4차 targets.py를 새 목표 정의에 맞춤). 판단 순간(문맥)마다 (지금 셀 cur, 최강 후보 b):
  p_bad : 옮기면 불필요한 이동이 될 확률. 정답 1 = 앞으로 W초 안에 원래 셀이 후보보다 다시 3 dB 이상 세짐(되돌아올 상황) 또는 W초 평균이 원래 셀보다 약함
          (지금 셀이 10초 안에 사라지는 경우는 0 = 필요한 이동)
  gain  : 앞으로 W초 평균 (후보 − 지금 셀) dB
  p_van : 지금 셀이 10초 안에 목록에서 사라질 확률
W = 10·20·30초. 예측 대상이 실제 판단 대상(최강 후보)과 같도록 문맥에서 직접 표본을 뽑는다(같은 cur에서 2초에 한 번).

python -B analysis/research_v5/targets.py   → pred/tgt_w{W}_k{k}.npy, orc_tgt_w{W}.npy, pred/targets.json
또 4차에서 학습한 신호 예측(2단계, 데이터 같음)을 문맥 전체에 적용해 pred/sig_h{H}_k{k}.npy, orc_sig_h{H}.npy로 저장한다.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, math, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import contexts as X
import features as F
import predictors as P

PD = C.OUT / "pred"
WS = (10, 20, 30)
VAN = 10.0
HP_T = dict(num_leaves=31, min_child_samples=30, learning_rate=0.03)
V4 = C.ROOT / "analysis_output" / "research_v4" / C.TAG


def label_one(s, i, cur, b):
    R, t0 = s.rows, s.rows[i].t
    out, miss, n = [], 0, 0
    acc, c, ret = 0.0, 0, False
    j, wi = i + 1, 0
    W = list(WS)
    res = {}
    while True:
        t = R[j].t - t0 if j < len(R) else 1e9
        while wi < len(W) and t > W[wi]:
            res[W[wi]] = (acc / c if c else math.nan, ret)
            wi += 1
        if wi >= len(W):
            break
        r = R[j]
        if r.fresh:
            a = r.m.get(cur)
            if t <= VAN:
                n += 1
                miss += a is None
            if a is not None:
                d = r.m.get(b)
                if d is not None:
                    g = d[0] - a[0]
                    acc += g
                    c += 1
                    ret = ret or g <= -3
        j += 1
    van = (miss / n >= 0.5) if n else math.nan
    o = []
    for w in W:
        g, rt = res[w]
        bad = 0.0 if van == 1 else (math.nan if g != g else float(rt or g < 0))
        o += [bad, g, float(van)]
    return o


def _lab(a):
    lo, hi = a
    ss = C.load_sessions()
    meta = pickle.load(open(X.D / "meta.pkl", "rb"))[lo:hi]
    L = np.array([label_one(ss[si], i, cur, b) for si, i, cur, b, _ in meta], np.float32)
    S = np.array([[F.future_delta(ss[si], i, k, h) for h in WS for k in (cur, b)] for si, i, cur, b, _ in meta], np.float32)
    return lo, L, S


def sample_mask(meta, ss):
    m, last = np.zeros(len(meta), bool), {}
    serv = np.zeros(len(meta), bool)
    for g, (si, i, cur, b, mg) in enumerate(meta):
        r = ss[si].rows[i]
        serv[g] = r.sk == cur
        k = (si, cur)
        if r.t - last.get(k, -1e9) >= 2.0:
            m[g] = True
            last[k] = r.t
    return m, serv


def fit3(X_, Y, sess, mask):
    ms = []
    for j, task in enumerate(("cls", "reg", "cls")):
        ok = mask & ~np.isnan(Y[:, j])
        ms.append(P.TabModel("lgbm", task, HP_T, 0, P.TAB2).fit(X_[ok], None, Y[ok, j].astype(float), sess[ok]))
    return ms


def _train(a):
    w, k = a
    d = np.load(X.D / "samp.npz")
    lab, samp, fo, names = np.load(PD / "labels.npy"), d["samp"], d["fold"], d["names"]
    X_ = np.load(X.D / f"feat_k{k}.npy")
    Y = lab[:, WS.index(w) * 3: WS.index(w) * 3 + 3]
    tr, _ = C.split(None, k)
    out = np.zeros((len(X_), 3), np.float32)
    mods = {}
    for j in tr + [k]:                      # j 묶음 세션에는 j를 빼고 학습한 모델 (시험 묶음 k는 학습 묶음 전체로 학습한 모델)
        ms = fit3(X_, Y, names, samp & np.isin(fo, [x for x in tr if x != j]))
        u = fo == j
        for c, m in enumerate(ms):
            out[u, c] = m.predict(X_[u], None)
        mods[j] = ms
    np.save(PD / f"tgt_w{w}_k{k}.npy", out)
    pickle.dump(mods[k], open(PD / f"tgt_w{w}_k{k}.pkl", "wb"))
    return w, k


def _sig(a):
    h, k = a
    dd = pickle.load(open(V4 / f"pred_h{h}" / "s2" / "lgbm" / f"k{k}.pkl", "rb"))
    fo = np.load(X.D / "samp.npz")["fold"]
    X_ = np.load(X.D / f"feat_k{k}.npy")
    out = np.zeros((len(X_), 2), np.float32)
    for j in np.unique(fo):
        u = fo == j
        out[u] = dd["oof"].get(j, dd["outer"]).predict(X_[u], None)
    np.save(PD / f"sig_h{h}_k{k}.npy", out)
    return h, k


def main():
    t0 = time.time()
    PD.mkdir(parents=True, exist_ok=True)
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    meta = pickle.load(open(X.D / "meta.pkl", "rb"))
    samp, serv = sample_mask(meta, ss)
    si = np.array([m[0] for m in meta])
    np.savez(X.D / "samp.npz", samp=samp, serv=serv, fold=np.array([fold[s.name] for s in ss])[si],
             names=np.array([s.name for s in ss])[si], act=np.array([s.act for s in ss])[si], margin=np.array([m[4] for m in meta]),
             speed=np.array([ss[m[0]].rows[m[1]].speed for m in meta]))
    n = len(meta)
    with ProcessPoolExecutor(20) as ex:
        ps = sorted(ex.map(_lab, [(lo, min(lo + 5000, n)) for lo in range(0, n, 5000)]), key=lambda x: x[0])
        L, S = np.concatenate([p[1] for p in ps]), np.concatenate([p[2] for p in ps])
        np.save(PD / "labels.npy", L)
        for q, w in enumerate(WS):
            o = L[:, q * 3:q * 3 + 3]
            np.save(PD / f"orc_tgt_w{w}.npy", np.where(np.isnan(o), np.array([0.5, 0, 0], np.float32), o))
            np.save(PD / f"orc_sig_h{w}.npy", np.nan_to_num(S[:, q * 2:q * 2 + 2]))
            np.save(PD / f"true_sig_h{w}.npy", S[:, q * 2:q * 2 + 2])
        print(f"정답 {time.time()-t0:.0f}s 표본 {samp.sum()}", flush=True)
        for r in ex.map(_sig, [(h, k) for h in WS for k in range(5)] if V4.exists() else []):
            pass
        print(f"신호 예측 적용 {time.time()-t0:.0f}s", flush=True)
        for r in ex.map(_train, [(w, k) for w in WS for k in range(5)]):
            pass
    print(f"끝 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

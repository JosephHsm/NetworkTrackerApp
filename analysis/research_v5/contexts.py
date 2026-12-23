"""판단 순간(문맥)을 미리 계산한다. 같은 주파수에서 지금 셀(cur, 서빙이 아니어도 됨)보다 3 dB 이상 센 최강 이웃 b가 있는 신선한 행 전부.

contexts/index.pkl        : 세션별 행 → {cur: (gid, b, margin)}, gid별 (세션 번호, 행, 이동수단)
contexts/feat_k{k}.npy    : gid × 특징 (features.NAMES, 이동 이력 4칸은 NaN) — SINR 추정이 묶음마다 달라 묶음별
contexts/obs_k{k}.npy     : gid × 판단 모델 입력 (이동 이력 4칸은 0, 판단할 때 채움)
python -B analysis/research_v5/contexts.py
"""
from __future__ import annotations

import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import features as F
import prep
from common import ACTS, BANDS, band_of

D = C.OUT / "contexts"
OBS = (["cur_rsrp", "cur_rsrq", "cur_sinr", "cur_sinr_none", "cur_sinr_measured", "margin", "cand_rsrq", "n_same"]
       + [f"band{b}" for b in BANDS] + [f"other{b}_{x}" for b in BANDS for x in ("has", "rsrp", "rsrq", "sinr")]
       + ["dwell", "ho30", "recent_b", "since_left", "info_age"] + [f"act_{a}" for a in ACTS] + ["speed", "speed_none", "new_data"])
I_TRAJ = OBS.index("dwell")          # dwell, ho30, recent_b, since_left 네 칸
N_OBS = len(OBS)


def _n(x, a, b):
    return 0.0 if x is None or x != x else (x - a) / b


def obs_base(s, i, cur, b, margin, sinr_row):
    r = s.rows[i]
    cv, bv = r.m[cur], r.m[b]
    if cur == r.sk and r.sinr == r.sinr:
        cs, meas = r.sinr, 1.0
    else:
        cs, meas = sinr_row.get(cur, math.nan), 0.0
    o = [_n(cv[0], -90, 20), _n(cv[1], -12, 6), _n(cs, 0, 10), float(cs != cs), meas, margin / 10, _n(bv[1], -12, 6),
         sum(1 for k in r.m if k[0] == cur[0] and k != cur) / 10]
    cb = band_of(cur[0])
    o += [float(cb == x) for x in BANDS]
    for band in BANDS:
        ks = [k for k in r.m if band_of(k[0]) == band and k[0] != cur[0]]
        if ks:
            k = max(ks, key=lambda k: r.m[k][0])
            o += [1.0, _n(r.m[k][0], -90, 20), _n(r.m[k][1], -12, 6), _n(sinr_row.get(k, math.nan), 0, 10)]
        else:
            o += [0.0] * 4
    o += [0.0] * 4 + [min(r.age, 30) / 10] + [float(s.act == a) for a in ACTS]
    o += [_n(r.speed, 0, 30), float(r.speed != r.speed), float(s.era == "new")]
    return o


def enumerate_ctx(ss):
    idx, meta, g = {}, [], 0
    for si, s in enumerate(ss):
        rows = []
        for i, r in enumerate(s.rows):
            e = None
            if r.fresh:
                same = [(k, v[0]) for k, v in r.m.items() if k[0] == r.sk[0]]
                if len(same) > 1:
                    e = {}
                    for cur, cv in same:
                        b, bv = None, -1e9
                        for k, v in same:
                            if k != cur and v > bv:
                                b, bv = k, v
                        if bv - cv >= C.A3_DB:
                            e[cur] = (g, b, bv - cv)
                            meta.append((si, i, cur, b, bv - cv))
                            g += 1
                    e = e or None
            rows.append(e)
        idx[s.name] = rows
    return idx, meta


def _chunk(a):
    k, lo, hi = a
    ss = C.load_sessions()
    tabs = prep.sinr_tables(ss, C.make_folds(ss), k)
    with open(D / "meta.pkl", "rb") as fp:
        meta = pickle.load(fp)[lo:hi]
    f, o = [], []
    for si, i, cur, b, mg in meta:
        s = ss[si]
        sr = tabs[s.name][i]
        f.append(F.decision_features(s, i, cur, b, None, sr, want_seq=False)[0])
        o.append(obs_base(s, i, cur, b, mg, sr))
    return k, lo, np.array(f, np.float32), np.array(o, np.float32)


def _sinr(k):
    ss = C.load_sessions()
    prep.sinr_tables(ss, C.make_folds(ss), k)


def main(workers=20):
    t0 = time.time()
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    D.mkdir(parents=True, exist_ok=True)
    idx, meta = enumerate_ctx(ss)
    pickle.dump(meta, open(D / "meta.pkl", "wb"))
    pickle.dump(dict(idx=idx, sess=np.array([m[0] for m in meta]), row=np.array([m[1] for m in meta]),
                     names=[s.name for s in ss], acts=[s.act for s in ss], fold=[fold[s.name] for s in ss]), open(D / "index.pkl", "wb"))
    print("문맥", len(meta), f"{time.time()-t0:.0f}s", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_sinr, range(C.N_FOLDS)))
        step = 6000
        jobs = [(k, lo, min(lo + step, len(meta))) for k in range(C.N_FOLDS) for lo in range(0, len(meta), step)]
        parts = {}
        for k, lo, f, o in ex.map(_chunk, jobs):
            parts.setdefault(k, []).append((lo, f, o))
    for k, ps in parts.items():
        ps.sort(key=lambda x: x[0])
        np.save(D / f"feat_k{k}.npy", np.concatenate([p[1] for p in ps]))
        np.save(D / f"obs_k{k}.npy", np.concatenate([p[2] for p in ps]))
    print(f"끝 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

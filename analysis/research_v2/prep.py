"""바깥 묶음별 공통 준비물 (캐시): SINR 추정기, SINR 표, 1·2단계 학습 표본.

SINR 추정기는 바깥 묶음 k의 학습 세션(4묶음)으로만 학습한다. 평가 세션 정보가 섞이지 않게.
"""
from __future__ import annotations

import pickle

import numpy as np

import common as C
import features as F
import sinr as S

CACHE = C.OUT / "cache"


def _load(p):
    with open(p, "rb") as fp:
        return pickle.load(fp)


def _save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "wb") as fp:
        pickle.dump(obj, fp)
    tmp.replace(p)


def sinr_model(ss, fold, k, kind="lgbm"):
    p = CACHE / f"sinr_{kind}_k{k}_{C.data_hash(ss)}.pkl"
    if p.exists():
        return _load(p)
    tr = [s for s in ss if fold[s.name] != k]
    m = S.fit_sinr(tr, kind)
    _save(p, m)
    return m


def sinr_tables(ss, fold, k, kind="lgbm"):
    p = CACHE / f"sinrtab_{kind}_k{k}_{C.data_hash(ss)}.pkl"
    if p.exists():
        return _load(p)
    m = sinr_model(ss, fold, k, kind)
    tabs = {s.name: m.table(s) for s in ss}
    _save(p, tabs)
    return tabs


def samples(ss, fold, k, stage):
    """반환: dict(tab, seq, y, sess, i, act, (stage1) inter/is_cand, (stage2) y5/y15)"""
    p = CACHE / f"samples_s{stage}_k{k}_{C.data_hash(ss)}.pkl"
    if p.exists():
        return _load(p)
    tabs = sinr_tables(ss, fold, k)
    rows = []
    for s in ss:
        rows += (F.stage1_samples(s, tabs[s.name]) if stage == 1 else F.stage2_samples(s, tabs[s.name]))
    out = dict(tab=np.stack([r["tab"] for r in rows]), seq=np.stack([r["seq"] for r in rows]),
               sess=np.array([r["sess"] for r in rows]), i=np.array([r["i"] for r in rows]),
               act=np.array([r["act"] for r in rows]))
    if stage == 1:
        out["y"] = np.array([r["y"] for r in rows], float)
        out["inter"] = np.array([r["inter"] for r in rows])
        out["is_cand"] = np.array([r["is_cand"] for r in rows])
    else:
        for h in (5.0, 10.0, 15.0):
            out[f"y{int(h)}"] = np.array([r["y"][h] for r in rows], float)
        out["y"] = out["y10"]
    _save(p, out)
    return out


def prepare_all(ss, fold, stages=(1, 2)):
    for k in range(C.N_FOLDS):
        sinr_tables(ss, fold, k)
        for st in stages:
            samples(ss, fold, k, st)

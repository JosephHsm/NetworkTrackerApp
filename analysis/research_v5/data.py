"""작업자 프로세스용 자료 묶음: 세션 View, 묶음별 입력 배열, 예측 배열 (프로세스마다 한 번만 읽음)."""
from __future__ import annotations

import copy
import gc
import pickle
import numpy as np

import common as C
import contexts as X
import env as E
import prep

_G = {}
PD = C.OUT / "pred"


def base():
    if "v0" not in _G:
        ss = C.load_sessions()
        _G["fold"] = C.make_folds(ss)
        _G["era"] = {s.name: s.era for s in ss}
        _G["tabs"] = prep.CACHE / f"sinrtab_lgbm_k%d_{C.data_hash(ss)}.pkl"
        d = pickle.load(open(X.D / "index.pkl", "rb"))
        _G["idx"] = d["idx"]
        z = np.load(X.D / "samp.npz") if (X.D / "samp.npz").exists() else None
        if z is not None:
            _G["g_act"], _G["g_fold"] = z["act"], z["fold"]
        _G["net"] = {}
        # 묶음끼리 다른 것은 SINR 추정(tab)뿐이라 나머지 배열은 같이 쓴다 (메모리)
        _G["v0"] = {s.name: E.View(s, _G["idx"][s.name], None) for s in ss}
    return _G


def ctx(k):
    """묶음 k: 학습(기존 전부 + 새 3묶음), 검증(새 1묶음), 시험(새 1묶음)"""
    if k not in _G:
        g = base()
        # 작업자마다 묶음 하나만 들고 있는다 (12/22: 5묶음을 다 쌓아 메모리가 모자라 실험이 멈춘 적 있음)
        for q in [q for q in _G if isinstance(q, int) or (isinstance(q, tuple) and k not in q[:2])]:
            del _G[q]
        for q in [q for q in _G if isinstance(q, str) and "_k" in q and not q.endswith(f"_k{k}")]:
            del _G[q]
        gc.collect()
        p = str(g["tabs"]) % k
        if prep.Path(p).exists():
            with open(p, "rb") as f:
                tabs = pickle.load(f)
        else:
            ss = C.load_sessions()
            tabs = prep.sinr_tables(ss, C.make_folds(ss), k)
        views = {}
        for n, v0 in g["v0"].items():
            views[n] = copy.copy(v0)
            views[n].tab = tabs[n]
        tr, v = C.split(g["fold"], k)
        era = g["era"]
        _G[k] = dict(obs=np.load(X.D / f"obs_k{k}.npy", mmap_mode="r"), views=views, era=era,
                     train=[views[n] for n in C.names_in(g["fold"], [j for j in tr if j != v])],
                     val=[views[n] for n in C.names_in(g["fold"], v)],
                     test=[views[n] for n in C.names_in(g["fold"], k)],
                     trainval=[views[n] for n in C.names_in(g["fold"], tr)])
    return _G[k]


def arr(name):
    if name not in _G:
        _G[name] = np.load(PD / f"{name}.npy")
    return _G[name]


def net_totals(k, views):
    g = base()["net"]
    out = {}
    for v in views:
        if (k, v.name) not in g:
            g[(k, v.name)] = E.run(v, None, E.Cfg(network=True))[0]
        out[v.name] = g[(k, v.name)]
    return out

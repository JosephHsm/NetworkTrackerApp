"""0단계 SINR 추정기 (5절 0단계, 6절).

폰은 서빙 셀 SINR만 준다(이웃 snr 칸은 항상 비어 있음). 그래서 서빙일 때의
(RSRP, RSRQ, RSSI, 대역, 같은 주파수 이웃 수·세기 합) → SINR 관계를 배워 이웃 셀에 적용한다.
검증: 핸드오버 직전 '이웃으로 본 목표 셀' 추정 SINR vs 직후 '서빙으로 측정한' SINR.
"""
from __future__ import annotations

import math

import numpy as np

from common import BANDS, band_of

FEAT = ("rsrp", "rsrq", "rssi", "rsrq_nan", "rssi_nan", "b1", "b5", "b7", "n_same", "pow_same", "dom")
CLIP = (-20.0, 35.0)


def cell_feat(m: dict, key) -> list[float]:
    rsrp, rsrq, rssi = m[key]
    others = [v[0] for k, v in m.items() if k[0] == key[0] and k != key]
    if others:
        pw = 10 * math.log10(sum(10 ** (x / 10) for x in others))
    else:
        pw = -140.0
    b = band_of(key[0])
    return [rsrp, -12.0 if math.isnan(rsrq) else rsrq, -60.0 if math.isnan(rssi) else rssi,
            float(math.isnan(rsrq)), float(math.isnan(rssi)),
            float(b == 1), float(b == 5), float(b == 7), float(len(others)), pw, rsrp - pw]


def serving_samples(sessions):
    X, y, g = [], [], []
    for s in sessions:
        for r in s.rows:
            if r.fresh and not math.isnan(r.sinr):
                X.append(cell_feat(r.m, r.sk))
                y.append(r.sinr)
                g.append(s.name)
    return np.array(X, float), np.array(y, float), np.array(g)


def handover_pairs(sessions):
    """(직전 행의 목표 셀 특징, 직후 서빙 실측 SINR, 세션, 대역쌍, 직전 이웃 RSRP, 직후 서빙 RSRP)"""
    out = []
    for s in sessions:
        R = s.rows
        for i in range(1, len(R)):
            a, b = R[i - 1], R[i]
            if b.sk == a.sk or not (a.fresh and b.fresh):
                continue
            if b.sk not in a.m or b.sk == a.sk:
                continue
            out.append(dict(x=cell_feat(a.m, b.sk), sinr_post=b.sinr, sess=s.name,
                            pair=(band_of(a.sk[0]), band_of(b.sk[0])),
                            nbr_pre=a.m[b.sk][0], serv_post=b.m[b.sk][0], inter=a.sk[0] != b.sk[0]))
    return out


def _huber_irls(X, y, delta=2.0, iters=30, ridge=1e-3):
    Xb = np.c_[np.ones(len(X)), X]
    w = np.linalg.lstsq(Xb, y, rcond=None)[0]
    for _ in range(iters):
        r = y - Xb @ w
        a = np.abs(r)
        wt = np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-9))
        A = Xb.T @ (Xb * wt[:, None]) + ridge * np.eye(Xb.shape[1])
        w_new = np.linalg.solve(A, Xb.T @ (wt * y))
        if np.max(np.abs(w_new - w)) < 1e-6:
            w = w_new
            break
        w = w_new
    return w


class SinrModel:
    """kind: 'linear' (기준선, Huber δ=2) | 'lgbm' (Huber δ=2)"""

    def __init__(self, kind="lgbm", seed=0):
        self.kind, self.seed = kind, seed
        self.w = None
        self.m = None

    def fit(self, X, y):
        if self.kind == "linear":
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
            self.w = _huber_irls((X - self.mu) / self.sd, y)
        else:
            import lightgbm as lgb
            self.m = lgb.LGBMRegressor(objective="huber", alpha=2.0, n_estimators=300, learning_rate=0.05,
                                       num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, random_state=self.seed, verbose=-1, n_jobs=1)
            self.m.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if len(X) == 0:
            return np.zeros(0)
        if self.kind == "linear":
            p = np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.w
        else:
            p = self.m.predict(X)
        return np.clip(p, *CLIP)

    def table(self, sess) -> list[dict]:
        """행마다 {key: 추정 SINR} — 모든 보이는 셀"""
        keys, X = [], []
        for i, r in enumerate(sess.rows):
            for k in r.m:
                keys.append((i, k))
                X.append(cell_feat(r.m, k))
        p = self.predict(X)
        tab = [dict() for _ in sess.rows]
        for (i, k), v in zip(keys, p):
            tab[i][k] = float(v)
        return tab


def fit_sinr(sessions, kind="lgbm", seed=0) -> SinrModel:
    X, y, _ = serving_samples(sessions)
    return SinrModel(kind, seed).fit(X, y)

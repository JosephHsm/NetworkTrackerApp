"""4차 ② (12/19): 목표에 맞춘 예측 모델 3개 — "옮길까?" 순간의 (지금 셀, 후보) 쌍마다.

  p_neg   : 지금 이 후보로 옮기면 부정적 핸드오버가 될 확률 (분류)
  gain    : 앞으로 G_WIN초 동안 (후보 − 지금 셀) RSRP 평균 (회귀, dB)
  p_van   : 지금 셀이 VAN_WIN초 안에 이웃 목록에서 사라질 확률 (분류) — 강제 이동을 미리 알아채기

정답 만들기 (그 세션의 실제 기록으로, 판단 시점 뒤 값만 정답에 씀 — 입력에는 안 씀):
  gain  = 판단 뒤 G_WIN초 안의 신선한 행에서 두 셀이 다 보일 때 (후보 − 지금 셀) 평균 (둘 다 보정값)
  p_neg = 1 이면: gain < NEG_GAIN_DB(3 dB, 부정적 판정 4번 "이득 작음"과 같은 기준)
                  또는 판단 뒤 NEG_STAY_S(10초) 안에 같은 주파수 다른 셀이 후보보다 3 dB 이상 센 순간이 있음
                  (판정 2번 "잠깐 들른 셀" — 옮겨 갔다면 곧 또 떠났을 것)
          지금 셀이 사라지는 경우(p_van=1)는 0 (판정 3번 "원래 셀 사라짐 = 필요")
          ※ 핑퐁(판정 1번)은 옮긴 뒤의 행동에 달려 있어 정답으로 만들 수 없음 → 이득 작음·잠깐 들른 셀로 대신함
  p_van = 판단 뒤 VAN_WIN초 동안 신선한 행의 절반 이상에서 지금 셀이 안 보임

학습 규칙은 run_predictors.py와 같다: 바깥 모델(평가 묶음 k 제외), 안 본 데이터 모델(학습 묶음 j마다 j 제외).

python -B analysis/research_v4/targets.py --workers 5
출력: analysis_output/research_v4/c3/targets/k{k}.pkl·.json, targets/summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import features as F
import predictors as P
import prep

OUTD = C.OUT / "targets"
G_WIN, NEG_GAIN_DB, NEG_STAY_S, VAN_WIN = 30.0, 3.0, 10.0, 10.0
HP_T = dict(num_leaves=31, min_child_samples=30, learning_rate=0.03)
NAMES = ("p_neg", "gain", "p_van")


def labels(sess, i, cur, b):
    R = sess.rows
    t0 = R[i].t
    gains, n, miss, short = [], 0, 0, False
    j = i + 1
    while j < len(R) and R[j].t - t0 <= max(G_WIN, VAN_WIN):
        r = R[j]
        if r.fresh:
            dt = r.t - t0
            if dt <= VAN_WIN:
                n += 1
                miss += cur not in r.m
            if dt <= G_WIN and cur in r.m and b in r.m:
                gains.append(r.m[b][0] - r.m[cur][0])
            if dt <= NEG_STAY_S and b in r.m:
                bv = r.m[b][0]
                if any(k[0] == b[0] and k not in (b, cur) and v[0] >= bv + 3.0 for k, v in r.m.items()):
                    short = True
        j += 1
    if n == 0:
        return None
    van = miss / n >= 0.5
    gain = float(np.mean(gains)) if gains else math.nan
    if van:
        neg = 0.0
    elif math.isnan(gain):
        neg = math.nan
    else:
        neg = float(gain < NEG_GAIN_DB or short)
    return neg, gain, float(van)


def samples(sess, sinr_tab):
    """2단계 표본과 같은 순간(신선한 행, 2초에 한 번, 같은 주파수 최강 이웃이 3 dB 이상)·같은 후보(최대 3개)"""
    R = sess.rows
    out, last_t = [], -1e9
    for i, r in enumerate(R):
        if not r.fresh or r.t - last_t < F.S2_MIN_GAP:
            continue
        cur = r.sk
        cands = sorted((k for k in r.m if k != cur and k[0] == cur[0]), key=lambda k: -r.m[k][0])[:F.N_CAND]
        if not cands or r.m[cands[0]][0] - r.m[cur][0] < C.A3_DB:
            continue
        last_t = r.t
        for b in cands:
            lab = labels(sess, i, cur, b)
            if lab is None:
                continue
            tab, _ = F.decision_features(sess, i, cur, b, None, sinr_tab[i] if sinr_tab else None)
            out.append((sess.name, i, tab, lab))
    return out


def build(ss, fold, k):
    p = C.OUT / "cache" / f"targets_k{k}_{C.data_hash(ss)}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    tabs = prep.sinr_tables(ss, fold, k)
    rows = []
    for s in ss:
        rows += samples(s, tabs[s.name])
    D = dict(sess=np.array([r[0] for r in rows]), i=np.array([r[1] for r in rows]),
             tab=np.stack([r[2] for r in rows]), Y=np.array([r[3] for r in rows], float))
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(D, open(p, "wb"))
    return D


class Triple:
    """세 모델 묶음. predict(tab) → (n, 3) [p_neg, gain, p_van]"""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, D, mask):
        self.m = []
        for j, task in enumerate(("cls", "reg", "cls")):
            y = D["Y"][:, j]
            ok = mask & ~np.isnan(y)
            m = P.TabModel("lgbm", task, HP_T, self.seed, P.TAB2)
            m.fit(D["tab"][ok], None, y[ok], D["sess"][ok])
            self.m.append(m)
        return self

    def predict(self, tab):
        return np.stack([m.predict(tab, None) for m in self.m], 1)


def metrics(Y, Pp, era):
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    for name, idx in (("all", np.ones(len(Y), bool)), ("new", era == "new")):
        o = {"n": int(idx.sum())}
        for j, nm in ((0, "p_neg"), (2, "p_van")):
            ok = idx & ~np.isnan(Y[:, j])
            y = Y[ok, j]
            if 0 < y.sum() < len(y):
                o[nm] = dict(base=round(float(y.mean()), 3), pr_auc=round(float(average_precision_score(y, Pp[ok, j])), 3),
                             roc_auc=round(float(roc_auc_score(y, Pp[ok, j])), 3))
        ok = idx & ~np.isnan(Y[:, 1])
        if ok.sum():
            y, p = Y[ok, 1], Pp[ok, 1]
            o["gain"] = dict(mae=round(float(np.mean(np.abs(p - y))), 2),
                             mae_const=round(float(np.mean(np.abs(np.median(y) - y))), 2),
                             sign_acc_3db=round(float(np.mean((p >= 3) == (y >= 3))), 3), base_ge3=round(float(np.mean(y >= 3)), 3))
        out[name] = o
    return out


def task(k):
    t0 = time.time()
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    D = build(ss, fold, k)
    fo = np.array([fold[s] for s in D["sess"]])
    era = np.array(["new" if n.split("_")[2] >= C.NEW_FROM else "old" for n in D["sess"]])
    train_folds, _ = C.split(fold, k)
    outer = Triple().fit(D, np.isin(fo, train_folds))
    mt = fo == k
    pt = outer.predict(D["tab"][mt])
    oof = {j: Triple().fit(D, np.isin(fo, train_folds) & (fo != j)) for j in train_folds}
    res = dict(k=k, n=int(len(D["Y"])), n_test=int(mt.sum()), test=metrics(D["Y"][mt], pt, era[mt]),
               label_rate=dict(p_neg=float(np.nanmean(D["Y"][:, 0])), p_van=float(np.nanmean(D["Y"][:, 2]))),
               elapsed_s=round(time.time() - t0, 1))
    OUTD.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(outer=outer, oof=oof), open(OUTD / f"k{k}.pkl", "wb"))
    C.dump(OUTD / f"k{k}.json", res)
    return k, res


class _Unpickler(pickle.Unpickler):
    """targets.py를 직접 실행해 저장하면 클래스가 __main__.Triple로 기록됨 → 이 모듈에서 찾게 함"""
    def find_class(self, module, name):
        if module in ("__main__", "__mp_main__") and name in globals():
            return globals()[name]
        return super().find_class(module, name)


class TargetBank:
    """정책용: 세션의 묶음 j를 뺀 모델(oof[j]), 평가 세션은 바깥 모델. 반환 (p_neg, gain, p_van)."""

    def __init__(self, k, fold):
        d = _Unpickler(open(OUTD / f"k{k}.pkl", "rb")).load()
        self.outer, self.oof, self.fold, self.cache = d["outer"], d["oof"], fold, {}

    def __call__(self, c):
        key = (c.sess.name, c.i, c.cur, c.b)
        v = self.cache.get(key)
        if v is None:
            if c.b is None:
                v = (0.5, 0.0, 0.0)
            else:
                tab, _ = F.decision_features(c.sess, c.i, c.cur, c.b, None, c.sinr_row)
                m = self.oof.get(self.fold[c.sess.name], self.outer)
                pr = m.predict(tab[None])[0]
                v = tuple(float(x) if math.isfinite(x) else 0.0 for x in pr)
            self.cache[key] = v
        return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    prep.prepare_all(ss, fold, stages=())
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(task, k) for k in range(C.N_FOLDS)]):
            k, r = f.result()
            res[k] = r
            print(f"k{k}: n={r['n']} test={json.dumps(r['test']['new'], ensure_ascii=False)}", flush=True)
    C.dump(OUTD / "summary.json", {str(k): res[k] for k in sorted(res)})


if __name__ == "__main__":
    main()

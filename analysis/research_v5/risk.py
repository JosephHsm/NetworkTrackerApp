"""5차 1단계 '핑퐁 위험' 예측을 새 데이터까지 넣어 다시 학습. 실제 망이 옮긴 순간 직전 정보 → 30초 안에 되돌아오나.
모델: rule(간단 규칙) · logistic · lgbm · xgb. 묶음마다 검증 묶음 PR-AUC로 고른다. 이동 이력(머문 시간 등)을 쓰므로 판단할 때 바로 계산.
python -B analysis/research_v5/risk.py  → pred/risk_k{k}.pkl, pred/risk.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, features as F, predictors as P, prep

PD = C.OUT / "pred"
KINDS = ("rule", "logistic", "lgbm", "xgb")
I0 = F.NAMES.index("dwell")


def fit(name, hp, D, m, trials=100):
    mod = P.make(1, name, hp, 0, trials)
    return mod.fit(D["tab"][m], D["seq"][m], D["y"][m], D["sess"][m])


def one(a):
    k, name = a
    ss = C.load_sessions(); fold = C.make_folds(ss)
    D = prep.samples(ss, fold, k, 1)
    fo = np.array([fold[s] for s in D["sess"]]); tr, v = C.split(fold, k)
    best = None
    for hp in P.candidates(1, name):
        m = fit(name, hp, D, np.isin(fo, tr) & (fo != v))
        sc = P.cls_metrics(D["y"][fo == v], m.predict(D["tab"][fo == v], None)).get("pr_auc", 0)
        if best is None or sc > best[0]: best = (sc, hp)
    hp = best[1]
    outer = fit(name, hp, D, np.isin(fo, tr))
    oof = {j: fit(name, hp, D, np.isin(fo, tr) & (fo != j)) for j in tr}
    t = fo == k
    return k, name, best[0], hp, outer, oof, D["y"][t], outer.predict(D["tab"][t], None), D["act"][t], D["is_cand"][t]


def _samp(k):
    ss = C.load_sessions(); prep.samples(ss, C.make_folds(ss), k, 1)


class Risk:
    """gid별 특징 + 판단 순간 이동 이력 → 핑퐁 확률"""
    def __init__(self, k, feat, g_fold):
        d = pickle.load(open(PD / f"risk_k{k}.pkl", "rb"))
        self.name, self.feat, self.gf, self.cache = d["name"], feat, g_fold, {}
        self.m = {**d["oof"], k: d["outer"]}
        if self.name == "logistic":
            self.lin = {}
            for j, m in self.m.items():
                w, b = m.m.coef_[0], float(m.m.intercept_[0])
                cal = m.cal.m
                self.lin[j] = (m.imp.mu, m.imp.sd, w, b, (float(cal.coef_[0, 0]), float(cal.intercept_[0])) if cal is not None else None, m.cal)
    def __call__(self, c):
        key = (c.gid, round(c.dwell), c.ho30, round(c.since))
        v = self.cache.get(key)
        if v is None:
            x = self.feat[c.gid].copy()
            x[I0:I0 + 4] = min(round(c.dwell), 300), c.ho30, float(c.recent_b), round(c.since)
            j = int(self.gf[c.gid])
            if self.name == "logistic":
                mu, sd, w, b, cal, _ = self.lin[j]
                z = np.clip((np.where(np.isnan(x), mu, x) - mu) / sd, -10, 10) @ w + b
                v = float(1 / (1 + np.exp(-(cal[0] * z + cal[1])))) if cal else 0.0
            else:
                v = float(self.m[j].predict(x[None], None)[0])
            if len(self.cache) > 150_000:          # 끝없이 커지지 않게
                self.cache.clear()
            self.cache[key] = v
        return v


def main():
    t0 = time.time(); PD.mkdir(parents=True, exist_ok=True)
    import json
    with ProcessPoolExecutor(20) as ex:
        list(ex.map(_samp, range(5)))
        R = list(ex.map(one, [(k, n) for k in range(5) for n in KINDS]))
    out = dict(models={}, chosen={})
    for n in KINDS:
        r = [x for x in R if x[1] == n]
        y, p, a = (np.concatenate([x[i] for x in r]) for i in (6, 7, 8))
        ic = np.concatenate([x[9] for x in r]).astype(bool)
        out["models"][n] = dict(all=P.cls_metrics(y, p), cand=P.cls_metrics(y[ic], p[ic]), val=[x[2] for x in r],
                                act={q: P.cls_metrics(y[a == q], p[a == q]) for q in sorted(set(a))})
        m = out["models"][n]
        print(n, "n", m["all"]["n"], "비율 %.3f" % (m["all"]["pos"] / m["all"]["n"]), "PR %.3f ROC %.3f" % (m["all"]["pr_auc"], m["all"]["roc_auc"]),
              "| 후보순간 PR %.3f ROC %.3f" % (m["cand"]["pr_auc"], m["cand"]["roc_auc"]), {q: round(v.get("roc_auc", 0), 2) for q, v in m["act"].items()}, "검증", np.round(m["val"], 3))
    for k in range(5):
        r = max((x for x in R if x[0] == k and x[1] != "rule"), key=lambda x: x[2])
        out["chosen"][k] = r[1]
        pickle.dump(dict(name=r[1], hp=r[3], outer=r[4], oof=r[5]), open(PD / f"risk_k{k}.pkl", "wb"))
    C.dump(PD / "risk.json", out)
    print(out["chosen"], f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

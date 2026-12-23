"""5차 2-3·2-4: 예측 모델이 실제로 쓸모 있나 (수단·속도 × 범위). 시험 묶음에서, 실제 망이 붙어 있던 셀 기준 판단 순간(2초에 한 번)만.
 ① 신호 예측: 'H초 뒤에도 후보가 더 셀까'를 맞힌 비율 — '그대로' 가정과 비교
 ② 이동 쓸모 예측: 신호 차이(margin)만 볼 때와 비교한 구별력, '3 dB면 옮김' 대로 옮겼을 때 100번 중 헛걸음 수 vs 예측이 고른 절반
python -B analysis/research_v5/eval_pred.py → eval_pred.json
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, contexts as X
from sklearn.metrics import roc_auc_score
PD = C.OUT / "pred"
z = np.load(X.D / "samp.npz"); L = np.load(PD / "labels.npy")
new = z["fold"] >= 0; use = z["samp"] & z["serv"] & new
sp = z["speed"] * 3.6; act, mg, fo = z["act"], z["margin"], z["fold"]
G = {"전체": use, **{a: use & (act == a) for a in ("car", "subway", "ktx")},
     **{f"{lo}-{hi}km/h": use & (sp >= lo) & (sp < hi) for lo, hi in ((0, 20), (20, 60), (60, 120), (120, 400))}}
def pick(nm): 
    o = None
    for k in range(5):
        a = np.load(PD / f"{nm}_k{k}.npy", mmap_mode="r")
        if o is None: o = np.zeros(a.shape, np.float32)
        o[fo == k] = a[fo == k]
    return o
def boot(f, sess, n=300):
    u = np.unique(sess); r = np.random.default_rng(0); ix = {s: np.where(sess == s)[0] for s in u}; v = []
    for _ in range(n):
        j = np.concatenate([ix[s] for s in r.choice(u, len(u))])
        try: v.append(f(j))
        except ValueError: pass
    return [round(float(np.nanpercentile(v, q)), 3) for q in (2.5, 97.5)]
out = {}
for qi, w in enumerate((10, 20, 30)):
    S, ts = pick(f"sig_h{w}"), np.load(PD / f"true_sig_h{w}.npy"); T, Y = pick(f"tgt_w{w}"), L[:, qi * 3: qi * 3 + 3]
    for g, m in G.items():
        o = {}
        ok = m & ~np.isnan(ts).any(1); d = mg + ts[:, 1] - ts[:, 0]; ok &= d != 0
        if ok.sum() > 50:
            y = d[ok] > 0; p = (mg + S[:, 1] - S[:, 0])[ok]
            o["signal"] = dict(n=int(ok.sum()), stay_stronger=round(float(y.mean()), 3), model=round(float(np.mean((p > 0) == y)), 3),
                               mae=round(float(np.abs(p - d[ok]).mean()), 2), mae_same=round(float(np.abs(mg[ok] - d[ok]).mean()), 2))
        ok = m & ~np.isnan(Y[:, 0])
        if ok.sum() > 50 and 0 < Y[ok, 0].mean() < 1:
            y, p, mm, se = Y[ok, 0], T[ok, 0], mg[ok], z["names"][ok]
            half, hm = p <= np.median(p), mm >= np.median(mm)
            o["bad"] = dict(n=int(ok.sum()), base=round(float(y.mean()), 3), auc=round(roc_auc_score(y, p), 3), auc_margin=round(roc_auc_score(y, -mm), 3),
                            half=round(float(y[half].mean()), 3), half_margin=round(float(y[hm].mean()), 3), worst=round(float(y[~half].mean()), 3))
            if g in ("전체", "car", "subway", "ktx"):
                o["bad"]["ci_diff_auc"] = boot(lambda j: roc_auc_score(y[j], p[j]) - roc_auc_score(y[j], -mm[j]), se)
            gg = ok & ~np.isnan(Y[:, 1]); o["gain"] = dict(mae=round(float(np.abs(T[gg, 1] - Y[gg, 1]).mean()), 2), mae_margin=round(float(np.abs(mg[gg] - Y[gg, 1]).mean()), 2),
                                                          mae_const=round(float(np.abs(np.median(Y[gg, 1]) - Y[gg, 1]).mean()), 2))
        ok = m & ~np.isnan(Y[:, 2])
        if ok.sum() > 50 and 0 < Y[ok, 2].mean() < 1: o["van"] = dict(base=round(float(Y[ok, 2].mean()), 3), auc=round(roc_auc_score(Y[ok, 2], T[ok, 2]), 3))
        out[f"{w}|{g}"] = o; print(w, g, json.dumps(o, ensure_ascii=False))
C.dump(C.OUT / "eval_pred.json", out)

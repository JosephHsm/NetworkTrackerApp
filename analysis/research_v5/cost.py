"""5차 2-5 경량화: 판단 비용 측정 (이 PC의 CPU 한 코어). 언어 모델이 아니라서 토큰은 0. 파라미터 수, 곱셈 횟수(MAC), 크기, 판단 1회 시간.
시간 = 실제 판단 순간 3,000개를 하나씩 넣어 잰 중앙값·99%. 입력 만들기(신호 요약)와 신경망 계산을 따로 잰다.
python -B analysis/research_v5/cost.py → cost.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import pickle, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents as A, common as C, contexts as X, features as F, prep
PD = C.OUT / "pred"
def tm(f, xs):
    t = []
    for x in xs[:200]: f(x)
    for x in xs:
        a = time.perf_counter_ns(); f(x); t.append(time.perf_counter_ns() - a)
    return dict(median_us=round(float(np.median(t)) / 1e3, 1), p99_us=round(float(np.percentile(t, 99)) / 1e3, 1))
def main():
    k = 3; ss = C.load_sessions(); tabs = prep.sinr_tables(ss, C.make_folds(ss), k)
    meta = pickle.load(open(X.D / "meta.pkl", "rb")); z = np.load(X.D / "samp.npz")
    g = np.random.default_rng(0).choice(np.where(z["samp"] & (z["fold"] == k))[0], 3000)
    M = [(ss[meta[i][0]], *meta[i][1:]) for i in g]
    out = {"decisions_per_hour": None, "tokens": 0, "steps": {}, "nets": {}}
    out["steps"]["입력 만들기(판단 모델)"] = tm(lambda m: X.obs_base(m[0], m[1], m[2], m[3], m[4], tabs[m[0].name][m[1]]), M)
    out["steps"]["입력 만들기(예측 모델, 60초 요약)"] = tm(lambda m: F.decision_features(m[0], m[1], m[2], m[3], None, tabs[m[0].name][m[1]], want_seq=False)[0], M)
    feat = np.load(X.D / f"feat_k{k}.npy")[g]; obs = np.load(X.D / f"obs_k{k}.npy")[g]
    import json
    V4 = C.ROOT / "analysis_output/research_v4/c3/pred_h10/s2/lgbm"
    s2 = pickle.load(open(V4 / f"k{k}.pkl", "rb"))["outer"].m; t3 = pickle.load(open(PD / f"tgt_w20_k{k}.pkl", "rb")); rk = pickle.load(open(PD / f"risk_k{k}.pkl", "rb"))
    def trees(ms):
        n = nodes = size = 0
        for m in ms:
            b = getattr(m.m, "booster_", None)
            if b is not None:
                d = b.dump_model(); n += len(d["tree_info"]); nodes += sum(t["num_leaves"] * 2 - 1 for t in d["tree_info"]); size += len(b.model_to_string())
        return dict(trees=n, nodes=nodes, kb=round(size / 1024, 1))
    out["steps"]["신호 예측(트리 2개 모델)"] = dict(tm(lambda x: [m.predict(x[None], None) for m in s2], list(feat)), **trees(s2))
    out["steps"]["이동 쓸모 예측(트리 3개 모델)"] = dict(tm(lambda x: [m.predict(x[None], None) for m in t3], list(feat)), **trees(t3))
    m = rk["outer"]; f1 = np.nan_to_num(feat)
    out["steps"][f"핑퐁 위험({rk['name']})"] = dict(tm(lambda x: m.predict(x[None], None), list(f1)), params=int(f1.shape[1] + 1) if rk["name"] == "logistic" else None)
    for h in (4, 8, 16, 32, 64, 128):
        n = A.Net(A.init_params(X.N_OBS, 2, h, 0)); mac = X.N_OBS * h + h * h + h * 2
        out["nets"][h] = dict(params=len(n.w), mac=mac, kb=round(len(n.w) * 4 / 1024, 2), kb_int8=round(len(n.w) / 1024, 2), **tm(n.f, list(obs)))
    n_dec = sum(1 for s in ss if s.era == "new"); hrs = sum(s.t[-1] - s.t[0] for s in ss if s.era == "new") / 3600
    out["ask_per_hour_max"] = round(float((z["samp"] & z["serv"] & (z["fold"] >= 0)).sum() * 2 / hrs))
    C.dump(C.OUT / "cost.json", out); print(json.dumps(out, ensure_ascii=False, indent=1))
main()

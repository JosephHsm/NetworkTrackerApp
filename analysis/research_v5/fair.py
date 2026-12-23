"""AI와 규칙의 마지막 비교: 규칙을 두 가지 기준으로 고른 것(점수 기준 thr_one, AI와 같은 벌점 기준 thr_forced)과 비교.
불필요 감소·신호·점수·끊김(실제 망 핸드오버 100번당) + 95% 구간, 보정값 3·2.5·2 dB → c3/fair.json. 결과를 본 뒤에 추가한 비교임."""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, summ as S
B, out, L = C.BASE_OUT, {}, .2
for c in ("c3", "c2.5", "c2"):
    P = B / c / "policy"
    g = collections.defaultdict(list)
    for r in S.load("main", P) + S.load("base", P) + S.load("rulef", P):
        k = S.key(r)
        if k in {("rule", "thr_one"), ("rule", "thr_forced"), ("rule", "pred10")} or k[1] in ("A", "Sac"):
            g[k].append(r)
    D = {k: S.fold_rows(v) for k, v in g.items()}
    ns = sorted(next(iter(D[("rule", "thr_one")].values())))
    any_ = next(iter(D[("rule", "thr_one")].values()))
    n0, u0 = (np.array([any_[n][1][q] for n in ns], float) for q in ("ho", "un"))
    M = {k: {q: np.array([[x[n][0][q] for n in ns] for x in d.values()], float) for q in ("un", "forced", "rsrp_w", "serv_w", "w")} for k, d in D.items()}
    F = B / c / "rulebest.json"                       # 시험 데이터를 보고 고른 규칙: 점수가 가장 높은 것, 벌점 합계가 가장 좋은 것
    if F.exists():
        for nm, w in (("best_score", 0.0), ("best_total", .6)):
            R_ = json.loads(F.read_text(encoding="utf-8"))
            G_ = [np.array([x["s"][n] for n in ns], float).T for x in R_]
            J_ = [1 - g_[0].sum() / u0.sum() + L * (g_[2] - g_[3]).sum() / g_[4].sum() - w * g_[1].sum() / u0.sum() for g_ in G_]
            b = int(np.argmax(J_))
            M[("rule", nm)] = {q: G_[b][j][None] for j, q in enumerate(("un", "forced", "rsrp_w", "serv_w", "w"))}
            print(c, nm, R_[b]["p"], round(J_[b], 3))
    rng = np.random.default_rng(0)
    I = [np.arange(len(ns)), *rng.integers(0, len(ns), (1000, len(ns)))]

    def stat(m, i, z):
        un = 1 - m["un"][z][:, i].sum(1).mean() / u0[i].sum()
        sg = ((m["rsrp_w"] - m["serv_w"])[z][:, i].sum(1) / m["w"][z][:, i].sum(1)).mean()
        fo = m["forced"][z][:, i].sum(1).mean()
        # 다섯째: AI가 받는 벌점을 모두 합친 점수 = 불필요 감소 + 0.2 × 신호 − 끊김 (끊김 1건 = 불필요 0.6건)
        return np.array([un, sg, un + L * sg, 100 * fo / n0[i].sum(), un + L * sg - .6 * fo / u0[i].sum()])
    for k, m in sorted(M.items()):
        s = len(m["un"])
        Z = [np.arange(s), *rng.integers(0, s, (1000, s))]
        o = out[f"{c}|{k[0]}|{k[1]}"] = dict(v=[round(float(x), 4) for x in stat(m, I[0], Z[0])])
        for rn in ("thr_one", "thr_forced", "best_score", "best_total"):
            if k[0] == "rule":
                continue
            r = M[("rule", rn)]
            d = np.array([stat(m, i, z) - stat(r, i, [0]) for i, z in zip(I, Z)])
            o[rn] = [[round(float(d[0, q]), 4), *(round(float(x), 4) for x in np.percentile(d[1:, q], (2.5, 97.5)))] for q in range(5)]
        print(c, *k, "불필요 {:.1%} 신호 {:+.2f} 점수 {:.3f} 끊김 {:.1f} 합계 {:.3f}".format(*o["v"]),
              *("| {}: ".format(rn) + " ".join(f"{t}{v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]" for t, v in zip(("불", "신", "점", "끊", "합"), o[rn])) for rn in ("thr_one", "best_score", "best_total") if rn in o))
C.dump(C.OUT / "fair.json", out)

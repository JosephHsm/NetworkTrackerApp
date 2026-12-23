"""끊겨서 옮긴 횟수(실제 망의 전체 핸드오버 100번당)를 규칙과 비교. 보정값 3·2.5·2 dB. 결과를 본 뒤에 추가한 비교임 → c3/forced.json"""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, summ as S
B = C.BASE_OUT if hasattr(C, "BASE_OUT") else C.OUT.parent
out = {}
for c in ("c3", "c2.5", "c2"):
    P = B / c / "policy"
    g = collections.defaultdict(list)
    for r in S.load("main", P) + S.load("base", P):
        k = S.key(r)
        if k in {("rule", "thr_one"), ("rule", "pred10")} or k[1] in ("A", "Sac"):
            g[k].append(r)
    D = {k: S.fold_rows(v) for k, v in g.items()}
    rule = next(iter(D[("rule", "thr_one")].values()))
    ns = sorted(rule)
    n0 = np.array([rule[n][1]["ho"] for n in ns], float)
    f = lambda x: np.array([x[n][0]["forced"] for n in ns], float)
    rng = np.random.default_rng(0)
    I = rng.integers(0, len(ns), (2000, len(ns)))
    for k, d in sorted(D.items()):
        A = np.array([f(x) for x in d.values()]); R = f(rule)
        J = rng.integers(0, len(A), (2000, len(A)))
        bs = [((A[j][:, i].sum(1).mean() - R[i].sum()) / n0[i].sum()) * 100 for i, j in zip(I, J)]
        v = [100 * A.sum(1).mean() / n0.sum(), 100 * (A.sum(1).mean() - R.sum()) / n0.sum(), *np.percentile(bs, (2.5, 97.5))]
        out[f"{c}|{k[0]}|{k[1]}"] = [round(float(x), 2) for x in v]
        print(c, *k, "끊김 {:.1f} | 규칙 대비 {:+.1f} [{:+.1f}, {:+.1f}]".format(*v))
C.dump(C.OUT / "forced.json", out)

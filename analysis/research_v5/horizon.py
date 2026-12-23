"""2-3 보충: 벌점 방식(S)과 입력 방식(T·B)에서 예측 범위끼리 직접 비교 (20초 기준, 세 모델 × 시드 5개를 묶은 평균, 95% 구간).
python -B -X utf8 analysis/research_v5/horizon.py → horizon.json"""
import collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, summ as S

g = collections.defaultdict(list)
for r in S.load("main"):
    g[r["config"]].append(r)
pool = lambda rs: {f"{p}{s}": x for p in ("dqn", "ppo", "sac") for s, x in S.fold_rows([r for r in rs if r["policy"] == p]).items()}
cut = lambda d, a: {s: {n: v for n, v in x.items() if a == "all" or S.act(n) == a} for s, x in d.items()}
rule = S.ref_of("rule", "thr_one")
out = {}
for f in ("S", "T", "B"):
    D = {h: pool(g[f + h]) for h in ("10", "20", "30", "dw", "ac")}
    for a in ("all", "car", "subway", "ktx"):
        for h in D:
            o = out.setdefault(f + h, {}).setdefault(a, {})
            if h != "20":
                o["vs20"] = S.pair_ci(cut(D[h], a), cut(D["20"], a), 600)["score"]
            if f == "S":
                o["vsRule"] = S.pair_ci(cut(D[h], a), cut({s: next(iter(rule.values())) for s in D[h]}, a), 600)["score"]
            print(f + h, a, {k: "{:+.3f}[{:+.3f},{:+.3f}]".format(*v) for k, v in o.items()})
C.dump(C.OUT / "horizon.json", out)

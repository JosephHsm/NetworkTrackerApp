"""벌점 방식이 왜 좋아졌는지: Sac(예측 벌점)·Kac(고정 벌점)·Zac(정답 벌점)·A(예측 없음)를 서로 직접 비교. 모델별 + 세 모델 묶음 → why.json"""
import collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, summ as S
g = collections.defaultdict(list)
for r in S.load("main") + S.load("ablate"):
    if r["config"] in ("A", "Sac", "S10", "S20", "S30", "Sdw", "Kac", "Zac"):
        g[(r["policy"], r["config"])].append(r)
D = {k: S.fold_rows(v) for k, v in g.items()}
for c in {k[1] for k in D}:
    D[("all", c)] = {f"{p}{s}": x for p in ("dqn", "ppo", "sac") for s, x in D[(p, c)].items()}
rule = next(iter(S.ref_of("rule", "thr_one").values())); pred = next(iter(S.ref_of("rule", "pred10").values()))
out = {}
for p in ("dqn", "ppo", "sac", "all"):
    for a, b in (("Kac", "A"), ("Sac", "Kac"), ("Zac", "Sac"), ("Zac", "Kac"), ("Kac", "규칙"), ("Sac", "규칙"), ("Sac", "예측 규칙"), ("Kac", "예측 규칙")):
        ref = {s: rule if b == "규칙" else pred for s in D[(p, a)]} if "규칙" in b else D[(p, b)]
        v = out[f"{p}|{a}|{b}"] = S.pair_ci(D[(p, a)], ref)
        print(f"{p:4s}{a} − {b:6s} 불필요 {v['un_red'][0]:+.3f}[{v['un_red'][1]:+.3f},{v['un_red'][2]:+.3f}] 신호 {v['sig'][0]:+.2f}[{v['sig'][1]:+.2f},{v['sig'][2]:+.2f}] 점수 {v['score'][0]:+.3f}[{v['score'][1]:+.3f},{v['score'][2]:+.3f}]")
C.dump(C.OUT / "why.json", out)

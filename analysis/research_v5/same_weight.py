"""신호 비중 w마다 같은 비중으로 고른 규칙(thr_one@w)과 AI(goal w)를 비교. 점수 = 불필요 감소 + λ(w)·신호(dB), λ = 0.2·w/0.17. 세션 부트스트랩 95% 구간.
python -B -X utf8 analysis/research_v5/same_weight.py → c3/same_weight.json"""
import os
os.environ.setdefault("RV5_NO_TORCH", "1")
import collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, env as E, run as R, summ as M

out, g = {}, collections.defaultdict(list)
for r in M.load("reward") + [r for r in M.load("main") if r["config"] == "A" and r["seed"] < 3]:
    if r["reward"] == "goal":
        g[(r["policy"], r["w"])].append(r)
rule = collections.defaultdict(list)
for r in M.load("base"):
    if r["name"].startswith("thr_one"):
        rule[float(r["name"].split("@")[1]) if "@" in r["name"] else R.W0].append(r)
for (p, w), rs in sorted(g.items()):
    E.SCORE_DB = R.W0 and 0.2 * w / R.W0                 # pair_ci가 이 값을 점수 비율로 씀
    o = M.pair_ci(M.fold_rows(rs), M.fold_rows(rule[w]), 1000)
    out[f"{p}|{w:g}"] = o
    print(p, w, "불필요 {:+.3f}[{:+.3f},{:+.3f}]".format(*o["un_red"]), "신호 {:+.3f}[{:+.3f},{:+.3f}]".format(*o["sig"]), "점수 {:+.3f}[{:+.3f},{:+.3f}]".format(*o["score"]))
C.dump(C.OUT / "same_weight.json", out)

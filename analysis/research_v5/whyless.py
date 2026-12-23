"""왜 AI가 덜 끊기나: 지금 셀이 약할 때와 셀 때, 같은 신호 차이에서 얼마나 자주 옮기는지 (PPO·DQN, 시드 5개). → c3/whyless.json"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, data as D, env as E, run as R, trace as TR


def job(a):
    ag, _ = TR.make(*a)
    act0, rows = ag.act, []

    def spy(c):
        x = act0(c)
        rows.append((v.v[c.i][c.cur], c.margin, bool(c.recent_b), int(x)))
        return x
    ag.act = spy
    for v in D.ctx(a[0])["test"]:
        E.run(v, ag, E.Cfg(w_sig=R.W0))
    return a[1], a[2], rows


if __name__ == "__main__":
    from summ import load
    J = [(r["k"], r["policy"], r["config"], r["seed"], r["id"], r["hp"]) for r in load("main") + load("final") if (r["policy"], r["config"]) in {("ppo", "A"), ("ppo", "Sac"), ("dqn", "Sac")} and (R.MOD / f"{r['id']}.npy").exists()]
    J = list({a[:4]: a for a in J}.values())
    print(len(J), "모델")
    out, g = {}, {}
    with ProcessPoolExecutor(12) as ex:
        for p, c, r in ex.map(job, J):
            g.setdefault(f"{p}|{c}", []).extend(r)
    for k, r in g.items():
        r = np.array(r, float)
        r = r[r[:, 2] == 0]
        for lo, hi in ((-200, -110), (-110, -100), (-100, -90), (-90, 0)):
            for m0, m1 in ((3, 5), (5, 8), (8, 12)):
                m = (r[:, 0] >= lo) & (r[:, 0] < hi) & (r[:, 1] >= m0) & (r[:, 1] < m1)
                out[f"{k}|{lo}|{m0}"] = [int(m.sum()), round(float(r[m, 3].mean()), 4) if m.any() else None]
        print(k, len(r)); [print("  지금 셀", lo, {m0: out[f"{k}|{lo}|{m0}"] for m0 in (3, 5, 8)}) for lo in (-200, -110, -100, -90)]
    C.dump(C.OUT / "whyless.json", out)

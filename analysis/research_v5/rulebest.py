"""규칙이 낼 수 있는 최대치: 시험 데이터 전체를 보고 값 3개를 격자로 고른다(반칙이지만 규칙에 가장 유리한 조건). → c*/rulebest.json
RV3_CORR=2|2.5|(없음) python -B -X utf8 analysis/research_v5/rulebest.py"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("RV5_NO_TORCH", "1")
import itertools, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, data as D, env as E, run as R
GRID = list(itertools.product([x / 2 for x in range(0, 17)], (0, 1, 3), (0, 3, 6, 9, 12, 16)))
K = ("un", "forced", "rsrp_w", "serv_w", "w", "ho")


def job(k):
    TS, cfg = D.ctx(k)["test"], E.Cfg(w_sig=R.W0)
    return [{v.name: [E.run(v, R.Rule(*({a: x for a in C.ACTS} for x in g)), cfg)[0][q] for q in K] for v in TS} for g in GRID]


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        P = list(ex.map(job, range(5)))
    out = [dict(p=g, s={n: v for f in P for n, v in f[i].items()}) for i, g in enumerate(GRID)]
    C.dump(C.OUT / "rulebest.json", out)
    print(C.OUT.name, len(out), round(time.time() - t0), "초")

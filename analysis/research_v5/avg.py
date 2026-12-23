"""판단 순간마다 최근 5·15·30·60초 평균 신호 차이(후보 − 지금 셀, dB). 과거 값만 씀. run.py의 M 구성 입력.
예측 모델이 주는 이득이 '최근 평균을 알려준 것'과 다른지 가리려고 만듦. python -B analysis/research_v5/avg.py → contexts/avg.npy"""
import pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, contexts as X
WIN = (5, 15, 30, 60)


def main():
    ss = C.load_sessions()
    meta = pickle.load(open(X.D / "meta.pkl", "rb"))
    out = np.zeros((len(meta), len(WIN)), np.float32)
    for g, (si, i, cur, b, mg) in enumerate(meta):
        R, t0, acc, n, j, w = ss[si].rows, ss[si].rows[i].t, 0.0, 0, i, 0
        while w < len(WIN):
            if j < 0 or t0 - R[j].t > WIN[w]:
                out[g, w] = acc / max(n, 1)
                w += 1
                continue
            r = R[j]
            if r.fresh:
                x, y = r.m.get(cur), r.m.get(b)
                if x is not None and y is not None:
                    acc += y[0] - x[0]
                    n += 1
            j -= 1
    np.save(X.D / "avg.npy", out)
    print("avg", out.shape, "평균", out.mean(0).round(2), "지금", np.mean([m[4] for m in meta]).round(2))


if __name__ == "__main__":
    main()

"""1·2단계 단독 비교 (5절, R2·R3) + 정책용 '안 본 데이터' 예측 모델 저장 (8절).

python -B analysis/research_v2/run_predictors.py [--stage 1 2] [--models ...] [--folds 0 1 2 3 4] [--workers 10]

바깥 묶음 k마다:
  1) 설정 고르기: 후보(최대 8개)를 학습 4묶음 중 검증 묶음 v를 뺀 3묶음으로 학습 → v에서 점수(PR-AUC / MAE)
  2) 바깥 모델: 고른 설정으로 학습 4묶음 전체 학습 → 평가 묶음 k 점수 (정책 평가 세션에서 쓰는 모델)
  3) 안 본 데이터 모델: 학습 묶음 j마다 j를 뺀 3묶음으로 학습 (정책 학습 세션 j에서 쓰는 모델)
출력: analysis_output/research_v2/pred/s{stage}/{model}/k{k}.pkl·.json, pred/stage{1,2}_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import predictors as P
import prep

PRED = C.OUT / "pred"


def model_path(stage, name, k):
    return PRED / f"s{stage}" / name / f"k{k}.pkl"


def _score(stage, y, p):
    if stage == 1:
        return P.cls_metrics(y, p).get("pr_auc", 0.0)
    return -float(np.mean(np.abs(p - y)))


def _fit(stage, name, hp, D, mask, seed=0, ykey="y"):
    y = D[ykey][mask]
    ok = ~np.isnan(y)
    idx = np.where(mask)[0][ok]
    m = P.make(stage, name, hp, seed, horizon=float(ykey[1:]) if ykey != "y" else 10.0)
    return m.fit(D["tab"][idx], D["seq"][idx], D[ykey][idx], D["sess"][idx])


def task(stage, name, k, seed=0):
    t0 = time.time()
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    D = prep.samples(ss, fold, k, stage)
    fo = np.array([fold[s] for s in D["sess"]])
    train_folds, v = C.split(fold, k)
    y = D["y"]
    valid = ~np.isnan(y)

    # 1) 설정 고르기
    search = []
    for hp in P.candidates(stage, name):
        m = _fit(stage, name, hp, D, np.isin(fo, train_folds) & (fo != v), seed)
        mv = (fo == v) & valid
        search.append(dict(hp=hp, val=_score(stage, y[mv], m.predict(D["tab"][mv], D["seq"][mv]))))
    best = max(search, key=lambda r: r["val"])
    hp = best["hp"]

    # 2) 바깥 모델
    outer = _fit(stage, name, hp, D, np.isin(fo, train_folds), seed)
    mt = (fo == k) & valid
    pt = outer.predict(D["tab"][mt], D["seq"][mt])
    res = dict(stage=stage, model=name, k=k, hp=hp, val=best["val"], search=search,
               test_sess=D["sess"][mt].tolist(), test_i=D["i"][mt].tolist(), test_y=y[mt].tolist(), test_p=pt.tolist())
    if stage == 1:
        res["test"] = P.cls_metrics(y[mt], pt)
        res["test_intra"] = P.cls_metrics(y[mt & ~D["inter"]], outer.predict(D["tab"][mt & ~D["inter"]], D["seq"][mt & ~D["inter"]]))
    else:
        res["test"] = P.reg_metrics(y[mt], pt, D["act"][mt])
        res["horizons"] = {"10": res["test"]}
        for h in ("y5", "y15"):
            mh = (fo == k) & ~np.isnan(D[h])
            mo = _fit(stage, name, hp, D, np.isin(fo, train_folds), seed, ykey=h)
            res["horizons"][h[1:]] = P.reg_metrics(D[h][mh], mo.predict(D["tab"][mh], D["seq"][mh]), D["act"][mh])
        res["target_missing_share"] = float(np.mean(np.isnan(y)))
    if hasattr(outer, "p"):
        res["auto_params"] = outer.p
    if hasattr(outer, "epochs"):
        res["epochs"] = outer.epochs

    # 3) 안 본 데이터 모델
    oof = {}
    for j in train_folds:
        oof[j] = _fit(stage, name, hp, D, np.isin(fo, train_folds) & (fo != j), seed)
    res["elapsed_s"] = round(time.time() - t0, 1)
    p = model_path(stage, name, k)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as fp:
        pickle.dump(dict(hp=hp, outer=outer, oof=oof, val=best["val"]), fp)
    C.dump(p.with_suffix(".json"), res)
    return stage, name, k, res["val"], res["test"].get("pr_auc", res["test"].get("mae")), res["elapsed_s"]


def summarize(stage):
    names = P.STAGE1 if stage == 1 else P.STAGE2
    per = {}
    for n in names:
        rs = []
        for k in range(C.N_FOLDS):
            p = PRED / f"s{stage}" / n / f"k{k}.json"
            if p.exists():
                rs.append(json.loads(p.read_text(encoding="utf-8")))
        if not rs:
            continue
        if stage == 1:
            ys = np.concatenate([r["test_y"] for r in rs])
            ps = np.concatenate([r["test_p"] for r in rs])
            pooled = P.cls_metrics(ys, ps)
            per[n] = dict(folds=len(rs), val_mean=float(np.mean([r["val"] for r in rs])),
                          pr_auc_folds=[r["test"].get("pr_auc") for r in rs], pooled=pooled,
                          intra_pr_auc_folds=[r["test_intra"].get("pr_auc") for r in rs],
                          hp=[r["hp"] for r in rs])
        else:
            per[n] = dict(folds=len(rs), val_mean=float(np.mean([r["val"] for r in rs])),
                          mae_folds=[r["test"]["mae"] for r in rs],
                          horizons={h: float(np.mean([r["horizons"][h]["mae"] for r in rs])) for h in ("5", "10", "15")},
                          improve_vs_persist=float(np.mean([r["test"]["improve_vs_persist"] for r in rs])),
                          drop3_recall=float(np.nanmean([r["test"]["drop3_recall"] for r in rs])),
                          mae_volatile=float(np.nanmean([r["test"]["mae_volatile"] for r in rs])),
                          hp=[r["hp"] for r in rs], auto_params=[r.get("auto_params") for r in rs])
    # 대표·2위: 바깥 묶음마다 검증 점수로 (평가 묶음 점수는 고르는 데 쓰지 않는다)
    reps = {}
    for k in range(C.N_FOLDS):
        vals = []
        for n in names:
            p = PRED / f"s{stage}" / n / f"k{k}.json"
            if p.exists():
                vals.append((json.loads(p.read_text(encoding="utf-8"))["val"], n))
        vals.sort(reverse=True)
        learned = [n for _, n in vals if n not in P.BASELINES]
        rank = [n for _, n in vals]
        rep = rank[0] if rank else None
        if stage == 2 and rep == "persist":
            rep = "trend"     # 5-1절: 현재값 유지는 정보 0 → 대체 입력은 자동 감쇠 추세
        reps[k] = dict(rank=rank, representative=rep, second=next((n for n in rank if n != rep), None),
                       learned_beats_baseline=bool(learned) and rank[0] in learned)
    out = dict(stage=stage, models=per, representatives=reps)
    C.dump(PRED / f"stage{stage}_summary.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(C.N_FOLDS)))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    t0 = time.time()
    print("준비물(SINR 표·표본) 만드는 중…", flush=True)
    prep.prepare_all(ss, fold, a.stage)
    print(f"  준비 {time.time() - t0:.0f}s", flush=True)
    jobs = []
    for st in a.stage:
        for n in (a.models or (P.STAGE1 if st == 1 else P.STAGE2)):
            if n not in (P.STAGE1 if st == 1 else P.STAGE2):
                continue
            for k in a.folds:
                if a.force or not model_path(st, n, k).exists():
                    jobs.append((st, n, k))
    # 무거운 것부터
    jobs.sort(key=lambda j: (j[1] not in ("gru", "lstm"), j[1] not in ("xgb", "lgbm")))
    print(f"작업 {len(jobs)}개, 동시 {a.workers}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, *j): j for j in jobs}
        for f in as_completed(futs):
            try:
                st, n, k, val, test, el = f.result()
                print(f"  s{st} {n:8s} k{k}  검증 {val:.4f}  평가 {test:.4f}  ({el}s)", flush=True)
            except Exception:
                print("실패", futs[f], traceback.format_exc(), flush=True)
    for st in a.stage:
        s = summarize(st)
        print(f"[{st}단계 요약]")
        for n, v in s["models"].items():
            if st == 1:
                print(f"  {n:8s} PR-AUC(합침) {v['pooled'].get('pr_auc', float('nan')):.3f}  ROC {v['pooled'].get('roc_auc', float('nan')):.3f}  "
                      f"Brier {v['pooled']['brier']:.3f}  묶음별 {np.round(v['pr_auc_folds'], 3).tolist()}")
            else:
                print(f"  {n:8s} MAE 5/10/15초 {v['horizons']['5']:.2f}/{v['horizons']['10']:.2f}/{v['horizons']['15']:.2f}  "
                      f"현재값 대비 {v['improve_vs_persist']:+.1%}  3dB 하락 적중 {v['drop3_recall']:.1%}")
        print("  대표:", {k: (r["representative"], r["second"]) for k, r in s["representatives"].items()})
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

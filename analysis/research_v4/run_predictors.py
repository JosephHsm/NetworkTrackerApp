"""4차: RV4_H=10/20/30 환경변수로 2단계 예측 범위를 바꿔 실행 (예: RV4_H=20 python -B analysis/research_v4/run_predictors.py --stage 2 --models persist lgbm).

1·2단계 단독 비교 (5절, R2·R3) + 정책용 '안 본 데이터' 예측 모델 저장 (8절).

python -B analysis/research_v3/run_predictors.py [--stage 1 2] [--models ...] [--folds 0 1 2 3 4] [--workers 10]

바깥 묶음 k마다:
  1) 설정 고르기: 후보(최대 8개)를 학습 4묶음 중 검증 묶음 v를 뺀 3묶음으로 학습 → v에서 점수(PR-AUC / MAE)
  2) 바깥 모델: 고른 설정으로 학습 4묶음 전체 학습 → 평가 묶음 k 점수 (정책 평가 세션에서 쓰는 모델)
  3) 안 본 데이터 모델: 학습 묶음 j마다 j를 뺀 3묶음으로 학습 (정책 학습 세션 j에서 쓰는 모델)
출력: analysis_output/research_v3/<보정값>/pred/s{stage}/{model}/k{k}.pkl·.json, pred/stage{1,2}_summary.json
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

PRED = C.OUT / f"pred_h{C.H:g}"     # 4차: 2단계 예측 범위별 폴더 (1단계 결과도 같은 폴더에 같이 둠)


def model_path(stage, name, k):
    return PRED / f"s{stage}" / name / f"k{k}.pkl"


def _score(stage, y, p):
    if stage == 1:
        return P.cls_metrics(y, p).get("pr_auc", 0.0)
    e = []
    for j in range(2):
        ok = ~np.isnan(y[:, j])
        e.append(float(np.mean(np.abs(p[ok, j] - y[ok, j]))))
    return -float(np.mean(e))          # 내 셀·후보 평균 오차의 평균 (작을수록 좋음 -> 음수로)


def _fit(stage, name, hp, D, mask, seed=0):
    idx = np.where(mask)[0]
    m = P.make(stage, name, hp, seed)
    if stage == 1:
        ok = idx[~np.isnan(D["y"][idx])]
        return m.fit(D["tab"][ok], D["seq"][ok], D["y"][ok], D["sess"][ok])
    return m.fit(D["tab"][idx], D["seq"][idx], D["Y"][idx], D["sess"][idx], D["ho10"][idx])


def task(stage, name, k, seed=0):
    t0 = time.time()
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    D = prep.samples(ss, fold, k, stage)
    fo = np.array([fold[s] for s in D["sess"]])
    train_folds, v = C.split(fold, k)
    y = D["y"] if stage == 1 else D["Y"]
    valid = ~np.isnan(y) if stage == 1 else ~np.isnan(y).all(1)

    # 1) 설정 고르기: 학습 3묶음으로 학습 -> 설정 고르기 묶음 v 점수
    search = []
    for hp in P.candidates(stage, name):
        m = _fit(stage, name, hp, D, np.isin(fo, train_folds) & (fo != v), seed)
        mv = (fo == v) & valid
        search.append(dict(hp=hp, val=_score(stage, y[mv], m.predict(D["tab"][mv], D["seq"][mv]))))
    best = max(search, key=lambda r: r["val"])
    hp = best["hp"]

    # 2) 바깥 모델: 학습 4묶음 전체 -> 시험 묶음 k
    outer = _fit(stage, name, hp, D, np.isin(fo, train_folds), seed)
    mt = (fo == k) & valid
    pt = outer.predict(D["tab"][mt], D["seq"][mt])
    res = dict(stage=stage, model=name, k=k, hp=hp, val=best["val"], search=search,
               test_sess=D["sess"][mt].tolist(), test_i=D["i"][mt].tolist(), test_y=y[mt].tolist(), test_p=pt.tolist())
    if stage == 1:
        res["test"] = P.cls_metrics(y[mt], pt)
        mi = mt & ~D["inter"]
        res["test_intra"] = P.cls_metrics(y[mi], outer.predict(D["tab"][mi], D["seq"][mi]))
        mc = mt & D["is_cand"]
        res["test_cand"] = P.cls_metrics(y[mc], outer.predict(D["tab"][mc], D["seq"][mc])) if mc.sum() else None
        res["test_is_cand"] = D["is_cand"][mt].tolist()
    else:
        margin = D["tab"][mt][:, P.I["margin"]]
        res["test"] = P.reg2_metrics(y[mt], pt, margin, D["ho10"][mt], D["act"][mt])
        res["test_ho10"] = D["ho10"][mt].tolist()
        res["test_rank"] = D["rank"][mt].tolist()
        res["test_margin"] = margin.tolist()
        res["test_act"] = D["act"][mt].tolist()
        if getattr(outer, "split", False):
            res["test_p_ho"] = outer.predict_p(D["tab"][mt], D["seq"][mt]).tolist()
        res["target_missing_share"] = [float(np.mean(np.isnan(D["Y"][:, j]))) for j in range(2)]
        res["n_samples"] = int(len(D["Y"]))
        res["ho10_share"] = float(np.mean(D["ho10"]))
    if hasattr(outer, "p"):
        res["auto_params"] = outer.p

    # 3) 안 본 데이터 모델: 학습 묶음 j마다 j를 뺀 3묶음으로 (정책 학습 세션 j에서 씀)
    oof = {}
    for j in train_folds:
        oof[j] = _fit(stage, name, hp, D, np.isin(fo, train_folds) & (fo != j), seed)
    res["elapsed_s"] = round(time.time() - t0, 1)
    p = model_path(stage, name, k)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as fp:
        pickle.dump(dict(hp=hp, outer=outer, oof=oof, val=best["val"]), fp)
    C.dump(p.with_suffix(".json"), res)
    t = res["test"]
    head = t.get("pr_auc", float("nan")) if stage == 1 else t["all"]["mae_mean"]
    return stage, name, k, res["val"], head, res["elapsed_s"]


def _pool2(rs):
    Y = np.concatenate([np.array(r["test_y"], float) for r in rs])
    Pp = np.concatenate([np.array(r["test_p"], float) for r in rs])
    mg = np.concatenate([r["test_margin"] for r in rs])
    ho = np.concatenate([r["test_ho10"] for r in rs]).astype(bool)
    ac = np.concatenate([r["test_act"] for r in rs])
    return P.reg2_metrics(Y, Pp, mg, ho, ac)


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
            ic = np.concatenate([r["test_is_cand"] for r in rs]).astype(bool)
            per[n] = dict(folds=len(rs), val_mean=float(np.mean([r["val"] for r in rs])),
                          pr_auc_folds=[r["test"].get("pr_auc") for r in rs], pooled=P.cls_metrics(ys, ps),
                          pooled_cand=P.cls_metrics(ys[ic], ps[ic]) if ic.sum() else None,
                          hp=[r["hp"] for r in rs])
        else:
            per[n] = dict(folds=len(rs), val_mean=float(np.mean([r["val"] for r in rs])),
                          mae_folds=[r["test"]["all"]["mae_mean"] for r in rs], pooled=_pool2(rs),
                          hp=[r["hp"] for r in rs])
    reps = {}
    for k in range(C.N_FOLDS):
        vals = []
        for n in names:
            p = PRED / f"s{stage}" / n / f"k{k}.json"
            if p.exists():
                vals.append((json.loads(p.read_text(encoding="utf-8"))["val"], n))
        vals.sort(reverse=True)
        rank = [n for _, n in vals]
        learned = [n for n in rank if n not in P.BASELINES]
        rep = learned[0] if learned else None        # 대표는 학습 모델 중 검증 1위 (기준선이 1위면 그 사실을 기록)
        reps[k] = dict(rank=rank, representative=rep, second=learned[1] if len(learned) > 1 else None,
                       learned_beats_baseline=bool(rank) and rank[0] in learned)
        if stage == 2:   # 방법 1·2 각각의 대표 (보조 실험용)
            reps[k]["rep_method1"] = next((n for n in learned if not n.endswith("_split")), None)
            reps[k]["rep_method2"] = next((n for n in learned if n.endswith("_split")), None)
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
    jobs.sort(key=lambda j: (not any(x in j[1] for x in ("gru", "lstm")), "split" not in j[1]))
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
                pc = v.get("pooled_cand") or {}
                print(f"  {n:8s} PR-AUC(합침) {v['pooled'].get('pr_auc', float('nan')):.3f}  ROC {v['pooled'].get('roc_auc', float('nan')):.3f}  "
                      f"후보순간 PR-AUC {pc.get('pr_auc', float('nan')):.3f}(n{pc.get('n', 0)})  80%잡을때 오차단 {v['pooled'].get('fpr_at_80_recall', float('nan')):.1%}  "
                      f"묶음별 {np.round(v['pr_auc_folds'], 3).tolist()}")
            else:
                pa = v["pooled"]
                for cs in ("all", "A", "B"):
                    q = pa[cs]
                    print(f"  {n:11s} {cs:3s} n{q['n']:5d} 오차 내셀 {q['mae_cur']:.2f}(그대로 {q['mae_cur_persist']:.2f}) "
                          f"후보 {q['mae_cand']:.2f}(그대로 {q['mae_cand_persist']:.2f})  누가 셀지 {q['who_acc']:.1%}(그대로 {q['who_acc_persist']:.1%})  "
                          f"3dB하락 {q['drop3_recall']:.1%}")
        print("  대표:", {k: (r["representative"], r["second"]) for k, r in s["representatives"].items()})
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

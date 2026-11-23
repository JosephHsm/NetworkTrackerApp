"""결과 집계 (9절 R4·R5·R6·R7·R13, 7-1절 R14·R15, 5-1절 R16).

python -B analysis/research_v2/summarize.py
출력: analysis_output/research_v2/summary.json, summary.md
- 감소율·손실은 실제 망 대비. 시드는 반복으로 보고 합산한다.
- 95% 구간: 평가 세션 단위 부트스트랩(세션을 다시 뽑아 합산 지표를 다시 계산).
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E
import predictors as P

POL = C.OUT / "policy"
METRICS = ("ho_red", "pp_red", "weak_delta_pp", "rsrp_loss", "sinr_loss", "sinr_le0_delta_pp", "sinr_est_share")


def _versus(Ts, Bs):
    T, B = E.total(Ts), E.total(Bs)
    v = E.versus(T, B)
    v["util"] = E.utility(T, B)
    return v


def pooled(runs, n_boot=1000, seed=0):
    """runs: 같은 구성의 여러 결과(묶음·시드). 세션 단위 부트스트랩 95% 구간."""
    per_sess = defaultdict(lambda: ([], []))
    for r in runs:
        for n, T in r["test"].items():
            per_sess[n][0].append(T)
            per_sess[n][1].append(r["network_test"][n])
    names = sorted(per_sess)
    allT = [t for n in names for t in per_sess[n][0]]
    allB = [b for n in names for b in per_sess[n][1]]
    v = _versus(allT, allB)
    rng = np.random.default_rng(seed)
    boots = defaultdict(list)
    for _ in range(n_boot):
        pick = rng.choice(len(names), len(names))
        Ts = [t for i in pick for t in per_sess[names[i]][0]]
        Bs = [b for i in pick for b in per_sess[names[i]][1]]
        bv = _versus(Ts, Bs)
        for m in METRICS + ("util",):
            boots[m].append(bv[m])
    out = {m: round(float(v[m]), 4) for m in METRICS + ("util", "hours")}
    out["ci95"] = {m: [round(float(np.percentile(boots[m], 2.5)), 4), round(float(np.percentile(boots[m], 97.5)), 4)]
                   for m in METRICS + ("util",)}
    out["n_runs"] = len(runs)
    out["n_sessions"] = len(names)
    seeds = defaultdict(list)
    for r in runs:
        seeds[r.get("seed", 0)].append(r)
    if len(seeds) > 1:
        sv = []
        for s, rs in seeds.items():
            Ts = [T for r in rs for T in r["test"].values()]
            Bs = [r["network_test"][n] for r in rs for n in r["test"]]
            sv.append(_versus(Ts, Bs))
        out["seed_spread"] = {m: [round(float(min(x[m] for x in sv)), 4), round(float(max(x[m] for x in sv)), 4)]
                              for m in ("ho_red", "pp_red", "rsrp_loss", "weak_delta_pp", "util")}
    return out


def margin_summary(runs):
    """평가 결정의 (이웃−지금 셀 dB, 옮겼나) 합산 → dB별 이동 비율, '절반 넘게 옮기기 시작하는' 기준"""
    h = defaultdict(lambda: [0, 0])
    for r in runs:
        for m, (n, a) in (r.get("margins") or {}).items():
            h[int(m)][0] += n
            h[int(m)][1] += a
    if not h:
        return None
    rows = [(m, n, a / n) for m, (n, a) in sorted(h.items()) if n > 0]
    thr = next((m for m, n, rate in rows if n >= 30 and rate >= 0.5), None)
    return dict(curve=[dict(db=m, n=n, move=round(rate, 4)) for m, n, rate in rows], threshold_db=thr)


def verdict(p, space="S1"):
    """10절 판정 순서: 약전계 증가 없음(구간 상한 ≤ 허용폭) → 신호 손실 1 dB → HO −30% → 핑퐁 −80%"""
    c = p["ci95"]
    ok1 = c["weak_delta_pp"][1] <= E.ALLOW["weak"]
    ok2 = (p["rsrp_loss"] <= E.ALLOW["rsrp"]) if space == "S1" else (p["sinr_loss"] <= E.ALLOW["sinr"])
    ok3 = p["ho_red"] >= 0.30
    ok4 = p["pp_red"] >= 0.80
    return dict(weak=ok1, loss=ok2, ho=ok3, pp=ok4, all=ok1 and ok2 and ok3 and ok4)


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        if "error" in r:
            continue
        g[tuple(r.get(k) for k in keys)].append(r)
    return g


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 3:
        return math.nan
    return float(spearmanr(a, b).correlation)


def variance_shares(rows):
    """R15: 결과(효용) 차이를 각 요인이 설명하는 비율 — 묶음 합산한 시드별 효용에 대한 주효과 제곱합"""
    runs = defaultdict(list)
    for r in rows:
        if "error" in r:
            continue
        runs[(r["policy"], r["config"], r.get("risk"), r.get("signal"), r["seed"])].append(r)
    pts = []
    for key, rs in runs.items():
        Ts = [T for r in rs for T in r["test"].values()]
        Bs = [r["network_test"][n] for r in rs for n in r["test"]]
        v = _versus(Ts, Bs)
        pts.append(dict(policy=key[0], config=key[1], risk=key[2] or "-", signal=key[3] or "-", seed=key[4],
                        util=v["util"], ho_red=v["ho_red"], rsrp_loss=v["rsrp_loss"]))
    if not pts:
        return {}
    out = {}
    for metric in ("util", "ho_red", "rsrp_loss"):
        y = np.array([p[metric] for p in pts])
        sst = float(((y - y.mean()) ** 2).sum()) or 1e-12
        sh = {}
        for f in ("policy", "config", "risk", "signal", "seed"):
            g = defaultdict(list)
            for p, yy in zip(pts, y):
                g[p[f]].append(yy)
            sh[f] = round(sum(len(v) * (np.mean(v) - y.mean()) ** 2 for v in g.values()) / sst, 4)
        out[metric] = sh
    out["points"] = pts
    return out


def main(tag=""):
    out = {"tag": tag}
    md = ["# 2차 연구 결과 요약 (자동 생성)", ""]
    # 예측기
    for st in (1, 2):
        p = C.OUT / "pred" / f"stage{st}_summary.json"
        if p.exists():
            out[f"stage{st}"] = json.loads(p.read_text(encoding="utf-8"))
    # 기준선
    base = C.read_jsonl(POL / f"baselines{tag}.jsonl")
    out["baselines"] = {}
    for (b, space), rs in group(base, ["baseline", "space"]).items():
        pl = pooled(rs)
        pl["verdict"] = verdict(pl, space)
        pl["params"] = [r.get("params") for r in rs]
        pl["margins"] = margin_summary(rs)
        out["baselines"][f"{b}|{space}"] = pl
    # 주 실험·보조·S2
    for mode in ("main", "aux", "s2", "hp"):
        rows = C.read_jsonl(POL / f"{mode}{tag}.jsonl")
        if not rows:
            continue
        keys = ["policy", "config", "aux", "space"]
        res = {}
        for key, rs in group(rows, keys).items():
            pl = pooled(rs)
            pl["verdict"] = verdict(pl, key[3] or "S1")
            pl["lam_final"] = [r["info"]["lam_final"] for r in rs if "info" in r][:5]
            pl["train_s_mean"] = float(np.mean([r["info"]["train_s"] for r in rs if "info" in r]))
            pl["margins"] = margin_summary(rs)
            res["|".join(str(x) for x in key)] = pl
        out[mode] = res
    # 전체 조합 (R14·R15)
    grid = C.read_jsonl(POL / f"grid{tag}.jsonl")
    if grid:
        gres = {}
        for key, rs in group(grid, ["policy", "config", "risk", "signal"]).items():
            pl = pooled(rs, n_boot=300)
            pl["verdict"] = verdict(pl)
            pl["margins"] = margin_summary(rs)
            gres["|".join(str(x) for x in key)] = pl
        out["grid"] = gres
        out["grid_variance"] = variance_shares(grid)
        # 단독 순위 vs 조합 안 순위 (D 구성에서 각 예측기의 평균 효용)
        rank = {}
        for pol in ("dqn", "ppo"):
            for st, field, names in ((1, 2, P.STAGE1), (2, 3, P.STAGE2)):
                marg = []
                for n in names:
                    vals = [v["util"] for k, v in gres.items() if k.split("|")[0] == pol and k.split("|")[1] == "D"
                            and k.split("|")[field] == n]
                    marg.append(float(np.mean(vals)) if vals else math.nan)
                s = out.get(f"stage{st}", {}).get("models", {})
                alone = [(s[n]["pooled"].get("pr_auc") if st == 1 else -s[n]["horizons"]["10"]) if n in s else math.nan
                         for n in names]
                rank[f"{pol}|stage{st}"] = dict(models=list(names), alone=alone, in_combo=marg,
                                                spearman=spearman(alone, marg))
        out["grid_rank_consistency"] = rank
        # 검산: B-persist는 A와 같아야 한다
        chk = {}
        for pol in ("dqn", "ppo"):
            a = gres.get(f"{pol}|A|None|None")
            b = gres.get(f"{pol}|B|None|persist")
            if a and b:
                chk[pol] = dict(A_util=a["util"], B_persist_util=b["util"], diff=round(b["util"] - a["util"], 4))
        out["grid_check_B_persist"] = chk
        # 도전자: 허용치를 지킨 구성 중 효용 1위
        # 도전자는 학습 때와 같은 허용치(평균값 기준)로 고른다. 엄격 판정(구간 상한)은 verdict에 따로 있다.
        feas = [(v["util"], k) for k, v in gres.items() if v["weak_delta_pp"] <= E.ALLOW["weak"] and v["rsrp_loss"] <= E.ALLOW["rsrp"]]
        out["grid_best"] = max(feas)[1] if feas else max((v["util"], k) for k, v in gres.items())[1]
    C.dump(C.OUT / f"summary{tag}.json", out)

    def line(name, p):
        c = p["ci95"]
        return (f"| {name} | {p['ho_red']:+.1%} [{c['ho_red'][0]:+.0%}, {c['ho_red'][1]:+.0%}] | {p['pp_red']:+.1%} | "
                f"{p['weak_delta_pp']:+.2f} [{c['weak_delta_pp'][0]:+.2f}, {c['weak_delta_pp'][1]:+.2f}] | {p['rsrp_loss']:+.2f} | "
                f"{p['sinr_loss']:+.2f} | {p['util']:+.1%} | {'✔' if p['verdict']['all'] else '–'} |")
    hdr = ["| 구성 | HO 감소 [95%] | 핑퐁 감소 | 약전계 변화 %p [95%] | RSRP 손실 dB | SINR 손실 dB | 효용 | 4기준 |",
           "|---|---|---|---|---|---|---|---|"]
    if out["baselines"]:
        md += ["## 기준선", ""] + hdr + [line(k, v) for k, v in sorted(out["baselines"].items())] + [""]
    for mode in ("main", "aux", "s2"):
        if mode in out:
            md += [f"## {mode}", ""] + hdr + [line(k, v) for k, v in sorted(out[mode].items())] + [""]
    if "grid" in out:
        md += ["## 전체 조합 (효용 상위 15)", ""] + hdr
        md += [line(k, v) for k, v in sorted(out["grid"].items(), key=lambda kv: -kv[1]["util"])[:15]] + [""]
        gv = out["grid_variance"]
        md += ["### 무엇이 결과를 바꾸나 (효용 제곱합 비율)", "", f"`{gv.get('util')}`", "",
               f"검산 B-현재값 = A: `{out['grid_check_B_persist']}`", "", f"도전자 후보: `{out['grid_best']}`", ""]
    (C.OUT / f"summary{tag}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main("_free" if "--free" in sys.argv else "")

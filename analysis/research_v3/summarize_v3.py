"""3차 결과 집계: 5회차 시험 세션을 합쳐(31개 기록 전체) 실제 망 대비 지표를 계산한다.

python -B analysis/research_v3/summarize_v3.py [--mode main] [--tag c3]
- 정책: (구성, 모델, 반복)마다 5회차 시험 결과를 합침 -> 반복 간 평균·최소·최대
- 기준선: 회차 합침
출력: analysis_output/research_v3/<tag>/summary_<mode>.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E

KEYS = ("ho_red", "pp_red", "weak_delta_pp", "rsrp_loss", "sinr_loss", "util")


def pooled(rows, space="S1"):
    T, B = E.new_totals(), E.new_totals()
    for r in rows:
        for t in r["test"].values():
            E.add(T, t)
        for t in r["network_test"].values():
            E.add(B, t)
    obj, v = E.score(T, B, space)
    v["util"] = v["_util"]
    v["pass"] = bool(obj[0])
    v["ho"], v["pp"], v["ho_net"], v["pp_net"] = T["ho"], T["pp"], B["ho"], B["pp"]
    v["forced"] = T["forced"]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="main")
    ap.add_argument("--tag", default=C.TAG)
    a = ap.parse_args()
    pol = C.BASE_OUT / a.tag / "policy"
    out = {}
    base = [r for r in C.read_jsonl(pol / "baselines.jsonl") if "error" not in r]
    for space in ("S1", "S2"):
        for b in ("network", "a3", "rule"):
            rs = [r for r in base if r["baseline"] == b and r.get("space", "S1") == space]
            if len(rs) == C.N_FOLDS:
                out[f"base|{space}|{b}"] = pooled(rs, space)
                if b == "rule":
                    out[f"base|{space}|{b}"]["params"] = [r.get("params") for r in sorted(rs, key=lambda r: r["k"])]
    rows = [r for r in C.read_jsonl(pol / f"{a.mode}.jsonl") if "error" not in r]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r.get("aux", ""), r.get("space", "S1"), r["config"], r["policy"], r["seed"])].append(r)
    agg = collections.defaultdict(list)
    for (aux, space, cfgn, p, seed), rs in g.items():
        if len({r["k"] for r in rs}) < C.N_FOLDS:
            continue
        agg[(aux, space, cfgn, p)].append(pooled(rs, space))
    for (aux, space, cfgn, p), vs in sorted(agg.items()):
        d = dict(n_seeds=len(vs), pass_share=float(np.mean([v["pass"] for v in vs])))
        for k in KEYS:
            x = np.array([v[k] for v in vs], float)
            d[k] = dict(mean=float(x.mean()), min=float(x.min()), max=float(x.max()))
        d["forced_mean"] = float(np.mean([v["forced"] for v in vs]))
        out[f"{a.mode}|{aux}|{space}|{cfgn}|{p}"] = d
    C.dump(C.BASE_OUT / a.tag / f"summary_{a.mode}.json", out)
    f = lambda v: f"HO {v['ho_red']:+.1%} PP {v['pp_red']:+.1%} 약 {v['weak_delta_pp']:+.2f}%p 손실 {v['rsrp_loss']:+.2f}dB SINR {v['sinr_loss']:+.2f} 효용 {v['util']:+.1%}"
    for k, v in out.items():
        if k.startswith("base|"):
            print(f"{k:22s} {f(v)}  통과 {v['pass']}  (HO {v['ho']:.0f}/{v['ho_net']:.0f}, PP {v['pp']:.0f}/{v['pp_net']:.0f})")
    for k, d in out.items():
        if k.startswith("base|"):
            continue
        m = {kk: d[kk]["mean"] for kk in KEYS}
        print(f"{k:28s} {f(m)}  통과 {d['pass_share']:.0%} (반복 {d['n_seeds']})  HO범위 {d['ho_red']['min']:+.0%}~{d['ho_red']['max']:+.0%}")


if __name__ == "__main__":
    main()

"""4차 결과 집계: policy/v4.jsonl → 모델 × 보상별 평균 (5묶음 합산 기준) + 이동수단별.

- 모든 지표는 같은 시험 세션의 실제 망 대비. 묶음 5개의 세션 합계로 계산(묶음 평균이 아니라 전체 합산).
- 이동수단별: 세션 이름으로 이동수단을 다시 붙여(common.activity, KTX 포함) 같은 방식으로 합산.

python -B analysis/research_v4/summarize_v4.py
출력: analysis_output/research_v4/c3/policy/v4_summary.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E

KEYS = ("ho_red", "pp_red", "neg_red", "rsrp_loss", "weak_delta_pp", "ho", "neg", "forced", "decisions", "hours")
LABEL = {"20261205_134050": "mixed"}


def act_of(name):
    for k, v in LABEL.items():
        if k in name:
            return v
    return C.activity(name)


def main():
    rows = [r for r in C.read_jsonl(C.OUT / "policy" / "v4.jsonl") if "error" not in r]
    groups = collections.defaultdict(list)
    for r in rows:
        key = f"{r['policy']}/{r['reward']}" + (f"{r['w_sig']:g}" if r.get("w_sig") is not None and r["reward"] == "combo" else "")
        groups[key].append(r)
    out = {"n_runs": len(rows), "by": {}, "network": {}}
    net_all = {}
    for key, rs in sorted(groups.items()):
        test, net = {}, {}
        for r in rs:
            test.update(r["test"])
            net.update(r["network_test"])
        net_all.update(net)
        v = E.versus(E.total(test.values()), E.total(net.values()))
        res = {k: round(float(v[k]), 4) for k in KEYS}
        res["folds"] = sorted(r["k"] for r in rs)
        res["forced_share"] = round(v["forced"] / max(v["ho"], 1), 3)
        acts = collections.defaultdict(list)
        for n in test:
            acts[act_of(n)].append(n)
        res["by_act"] = {}
        for a, ns in sorted(acts.items()):
            va = E.versus(E.total(test[n] for n in ns), E.total(net[n] for n in ns))
            res["by_act"][a] = {k: round(float(va[k]), 4) for k in ("ho_red", "pp_red", "neg_red", "rsrp_loss", "hours")}
        res["fold_loss"] = {r["k"]: round(r["test_summary"]["rsrp_loss"], 3) for r in rs}
        out["by"][key] = res
    nt = E.total(net_all.values())
    out["network"] = dict(ho=nt["ho"], pp=nt["pp"], neg=nt["neg"], hours=round(nt["w"] / 3600, 2),
                          sessions=len(net_all))
    C.dump(C.OUT / "policy" / "v4_summary.json", out)
    print(f"runs {len(rows)}  network {out['network']}")
    for key, v in out["by"].items():
        print(f"{key:14s} folds{len(v['folds'])} HO{v['ho_red']:+.0%} PP{v['pp_red']:+.0%} 부정{v['neg_red']:+.0%} "
              f"손해{v['rsrp_loss']:+.2f}dB 약{v['weak_delta_pp']:+.2f} 강제{v['forced_share']:.0%}")


if __name__ == "__main__":
    main()

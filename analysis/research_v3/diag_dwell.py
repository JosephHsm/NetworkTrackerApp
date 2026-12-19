"""피드백 7번 (12/19): 한 셀에 얼마나 머무는지 분포, 짧은 핑퐁을 걸러낸 히스토그램, 머문 시간 중앙값.

- 셀 = (EARFCN, PCI). 서빙 셀이 바뀌는 순간 = 핸드오버.
- 머문 시간 = 한 셀에 붙은 뒤 다른 셀로 옮길 때까지 (실제 시간, 초).
- 세션 처음·끝 구간은 언제 붙었는지/언제 떠났는지 몰라서 뺀다(잘린 구간). 수집 공백(GAP_S 초 넘게 행이 없음)도 끊는다.
- 집(home) 세션은 이동이 없어 뺀다.
- 짧은 핑퐁 걸러내기: A → B → A 에서 B에 머문 시간이 T초 이하면 B를 잠깐 다녀온 것으로 보고 A에 계속 있던 것으로 합친다.
  T = 5·10·30초로 바꿔 가며 본다. 주 결과는 T = 10초.
- 기존 데이터(앱 v1.2~1.4, 행 5초)와 새 데이터(앱 v1.5~1.6, 행 1초·0.5초)는 따로 센다.
  5초 행에서는 5초보다 짧게 머문 셀이 잘 안 보이므로 둘을 섞어 비교하지 않는다.
  ※ 새 데이터로 다시 학습한 뒤에도 이 분석을 다시 돌린다 (사용자 요청 12/19).

python -B analysis/research_v3/diag_dwell.py
출력: analysis_output/research_v3/c3/diag/dwell.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

GAP_S = 15.0
NEW_FROM = "20261202"       # 앱 v1.5 이후 (1초 이하 행)
TS = (0, 5, 10, 30)         # 0 = 거르지 않음
MAIN_T = 10
BINS = [0, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600, 1e9]


def segments(path: str) -> list[dict]:
    d = pd.read_csv(path, usecols=["timestamp", "serving_freq_arfcn", "serving_pci", "gps_speed_ms"], low_memory=False)
    d = d.dropna(subset=["serving_freq_arfcn", "serving_pci"]).sort_values("timestamp", kind="stable")
    t = d.timestamp.to_numpy(float) / 1000.0
    k = list(zip(d.serving_freq_arfcn.astype(int), d.serving_pci.astype(int)))
    sp = d.gps_speed_ms.to_numpy(float)
    segs, start, gap_before = [], 0, True
    for i in range(1, len(t) + 1):
        end = i == len(t)
        gap = not end and t[i] - t[i - 1] > GAP_S
        if end or gap or k[i] != k[start]:
            last = i - 1
            # 떠난 시각 = 다음 셀의 첫 행 시각 (공백·끝이면 잘린 구간)
            t_end = t[i] if not (end or gap) else t[last]
            segs.append(dict(cell=k[start], t0=t[start], t1=t_end,
                             cut=gap_before or end or gap,
                             speed=float(np.nanmedian(sp[start:i])) if np.isfinite(sp[start:i]).any() else np.nan))
            gap_before = gap
            start = i
    return segs


def _nanmean2(x, y):
    v = [z for z in (x, y) if np.isfinite(z)]
    return float(np.mean(v)) if v else np.nan


def merge_pp(segs: list[dict], T: float) -> list[dict]:
    """A → B(≤T초) → A 이면 B를 A에 합침. 합친 뒤 또 A-B-A가 생기면 반복."""
    if T <= 0:
        return segs
    s = [dict(x) for x in segs]
    changed = True
    while changed:
        changed = False
        out = []
        i = 0
        while i < len(s):
            if (i + 2 < len(s) and s[i]["cell"] == s[i + 2]["cell"] and not s[i + 1]["cut"]
                    and s[i + 1]["t1"] - s[i + 1]["t0"] <= T and abs(s[i + 1]["t0"] - s[i]["t1"]) < 1e-6):
                a, c = s[i], s[i + 2]
                out.append(dict(cell=a["cell"], t0=a["t0"], t1=c["t1"], cut=a["cut"] or c["cut"],
                                speed=_nanmean2(a["speed"], c["speed"])))
                i += 3
                changed = True
            else:
                out.append(s[i])
                i += 1
        s = out
    return s


def stats(x: np.ndarray) -> dict:
    if len(x) == 0:
        return {"n": 0}
    h, _ = np.histogram(x, bins=BINS)
    return {"n": int(len(x)),
            "p10": round(float(np.percentile(x, 10)), 1), "p25": round(float(np.percentile(x, 25)), 1),
            "median": round(float(np.median(x)), 1), "p75": round(float(np.percentile(x, 75)), 1),
            "p90": round(float(np.percentile(x, 90)), 1), "mean": round(float(np.mean(x)), 1),
            "le5": round(float((x <= 5).mean()), 3), "le10": round(float((x <= 10).mean()), 3),
            "le30": round(float((x <= 30).mean()), 3),
            "hist": [int(v) for v in h]}


def main():
    files = sorted(glob.glob(str(C.DATA / "*.csv")))
    rec = []
    for f in files:
        act = C.activity(f)
        if act == "home":
            continue
        name = os.path.basename(f)
        era = "new" if name.split("_")[2] >= NEW_FROM else "old"
        raw = segments(f)
        for T in TS:
            for s in merge_pp(raw, T):
                if s["cut"]:
                    continue
                rec.append(dict(session=name, act=act, era=era, T=T, dwell=s["t1"] - s["t0"], speed=s["speed"]))
    d = pd.DataFrame(rec)
    out = {"bins": BINS[:-1], "gap_s": GAP_S, "main_T": MAIN_T, "by": {}}
    for (era, T), g in d.groupby(["era", "T"]):
        key = f"{era}/T{T}"
        out["by"][key] = {"all": stats(g.dwell.to_numpy())}
        for a, ga in g.groupby("act"):
            out["by"][key][a] = stats(ga.dwell.to_numpy())
    # 속도별 (새 데이터, 주 T)
    g = d[(d.era == "new") & (d["T"] == MAIN_T)].dropna(subset=["speed"])
    kmh = g.speed * 3.6
    out["new_by_speed"] = {lab: stats(g.dwell[m].to_numpy()) for lab, m in
                           (("<10", kmh < 10), ("10-40", (kmh >= 10) & (kmh < 40)), ("40-100", (kmh >= 40) & (kmh < 100)),
                            ("100-200", (kmh >= 100) & (kmh < 200)), (">=200", kmh >= 200))}
    # 새 데이터 원시 값(그림용, 주 T와 T0)
    out["new_raw"] = {f"T{T}": {a: [round(v, 1) for v in d[(d.era == "new") & (d["T"] == T) & (d.act == a)].dwell]
                                for a in sorted(d.act.unique())} for T in (0, MAIN_T)}
    p = C.OUT / "diag" / "dwell.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, v in out["by"].items():
        line = "  ".join(f"{a}:n={s['n']} med={s.get('median')}" for a, s in v.items())
        print(key, "|", line)
    print("new by speed", {k: (v["n"], v.get("median")) for k, v in out["new_by_speed"].items()})


if __name__ == "__main__":
    main()

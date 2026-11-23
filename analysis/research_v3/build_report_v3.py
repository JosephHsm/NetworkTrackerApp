"""3차 결과 보고서 만들기 -> viz_build/research_v3_results.html

python -B analysis/research_v3/build_report_v3.py
결과 파일이 있는 것만 넣는다(보조 실험·모든 조합은 끝난 만큼). 다시 돌리면 최신 결과로 바뀐다.
"""
from __future__ import annotations

import collections
import html
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import env as E
import summarize_v3 as S

ROOT = C.ROOT
OUTP = ROOT / "viz_build" / "research_v3_results.html"
B3 = C.BASE_OUT / "c3"
POLN = dict(dqn="Double DQN", ppo="PPO", sac="SAC")
POLC = dict(dqn="var(--s1)", ppo="var(--e3)", sac="var(--s3)")
CFGN = dict(A="A 예측 없음", B="B +10초 뒤 신호", C="C +핑퐁 확률", D="D +둘 다")
S1N = dict(rule="간단 규칙", logistic="Logistic", xgb="XGBoost", lgbm="LightGBM", gru="GRU")
S2N = dict(persist="지금 값 그대로", lgbm="LightGBM", gru="GRU", lstm="LSTM",
           lgbm_split="LightGBM (나눠서)", gru_split="GRU (나눠서)", lstm_split="LSTM (나눠서)")
ACTN = dict(car="차량", subway="지하철", walking="도보", home="집(정지)")


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def esc(x):
    return html.escape(str(x))


def pct(x, d=0):
    return "−" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.{d}f}%".replace("+-", "−").replace("-", "−")


def red(x):        # 감소율 표시: 0.35 -> −35%
    return f"−{x * 100:.0f}%" if x >= 0 else f"+{-x * 100:.0f}%"


def f1(x, d=2):
    return "−" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{d}f}".replace("-", "−")


def ok(b):
    return '<span class="ok">○</span>' if b else '<span class="no">×</span>'


def crit(v):
    """4기준 각각 통과 여부: 약한 신호 ≤ +0.2%p, 손실 ≤ 1 dB, HO ≥ 30% 감소, 핑퐁 ≥ 80% 감소"""
    return (v["weak_delta_pp"] <= 0.2, v["rsrp_loss"] <= 1.0, v["ho_red"] >= 0.30, v["pp_red"] >= 0.80)


# ── 데이터 모으기 ───────────────────────────────────────────────────────────

def pooled_rows(rows, space="S1"):
    return S.pooled(rows, space)


def group_policy(path, keyf):
    rows = [r for r in C.read_jsonl(path) if "error" not in r]
    g = collections.defaultdict(list)
    for r in rows:
        g[keyf(r) + (r["seed"],)].append(r)
    agg = collections.defaultdict(list)
    for key, rs in g.items():
        if len({r["k"] for r in rs}) == C.N_FOLDS:
            agg[key[:-1]].append(S.pooled(rs, rs[0].get("space", "S1")))
    out = {}
    for key, vs in agg.items():
        d = {k: float(np.mean([v[k] for v in vs])) for k in ("ho_red", "pp_red", "weak_delta_pp", "rsrp_loss", "sinr_loss", "util")}
        d.update({k + "_min": float(np.min([v[k] for v in vs])) for k in ("ho_red", "rsrp_loss")})
        d.update({k + "_max": float(np.max([v[k] for v in vs])) for k in ("ho_red", "rsrp_loss")})
        d["n"] = len(vs)
        d["pass_share"] = float(np.mean([all(crit(v)) for v in vs]))
        out[key] = d
    return out


def baselines(tag="c3"):
    base = [r for r in C.read_jsonl(C.BASE_OUT / tag / "policy" / "baselines.jsonl") if "error" not in r]
    out = {}
    for space in ("S1", "S2"):
        for b in ("network", "a3", "rule"):
            rs = [r for r in base if r["baseline"] == b and r.get("space", "S1") == space]
            if len(rs) == C.N_FOLDS:
                out[(space, b)] = S.pooled(rs, space)
                if b == "rule":
                    out[(space, b)]["params"] = [r.get("params") for r in sorted(rs, key=lambda r: r["k"])]
    return out


def hold_all():
    import run_policies as RP

    class Hold:
        def act(self, c):
            return 0
    T, B = E.new_totals(), E.new_totals()
    for k in range(C.N_FOLDS):
        G = RP.ctx_k(k)
        for s in G["test"]:
            E.add(T, E.Replay(RP.cfg_of({})).run(s, Hold(), G["tabs"][s.name])[0])
            E.add(B, E.Replay(E.EnvCfg(network=True)).run(s, None, G["tabs"][s.name])[0])
    ob, v = E.score(T, B)
    v["util"] = v["_util"]
    return v


def by_activity():
    """구성 A, 모델별: 이동수단별 실제 망 대비 (반복 합침)"""
    rows = [r for r in C.read_jsonl(B3 / "policy" / "main.jsonl") if "error" not in r and r["config"] == "A"]
    acc = collections.defaultdict(lambda: [E.new_totals(), E.new_totals()])
    for r in rows:
        for n, t in r["test"].items():
            a = C.activity(n)
            E.add(acc[(r["policy"], a)][0], t)
            E.add(acc[(r["policy"], a)][1], r["network_test"][n])
    base = [r for r in C.read_jsonl(B3 / "policy" / "baselines.jsonl") if "error" not in r and r.get("space", "S1") == "S1" and r["baseline"] in ("rule", "a3")]
    for r in base:
        for n, t in r["test"].items():
            a = C.activity(n)
            E.add(acc[(r["baseline"], a)][0], t)
            E.add(acc[(r["baseline"], a)][1], r["network_test"][n])
    nseed = collections.Counter()
    for p_ in ("dqn", "ppo", "sac"):
        nseed[p_] = len({r["seed"] for r in rows if r["policy"] == p_}) or 1
    out = {}
    for key, (T, B) in acc.items():
        v = E.versus(T, B)
        n_ = nseed.get(key[0], 1) or 1
        v["decisions"] = T["decisions"] / n_
        v["ho_net"] = B["ho"] / n_          # 반복 5회를 합쳤으므로 1회 기준으로
        out[key] = v
    return out


def pp_analysis(ss):
    """env와 같은 정의: 셀을 바꿀 때 그 셀이 30초 안에 떠났던 셀이면 핑퐁 1건.
    되돌아오기까지 걸린 시간, 그리고 처음 떠날 때(A->B) B가 A보다 몇 dB 셌는지(보정 후)."""
    back, mg = [], []
    for s_ in ss:
        R = s_.rows
        left = []      # (셀, 떠난 시각, 떠날 때 새 셀 − 그 셀 dB)
        for i in range(1, len(R)):
            a_, r = R[i - 1], R[i]
            if r.sk == a_.sk:
                continue
            hit = [(ts, m) for k, ts, m in left if k == r.sk and r.t - ts < C.PP_S]
            if hit:
                back.append(r.t - hit[0][0])
                if hit[0][1] is not None:
                    mg.append(hit[0][1])
            m_now = (a_.m[r.sk][0] - a_.m[a_.sk][0]) if r.sk in a_.m else None
            left = [(a_.sk, r.t, m_now)] + [(k, ts, m) for k, ts, m in left if r.t - ts < C.PP_S]
    back, mg = np.array(back), np.array(mg)
    return dict(n=len(back), dwell_med=float(np.median(back)), le5=float((back <= 5).mean()), le10=float((back <= 10).mean()),
                margin_med=float(np.median(mg)), lt3=float((mg < 3).mean()), n_m=len(mg))


def ho_breakdown():
    """셀 변경 횟수를 종류별로: AI가 직접 옮김 / 강제 이동 / 다른 주파수(실제 망 따라감). 반복 평균, 31개 기록 합."""
    out = {}
    rows = [r for r in C.read_jsonl(B3 / "policy" / "main.jsonl") if "error" not in r and r["config"] == "A"]
    for p in ("dqn", "ppo", "sac"):
        rs = [r for r in rows if r["policy"] == p]
        n = len({r["seed"] for r in rs}) or 1
        acc = collections.defaultdict(float)
        for r in rs:
            for t in r["test"].values():
                for k in ("ho", "pp", "forced", "net", "policy", "decisions"):
                    acc[k] += t[k] / n
        out[p] = dict(acc)
    for r in C.read_jsonl(B3 / "policy" / "baselines.jsonl"):
        if r.get("space", "S1") != "S1" or "error" in r:
            continue
        acc = out.setdefault(r["baseline"], collections.defaultdict(float))
        for t in r["test"].values():
            for k in ("ho", "pp", "forced", "net", "policy", "decisions"):
                acc[k] += t[k]
    return {k: dict(v) for k, v in out.items()}


def collect():
    D = {}
    D["st0"] = jl(B3 / "stage0" / "stage0.json")
    D["s1"] = jl(B3 / "pred" / "stage1_summary.json")
    D["s2"] = jl(B3 / "pred" / "stage2_summary.json")
    D["base"] = baselines()
    D["main"] = group_policy(B3 / "policy" / "main.jsonl", lambda r: (r["config"], r["policy"]))
    D["aux"] = group_policy(B3 / "policy" / "aux_runs.jsonl", lambda r: (r.get("aux"), r["config"], r["policy"]))
    D["s2run"] = group_policy(B3 / "policy" / "s2.jsonl", lambda r: (r["config"], r["policy"]))
    D["grid"] = group_policy(B3 / "policy" / "grid.jsonl", lambda r: (r["policy"], r["config"], r.get("risk"), r.get("signal")))
    D["corr"] = {}
    for c in ("c0", "c5"):
        p = C.BASE_OUT / c / "policy" / "corr.jsonl"
        if p.exists():
            D["corr"][c] = dict(pol=group_policy(p, lambda r: (r["config"], r["policy"])), base=baselines(c),
                                st0=jl(C.BASE_OUT / c / "stage0" / "stage0.json"))
    D["hold"] = hold_all()
    D["act"] = by_activity()
    ss = C.load_sessions()
    D["pp"] = pp_analysis(ss)
    D["hob"] = ho_breakdown()
    D["ex"] = {p: jl(B3 / "examples" / f"{p}_network_log_20260924_140453_subway.json") for p in ("dqn", "sac")}
    D["n_sessions"] = len(ss)
    D["hours"] = sum(r.dt for s in ss for r in s.rows) / 3600
    D["n_main"] = len(C.read_jsonl(B3 / "policy" / "main.jsonl"))
    D["n_grid"] = {p: sum(1 for r in C.read_jsonl(B3 / "policy" / "grid.jsonl") if r.get("policy") == p and "error" not in r) for p in ("ppo", "dqn")}
    return D


# ── 그림 도우미 (인라인 SVG) ───────────────────────────────────────────────

def svg_hbar(rows, vmax, fmt, width=640, ref=None, ref_label=""):
    """rows: [(라벨, 값, 색, 툴팁)] 가로 막대"""
    lh, left = 30, 170
    h = lh * len(rows) + 34
    sc = (width - left - 70) / vmax
    out = [f'<svg viewBox="0 0 {width} {h}" role="img">']
    if ref is not None:
        x = left + ref * sc
        out.append(f'<line x1="{x:.1f}" y1="6" x2="{x:.1f}" y2="{h - 22}" stroke="var(--ink-3)" stroke-dasharray="4 4"/>'
                   f'<text x="{x:.1f}" y="{h - 8}" text-anchor="middle" font-size="11" class="t-3">{esc(ref_label)}</text>')
    for i, (lab, v, col, tip) in enumerate(rows):
        y = 8 + i * lh
        w = max(v * sc, 1)
        out.append(f'<text x="{left - 8}" y="{y + 15}" text-anchor="end" font-size="12.5" class="t-2">{esc(lab)}</text>'
                   f'<rect x="{left}" y="{y + 3}" width="{w:.1f}" height="18" rx="4" fill="{col}"><title>{esc(tip)}</title></rect>'
                   f'<text x="{left + w + 6:.1f}" y="{y + 16}" font-size="12" class="t-ink" font-weight="600">{esc(fmt(v))}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_grouped(groups, series, vmax, fmt, width=640, height=240, ylab="", ref=None, ref_label=""):
    """groups: [(그룹 라벨, [값...])], series: [(이름, 색)]"""
    left, bottom, top = 50, 42, 26
    ph = height - bottom - top
    gw = (width - left - 10) / len(groups)
    bw = min(46, (gw - 30) / len(series))
    out = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for t in np.linspace(0, vmax, 5):
        y = top + ph - t / vmax * ph
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - 6}" y2="{y:.1f}" stroke="var(--line)" stroke-dasharray="2 4"/>'
                   f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" class="t-3">{esc(fmt(t))}</text>')
    if ylab:
        out.append(f'<text x="4" y="14" font-size="11" class="t-3">{esc(ylab)}</text>')
    if ref is not None:
        y = top + ph - ref / vmax * ph
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - 6}" y2="{y:.1f}" stroke="var(--ink-3)" stroke-dasharray="5 4"/>'
                   f'<text x="{width - 8}" y="{y - 4:.1f}" text-anchor="end" font-size="11" class="t-3">{esc(ref_label)}</text>')
    for gi, (gl, vals) in enumerate(groups):
        x0 = left + gi * gw + (gw - bw * len(series) - 4 * (len(series) - 1)) / 2
        for si, v in enumerate(vals):
            if v is None:
                continue
            x = x0 + si * (bw + 4)
            hh = max(v / vmax * ph, 1)
            y = top + ph - hh
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{hh:.1f}" rx="4" fill="{series[si][1]}"><title>{esc(gl)} · {esc(series[si][0])}: {esc(fmt(v))}</title></rect>'
                       f'<text x="{x + bw / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-size="11.5" class="t-ink" font-weight="600">{esc(fmt(v))}</text>')
        out.append(f'<text x="{left + gi * gw + gw / 2:.1f}" y="{height - 18}" text-anchor="middle" font-size="12.5" class="t-2">{esc(gl)}</text>')
    out.append("</svg>")
    return "".join(out)


def legend(items, line=False):
    cls = "ln" if line else ""
    return '<div class="legend">' + "".join(f'<span><i class="{cls}" style="--c:{c}"></i>{esc(n)}</span>' for n, c in items) + "</div>"


def svg_scatter(pts, width=660, height=380):
    """pts: [(x=손실 dB, y=HO 감소율, 라벨, 색, 모양)] / 통과 구역 = x ≤ 1, y ≥ 0.3"""
    left, right, top, bottom = 56, 20, 20, 46
    xmax, ymin, ymax = 1.8, -0.05, 0.6
    xs = lambda x: left + (x + 0.4) / (xmax + 0.4) * (width - left - right)
    ys = lambda y: top + (ymax - y) / (ymax - ymin) * (height - top - bottom)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    out.append(f'<rect x="{xs(-0.4):.1f}" y="{ys(ymax):.1f}" width="{xs(1.0) - xs(-0.4):.1f}" height="{ys(0.3) - ys(ymax):.1f}" fill="color-mix(in srgb,var(--s3) 9%,transparent)"/>'
               f'<text x="{xs(-0.35):.1f}" y="{ys(ymax) + 16:.1f}" font-size="12" class="t-2" font-weight="600">통과 구역 (손실 1 dB 이하 · HO 30% 이상 감소)</text>')
    for t in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        out.append(f'<line x1="{left}" y1="{ys(t):.1f}" x2="{width - right}" y2="{ys(t):.1f}" stroke="var(--line)" stroke-dasharray="2 4"/>'
                   f'<text x="{left - 6}" y="{ys(t) + 4:.1f}" text-anchor="end" font-size="10.5" class="t-3">−{t * 100:.0f}%</text>')
    for t in (-0.4, 0, 0.5, 1.0, 1.5):
        out.append(f'<text x="{xs(t):.1f}" y="{height - 26}" text-anchor="middle" font-size="10.5" class="t-3">{t:+.1f}</text>')
    out.append(f'<line x1="{xs(1.0):.1f}" y1="{top}" x2="{xs(1.0):.1f}" y2="{height - bottom}" stroke="var(--ink-3)" stroke-dasharray="5 4"/>'
               f'<line x1="{left}" y1="{ys(0.3):.1f}" x2="{width - right}" y2="{ys(0.3):.1f}" stroke="var(--ink-3)" stroke-dasharray="5 4"/>'
               f'<text x="{(left + width) / 2:.0f}" y="{height - 6}" text-anchor="middle" font-size="11.5" class="t-3">평균 신호 손실 (dB, 왼쪽일수록 좋음) →</text>'
               f'<text x="6" y="12" font-size="11.5" class="t-3">↑ 핸드오버 감소 (위일수록 좋음)</text>')
    placed = []
    for x, y, lab, col, shape in pts:
        X, Y = xs(min(x, xmax)), ys(y)
        tip = f"{lab}: 손실 {x:+.2f} dB, 핸드오버 {red(y)}"
        if shape == "sq":
            out.append(f'<rect x="{X - 6:.1f}" y="{Y - 6:.1f}" width="12" height="12" rx="2" fill="{col}" stroke="var(--surface)" stroke-width="2"><title>{esc(tip)}</title></rect>')
        elif shape == "di":
            out.append(f'<path d="M{X:.1f} {Y - 8:.1f} L{X + 8:.1f} {Y:.1f} L{X:.1f} {Y + 8:.1f} L{X - 8:.1f} {Y:.1f} Z" fill="{col}" stroke="var(--surface)" stroke-width="2"><title>{esc(tip)}</title></path>')
        else:
            out.append(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="6" fill="{col}" stroke="var(--surface)" stroke-width="2"><title>{esc(tip)}</title></circle>')
        if lab:
            ly = Y + 4
            for py in placed:
                if abs(py[0] - X) < 90 and abs(py[1] - ly) < 13:
                    ly = py[1] + 14
            placed.append((X, ly))
            out.append(f'<text x="{X + 10:.1f}" y="{ly:.1f}" font-size="11.5" class="t-2">{esc(lab)}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_xprof(prof, title_old="원래 셀", title_new="새 셀", width=300, height=220):
    """prof: {'-2':(old,new), ...} 값 dB"""
    left, top, bottom = 40, 26, 40
    ks = ["-2", "-1", "1", "2"]
    xsx = {"-2": 0, "-1": 1, "1": 2, "2": 3}
    lo, hi = -7, 3
    X = lambda k: left + 20 + xsx[k] * (width - left - 40) / 3
    Y = lambda v: top + (hi - v) / (hi - lo) * (height - top - bottom)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for t in (2, 0, -2, -4, -6):
        out.append(f'<line x1="{left}" y1="{Y(t):.1f}" x2="{width - 6}" y2="{Y(t):.1f}" stroke="var(--line)" stroke-dasharray="2 4"/>'
                   f'<text x="{left - 5}" y="{Y(t) + 4:.1f}" text-anchor="end" font-size="10" class="t-3">{t:+d}</text>')
    mx = (X("-1") + X("1")) / 2
    out.append(f'<line x1="{mx:.1f}" y1="{top - 6}" x2="{mx:.1f}" y2="{height - bottom}" stroke="var(--ink-3)" stroke-dasharray="4 4"/>'
               f'<text x="{mx:.1f}" y="{top - 10}" text-anchor="middle" font-size="11" class="t-2">핸드오버</text>')
    for lab, k in (("2행 전", "-2"), ("1행 전", "-1"), ("1행 후", "1"), ("2행 후", "2")):
        out.append(f'<text x="{X(k):.1f}" y="{height - bottom + 16}" text-anchor="middle" font-size="10.5" class="t-3">{lab}</text>')
    for idx, col, name in ((0, "var(--s1)", title_old), (1, "var(--s2)", title_new)):
        pts = [(X(k), Y(prof[k][idx])) for k in ks]
        serving = [True, True, False, False] if idx == 0 else [False, False, True, True]
        for (x1, y1), (x2, y2), s1, s2 in zip(pts, pts[1:], serving, serving[1:]):
            dash = "" if (s1 and s2) else ' stroke-dasharray="6 4"'
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="2.5"{dash}/>')
        for (x, y), k in zip(pts, ks):
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="var(--surface)" stroke-width="2"><title>{name} {k}행: {prof[k][idx]:+.1f} dB</title></circle>')
    out.append("</svg>")
    return "".join(out)


def svg_timeline(ex, t0, t1, width=900, height=330):
    """판단 장면: 위 = 신호(실제 망 서빙 값, 우리 셀 값), 아래 = 핸드오버 표시 줄"""
    net = [x for x in ex["network"]["trace"] if t0 <= x["t"] <= t1]
    pol = [x for x in ex["policy"]["trace"] if t0 <= x["t"] <= t1]
    left, right, top = 54, 16, 18
    ph = 190
    vals = [x["serv"] for x in net] + [x["val"] for x in pol if x["val"] is not None]
    lo, hi = math.floor(min(vals) / 5) * 5 - 2, math.ceil(max(vals) / 5) * 5 + 2
    Xs = lambda t: left + (t - t0) / (t1 - t0) * (width - left - right)
    Ys = lambda v: top + (hi - v) / (hi - lo) * ph
    out = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for t in range(int(math.ceil(lo / 10) * 10), int(hi) + 1, 10):
        if lo <= t <= hi:
            out.append(f'<line x1="{left}" y1="{Ys(t):.1f}" x2="{width - right}" y2="{Ys(t):.1f}" stroke="var(--line)" stroke-dasharray="2 4"/>'
                       f'<text x="{left - 6}" y="{Ys(t) + 4:.1f}" text-anchor="end" font-size="10.5" class="t-3">{t}</text>')
    out.append(f'<text x="4" y="12" font-size="11" class="t-3">RSRP (dBm)</text>')
    if -105 >= lo:
        out.append(f'<line x1="{left}" y1="{Ys(-105):.1f}" x2="{width - right}" y2="{Ys(-105):.1f}" stroke="var(--warn)" stroke-dasharray="5 4"/>'
                   f'<text x="{width - right - 4}" y="{Ys(-105) - 4:.1f}" text-anchor="end" font-size="10.5" class="t-3">약한 신호 −105</text>')

    def path(rows, key):
        d, pen = [], False
        for x in rows:
            v = x[key]
            if v is None:
                pen = False
                continue
            d.append(("L" if pen else "M") + f"{Xs(x['t']):.1f} {Ys(v):.1f}")
            pen = True
        return " ".join(d)
    out.append(f'<path d="{path(net, "serv")}" fill="none" stroke="var(--gray)" stroke-width="2.5"/>')
    out.append(f'<path d="{path(pol, "val")}" fill="none" stroke="var(--s1)" stroke-width="2.5"/>')
    # 핸드오버 줄
    y_net, y_pol = top + ph + 40, top + ph + 78
    out.append(f'<text x="{left - 6}" y="{y_net + 4}" text-anchor="end" font-size="11" class="t-2">실제 망</text>'
               f'<text x="{left - 6}" y="{y_pol + 4}" text-anchor="end" font-size="11" class="t-2">AI</text>'
               f'<line x1="{left}" y1="{y_net}" x2="{width - right}" y2="{y_net}" stroke="var(--line)"/>'
               f'<line x1="{left}" y1="{y_pol}" x2="{width - right}" y2="{y_pol}" stroke="var(--line)"/>')

    def marks(rows, y, col):
        prev, left_at, o = None, {}, []
        for x in rows:
            c = tuple(x["cur"])
            if prev is not None and c != prev:
                pp = c in left_at and x["t"] - left_at[c] < C.PP_S
                left_at[prev] = x["t"]
                kind = x.get("kind")
                lab = "강제 이동" if kind == "forced" else ("핑퐁" if pp else "핸드오버")
                X = Xs(x["t"])
                if pp:
                    o.append(f'<path d="M{X:.1f} {y - 9} L{X + 8:.1f} {y} L{X:.1f} {y + 9} L{X - 8:.1f} {y} Z" fill="var(--s2)"><title>{lab} {x["t"] - t0:.0f}초</title></path>')
                else:
                    o.append(f'<rect x="{X - 2:.1f}" y="{y - 9}" width="4" height="18" rx="1" fill="{col}"><title>{lab} {x["t"] - t0:.0f}초</title></rect>')
            prev = c
        return o
    out += marks(net, y_net, "var(--gray)")
    out += marks([dict(t=x["t"], cur=x["cur"], kind=x["kind"]) for x in pol], y_pol, "var(--s1)")
    for s in range(0, int(t1 - t0) + 1, 30):
        X = Xs(t0 + s)
        out.append(f'<text x="{X:.1f}" y="{height - 6}" text-anchor="middle" font-size="10.5" class="t-3">{s}초</text>')
    out.append("</svg>")
    return "".join(out)


def best_window(ex, span=150):
    net = ex["network"]["trace"]
    ts = [x["t"] for x in net]
    best, bt = -1, ts[0]
    for i in range(0, len(net), 3):
        t0 = ts[i]
        seg = [x for x in net if t0 <= x["t"] <= t0 + span]
        pol = [x for x in ex["policy"]["trace"] if t0 <= x["t"] <= t0 + span]
        nho = sum(1 for a, b in zip(seg, seg[1:]) if a["net"] != b["net"])
        pho = sum(1 for a, b in zip(pol, pol[1:]) if a["cur"] != b["cur"])
        score = nho - pho + 0.3 * pho
        if score > best and pho >= 1:
            best, bt = score, t0
    return bt, bt + span


def window_counts(ex, t0, t1):
    def cnt(rows, key):
        prev, left_at, ho, pp = None, {}, 0, 0
        for x in rows:
            c = tuple(x[key])
            if prev is not None and c != prev:
                ho += 1
                if c in left_at and x["t"] - left_at[c] < C.PP_S:
                    pp += 1
                left_at[prev] = x["t"]
            prev = c
        return ho, pp
    net = [x for x in ex["network"]["trace"] if t0 <= x["t"] <= t1]
    pol = [x for x in ex["policy"]["trace"] if t0 <= x["t"] <= t1]
    dec = [d for d in ex["policy"]["decisions"] if t0 <= d["t"] <= t1]
    return dict(net=cnt(net, "net"), pol=cnt(pol, "cur"), asked=len(dec), moved=sum(d["a"] for d in dec),
                loss=float(np.mean([x["serv"] - x["val"] for x in pol if x["val"] is not None])))


# ── 페이지 ─────────────────────────────────────────────────────────────────

CSS = open(ROOT / "viz_build" / "research_v3_architecture.html", encoding="utf-8").read().split("<style>")[1].split("</style>")[0]
CSS = CSS.replace("--e3:#b276e6", "--e3:#a466dd")
CSS += """
.ok{color:var(--s3);font-weight:700}.no{color:var(--s2);font-weight:700}
.big{font-size:15px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.read{font-size:12.5px;color:var(--ink-3);margin-top:4px}
.heat td.h{text-align:center;font-variant-numeric:tabular-nums;font-size:12.5px}
.pending{border:1px dashed var(--line);border-radius:10px;padding:14px 16px;margin-top:12px;color:var(--ink-3);font-size:13.5px}
"""


def card(num, title, lead, body, cid=None, color=None):
    st = f' style="border-top:3px solid {color}"' if color else ""
    return (f'<div class="card" id="{cid or "s" + num}"{st}><div class="num">{esc(num)}</div><h2>{esc(title)}</h2>'
            f'<p class="lead">{lead}</p>{body}</div>')


def build(D):
    P = []
    B = D["base"]
    net, a3, rule = B.get(("S1", "network")), B.get(("S1", "a3")), B.get(("S1", "rule"))
    M = D["main"]
    hold = D["hold"]

    # ---- 1 한 장 요약
    rows = [("기본 A3 (3 dB 넘으면 바로 옮김)", a3, "var(--s2)", "규칙"), ("조정 A3 (옮기는 조건을 데이터로 정함)", rule, "var(--s2)", "규칙"),
            ("항상 기다리기 (절대 안 옮김)", hold, "var(--gray)", "규칙")]
    for p in ("dqn", "sac", "ppo"):
        if ("A", p) in M:
            rows.append((f"{POLN[p]} (AI)", M[("A", p)], POLC[p], "AI"))
    tr = "".join(
        f'<tr><td><b>{esc(n)}</b></td><td class="num">{red(v["ho_red"])}</td><td class="num">{red(v["pp_red"])}</td>'
        f'<td class="num">{f1(v["weak_delta_pp"])}%p</td><td class="num">{f1(v["rsrp_loss"])} dB</td>'
        f'<td class="c">{" ".join(ok(x) for x in crit(v))}</td>'
        f'<td class="c">{(f"{v.get("pass_share", 1.0 if all(crit(v)) else 0.0) * 5:.0f}/5" if "pass_share" in v else ok(all(crit(v))))}</td></tr>'
        for n, v, _, _ in rows)
    t1 = ('<p class="read"><b>약한 신호</b> = 신호가 −105 dBm 이하였던 시간이 전체 시간 중 몇 %p 늘었나 (끊기기 쉬운 시간이 늘었는지, 실제 망은 1.26%) · <b>신호 손실</b> = 옮기지 않고 기다리는 동안 우리가 있는 셀 신호가 실제 망이 쓰던 셀보다 평균 몇 dB 약했나 (기다린 대가)</p>' + '<div class="tbl"><table><tr><th>방법</th><th class="num">핸드오버</th><th class="num">핑퐁</th><th class="num">약한 신호 시간</th>'
          '<th class="num">평균 신호 손실</th><th class="c">기준 ①②③④</th><th class="c">통과</th></tr>'
          '<tr class="grp"><td>기준</td><td class="num">30% 이상 감소</td><td class="num">80% 이상 감소</td><td class="num">+0.2%p 이하</td><td class="num">1 dB 이하</td><td></td><td></td></tr>'
          + tr + '</table></div>'
          '<p class="read">실제 망 기록 대비 · 31개 기록 전체(5회차 시험 합침) · AI는 예측 없는 구성 A, 반복 5회 평균, 통과 = 5회 중 4기준을 모두 지킨 횟수 · 기준 ①약한 신호 ②신호 손실 ③핸드오버 ④핑퐁</p>')
    best_ai = M.get(("A", "dqn"))
    concl = f'''<ul class="big">
      <li><b>처음으로 4기준을 모두 통과함</b> (2차: 72개 구성 중 0개) -> 가장 큰 이유는 이웃 값 +3 dB 보정. "기다림"이 더 이상 손해로 계산되지 않음</li>
      <li><b>AI와 조정 A3의 효율은 비슷함</b> -> 규칙은 이동을 더 줄였지만 시험 데이터에서 신호 기준을 조금 넘김. AI(DQN·SAC)는 신호를 덜 잃으면서 기준 안에 안정적으로 들어옴</li>
      <li><b>1·2단계 예측을 넣어도 거의 차이 없음</b> -> 구성 A~D 차이가 반복할 때 흔들리는 폭과 비슷함 (7절)</li>
      <li><b>결론은 보정값에 영향을 받음</b> -> 보정 0 dB(2차 방식)면 AI도 핸드오버 30% 기준을 못 넘고, +5 dB면 조정 A3도 통과해서 AI보다 이동을 더 줄임 (11절). 보정값을 정확히 아는 게 중요</li>
      <li><b>2단계는 경우를 나누면 차이가 보임</b> -> 핸드오버 없는 경우 A에서 예측이 더 잘 맞음, 나눠서 학습한 방법이 조금 더 나음 (4절)</li>
    </ul>'''
    P.append(card("01", "한 장 요약", "AI(DQN·SAC)가 핸드오버 −35%, 핑퐁 −98%를 줄이면서 신호 기준을 지킴. 다만 잘 맞춘 규칙과 효율은 비슷하고, 미래 예측은 판단에 거의 도움이 안 됨",
                   t1 + "<h3>결론</h3>" + concl, color="var(--s1)"))

    # ---- 1-1 숫자 읽는 법
    hbx = D["hob"]
    dq = M.get(("A", "dqn"))
    W = dq["weak_delta_pp"] if dq else 0
    Lx = dq["rsrp_loss"] if dq else 0
    rows_m = [
        ("핸드오버 −35%", "셀을 바꾼 횟수가 실제 망보다 몇 % 적은가",
         "1 − (AI를 따랐을 때 셀을 바꾼 횟수 ÷ 실제 망이 셀을 바꾼 횟수)",
         f'31개 기록에서 실제 망 {hbx["network"]["ho"]:,.0f}번 -> DQN {hbx["dqn"]["ho"]:,.0f}번 = 1 − {hbx["dqn"]["ho"]:,.0f}/{hbx["network"]["ho"]:,.0f} = {1 - hbx["dqn"]["ho"] / hbx["network"]["ho"]:.0%} 감소'),
        ("핑퐁 −98%", "옮겼다가 30초 안에 되돌아온 횟수가 실제 망보다 몇 % 적은가",
         "1 − (AI의 핑퐁 횟수 ÷ 실제 망의 핑퐁 횟수)",
         f'실제 망 {hbx["network"]["pp"]:.0f}번 -> DQN {hbx["dqn"]["pp"]:.0f}번 = 1 − {hbx["dqn"]["pp"]:.0f}/{hbx["network"]["pp"]:.0f} = {1 - hbx["dqn"]["pp"] / hbx["network"]["pp"]:.0%} 감소'),
        (f"약한 신호 {f1(W)}%p", "신호가 −105 dBm 이하였던 시간 비율이 실제 망보다 몇 %p 늘었나",
         "(AI가 있는 셀이 −105 이하인 시간 − 실제 서빙 셀이 −105 이하인 시간) ÷ 전체 시간 × 100",
         f'비교한 {net["hours"]:.1f}시간 중 약한 신호 시간이 {W / 100 * net["hours"] * 60:.1f}분 늘었다는 뜻 (실제 망은 이 시간의 {100 * net["weak_share"]:.2f}% = {net["weak_share"] * net["hours"] * 60:.1f}분이 약한 신호였음. +면 나빠짐, 기준 +0.2%p 이하)'),
        (f"신호 손실 {f1(Lx)} dB", "AI가 있는 셀 신호가 실제 서빙 셀보다 평균 몇 dB 약한가",
         "시간 평균(실제 서빙 셀 RSRP − AI가 있는 셀 RSRP)",
         f'예) 실제 망 −90, AI가 기다리는 원래 셀 −93이면 그 순간 손실 3 dB -> 전체 시간 평균이 {Lx:.2f} dB (+면 AI가 약함, 기준 1 dB 이하)'),
        ("통과 5/5", "같은 설정을 시작값만 바꿔 5번 학습했을 때 4기준을 다 지킨 횟수",
         "반복 5회 각각 31개 기록 전체로 4기준 판정", "5/5 = 5번 다 통과, 4/5 = 1번은 기준 하나를 넘김"),
        ("구성 차이 +1.2%p", "예측을 넣은 구성(B·C·D)의 핸드오버 감소율 − 예측 없는 구성(A)의 감소율",
         "(B의 핸드오버 감소율) − (A의 핸드오버 감소율)", "+면 예측을 넣어서 이동을 더 줄인 것. 반복할 때 흔들리는 폭보다 작으면 차이 없다고 봄"),
        ("PR-AUC 0.40 (1단계)", "핑퐁이 될 이동을 얼마나 잘 골라내는가 (0~1)",
         "확률이 높은 순서로 줄 세웠을 때 핑퐁이 앞쪽에 몰리는 정도", "아무렇게나 찍으면 핑퐁 비율과 같은 0.18, 완벽하면 1"),
        ("오차 4.4 dB (2단계)", "10초 뒤 RSRP 예측이 실제와 평균 몇 dB 틀렸나",
         "평균 |예측 변화 − 실제 변화|", '"지금 값 그대로"(변화 0으로 찍기)보다 작아야 의미 있음'),
        ("누가 셀지 64% (2단계)", "10초 뒤 후보 셀이 내 셀보다 셀지를 맞힌 비율",
         "(지금 차이 + 예측한 두 셀 변화)의 부호가 실제와 같은 비율", "반반 찍으면 50%"),
    ]
    trm = "".join(f'<tr><td><b>{esc(a)}</b></td><td>{esc(b)}</td><td>{esc(c)}</td><td>{esc(d)}</td></tr>' for a, b, c, d in rows_m)
    body = f'''<div class="note"><b>먼저 알아 둘 것.</b> 모든 퍼센트는 <b>실제 망 기록과 비교한 값</b>이고, <b>시뮬레이션 안에서</b> 계산한 것.
      같은 31개 기록(약 {D["hours"]:.1f}시간)을 두 가지로 셈: ① 기록에 찍힌 그대로(실제 망) ② "옮길래?" 순간마다 AI 판단을 따랐다고 치고 다시 계산(AI).
      그래서 "핸드오버 −35%"는 "실제로 핸드오버를 35% 줄였다"가 아니라 <b>"AI 판단을 따랐다면 이 기록에서 셀을 바꾼 횟수가 35% 적었을 것"</b>이라는 뜻.</div>
    <div class="tbl"><table><tr><th>숫자</th><th>무슨 뜻</th><th>계산</th><th>예시 (DQN, 구성 A)</th></tr>{trm}</table></div>
    <p class="read">핸드오버·핑퐁을 정확히 어떻게 셌는지(강제 이동 포함 여부 등)는 8절</p>'''
    P.append(card("01-1", "결과 숫자 읽는 법", "모든 % = 같은 기록에서 \"실제 망\"과 \"AI 판단을 따랐다고 친 시뮬레이션\"을 비교한 값", body, cid="s01b", color="var(--warn)"))

    # ---- 2 실험 방법 요약
    st0 = D["st0"]
    cn = st0["counts"]
    body = f'''<div class="grid3">
      <div class="box" style="--c:var(--s2)"><div class="k">1단계</div><b>핑퐁 예측</b><p>지금 옮기면 30초 안에 돌아올까? (확률 0~1)</p></div>
      <div class="box" style="--c:var(--s1)"><div class="k">2단계</div><b>10초 뒤 신호 예측</b><p>10초 뒤 내 셀과 후보 셀 RSRP는 몇 dB 바뀔까?</p></div>
      <div class="box" style="--c:var(--e3)"><div class="k">3단계</div><b>판단 모델</b><p>후보가 생길 때마다 옮김 / 기다림 (DQN · PPO · SAC)</p></div>
    </div>
    <div class="total">
      <div><div class="k">측정 기록</div><div class="v">{D["n_sessions"]}개</div><div class="s">차량·지하철·도보·정지, 약 {D["hours"]:.0f}시간</div></div>
      <div><div class="k">"옮길래?" 순간</div><div class="v">{cn["candidate_moments"]:,}번</div><div class="s">경우 A(안 옮김) {cn["case_A"]} · 경우 B(옮김) {cn["case_B"]}</div></div>
      <div><div class="k">실제 망 핸드오버</div><div class="v">{net["ho_net"]:.0f}건</div><div class="s">그중 핑퐁 {net["pp_net"]:.0f}건</div></div>
      <div><div class="k">판단 모델 학습</div><div class="v">{D["n_main"]}회</div><div class="s">구성 4 × 모델 3 × 5회차 × 반복 5</div></div>
    </div>
    <ul>
      <li><b>시뮬레이션</b>: 측정 기록을 1행씩 다시 돌리며 "옮길래?" 순간마다 판단 모델이 옮김/기다림을 고름 -> 기다리면 원래 셀 값은 이웃 목록에서 읽고 +3 dB 보정 (구조도 4절)</li>
      <li><b>데이터 나누기</b>: 날짜 기준 5묶음 -> 학습 3 · 설정 고르기 1 · 시험 1을 5번 돌아가며. 표의 숫자는 5번의 시험 결과를 합친 것 = 31개 기록 전체</li>
      <li><b>비교 대상</b>: 실제 망 기록(0점) · 기본 A3 · 조정 A3 · 항상 기다리기 (6절)</li>
      <li><b>구조도와 달라진 점</b>: 판단 모델에는 60초 시계열 입력을 직접 넣지 않음 (학습 시간 7~9배) -> 지금 상태 요약값 + 1·2단계 예측값만 받음. 다음 실험으로 넘김</li>
    </ul>'''
    P.append(card("02", "무엇을 어떻게 실험했나", "구조도(3차) 그대로 1·2·3단계를 돌림. 숫자는 모두 31개 기록 전체를 시험한 결과", body))

    # ---- 3 0단계
    gap = st0["role_gap_raw"]
    ac = st0["after_corr"]["profile"]
    fresh = gap.get("same|0-1s")
    raw_prof = {"-2": (0.0, -1.0), "-1": (0.0, -2.0), "1": (-3.0, 1.0), "2": (-3.0, 0.0)}
    after_prof = {k: (v["old"], v["new"]) for k, v in ac.items()}
    gt = "".join(f'<tr><td>{esc(k.split("|")[1].replace("0-1s", "1초 미만").replace("1-3s", "1~3초").replace("3s+", "3초 이상"))}</td><td class="num">{v["n"]}</td>'
                 f'<td class="num">{v["old_med"]:+.0f} dB</td><td class="num">{v["new_med"]:+.0f} dB</td><td class="num"><b>{v["gap_med"]:.1f} dB</b></td></tr>'
                 for k, v in gap.items() if k.startswith("same"))
    body = f'''<div class="grid2">
      <div><h3 style="margin-top:4px">보정 전 (원본 값)</h3><div class="figure">{svg_xprof(raw_prof)}</div></div>
      <div><h3 style="margin-top:4px">보정 후 (+3 dB)</h3><div class="figure">{svg_xprof(after_prof)}</div></div>
    </div>
    {legend([("원래 셀", "var(--s1)"), ("새 셀", "var(--s2)"), ("실선 = 서빙으로 찍힘 · 점선 = 이웃으로 찍힘", "var(--ink-3)")], line=True)}
    <p class="read">같은 주파수 핸드오버 중 셀 정보 1초 미만 {ac and st0["after_corr"]["n"]}건 · 세로 = 직전 행 원래 셀 값 기준 차이(중앙값) · 보정 후 두 선이 평평하면 성공</p>
    <ul>
      <li>보정 전: 핸드오버 순간 원래 셀 −3 dB 뚝, 새 셀 +3 dB 쑥 -> 역할만 바뀌었는데 값이 맞바뀜</li>
      <li>보정 후: 두 셀 모두 앞뒤로 거의 평평 -> 측정 차이가 사라짐</li>
    </ul>
    <h3>셀 정보 나이별 역할 차이 (원본)</h3>
    <div class="tbl"><table><tr><th>셀 정보 나이</th><th class="num">핸드오버</th><th class="num">원래 셀</th><th class="num">새 셀</th><th class="num">역할 차이</th></tr>{gt}</table></div>
    <p class="read">신선한 경우(1초 미만) 3.5 dB(95% 구간 {fresh["gap_ci"][0]:.1f}~{fresh["gap_ci"][1]:.1f}) -> 보정값 +3 dB. 다른 주파수 핸드오버는 쓸 수 있는 경우가 6건뿐이라 보정 안 함(0 dB)</p>'''
    P.append(card("03", "0단계: 이웃 값 보정이 맞았나", "보정 후 핸드오버 앞뒤 값이 평평해짐 -> +3 dB 보정이 측정 차이를 없앰", body))

    # ---- 4 1단계
    s1 = D["s1"]["models"]
    order = ["rule", "logistic", "xgb", "lgbm", "gru"]
    hb = [(S1N[n], s1[n]["pooled"]["pr_auc"], "var(--s2)" if n == "rule" else "var(--s1)", f'{S1N[n]} 전체 PR-AUC') for n in order if n in s1]
    hc = [(S1N[n], (s1[n].get("pooled_cand") or {}).get("pr_auc", 0), "var(--s2)" if n == "rule" else "var(--s1)", f'{S1N[n]} 옮길래 순간 PR-AUC') for n in order if n in s1]
    t = "".join(f'<tr><td><b>{S1N[n]}</b></td><td class="num">{s1[n]["pooled"]["pr_auc"]:.2f}</td><td class="num">{(s1[n].get("pooled_cand") or {}).get("pr_auc", float("nan")):.2f}</td>'
                f'<td class="num">{s1[n]["pooled"]["roc_auc"]:.2f}</td><td class="num">{s1[n]["pooled"]["fpr_at_80_recall"] * 100:.0f}%</td></tr>' for n in order if n in s1)
    pp_share = st0["counts"]["stage1_pp_share"]
    body = f'''<div class="grid2">
      <div><h3 style="margin-top:4px">전체 핸드오버 ({st0["counts"]["stage1_n"]:,}건)</h3><div class="figure">{svg_hbar(hb, 0.7, lambda v: f"{v:.2f}", width=420, ref=pp_share, ref_label=f"찍기 수준 {pp_share:.2f}")}</div></div>
      <div><h3 style="margin-top:4px">"옮길래?" 순간과 같은 경우만</h3><div class="figure">{svg_hbar(hc, 0.7, lambda v: f"{v:.2f}", width=420)}</div></div>
    </div>
    <p class="read">점수 = PR-AUC (핑퐁을 얼마나 잘 골라내나, 0~1, 길수록 좋음) · 핑퐁 비율이 {pp_share:.0%}라 아무렇게나 찍으면 {pp_share:.2f}</p>
    <div class="tbl"><table><tr><th>모델</th><th class="num">PR-AUC 전체</th><th class="num">PR-AUC 옮길래? 순간</th><th class="num">ROC-AUC</th><th class="num">핑퐁 80% 잡을 때 정상 이동 잘못 막는 비율</th></tr>{t}</table></div>
    <ul>
      <li>가장 단순한 Logistic과 GRU가 가장 좋음. 트리 모델(XGBoost·LightGBM)은 조금 낮음</li>
      <li>핑퐁 80%를 미리 잡으려면 정상 이동도 40% 넘게 막아야 함 -> 핑퐁은 미리 맞히기 어려움</li>
    </ul>'''
    P.append(card("04", "1단계: 핑퐁을 미리 알 수 있나", "찍기(0.18)보다는 낫지만(0.40) 정확히 맞히기는 어려움. 단순한 Logistic이 가장 좋음", body, cid="s4a"))

    # ---- 5 2단계 (교수님 질문)
    s2 = D["s2"]["models"]
    po = lambda n, cs: s2[n]["pooled"][cs]
    best1 = min((n for n in ("lgbm", "gru", "lstm") if n in s2), key=lambda n: po(n, "all")["mae_cur"])
    best2 = min((n for n in ("lgbm_split", "gru_split", "lstm_split") if n in s2), key=lambda n: po(n, "all")["mae_cur"])
    g_cur = [(lab, [po("persist", cs)["mae_cur"], po(best1, cs)["mae_cur"], po(best2, cs)["mae_cur"]]) for lab, cs in (("경우 A · 10초 안 핸드오버 없음", "A"), ("경우 B · 10초 안 핸드오버 있음", "B"))]
    g_who = [(lab, [po("persist", cs)["who_acc"], po(best1, cs)["who_acc"], po(best2, cs)["who_acc"]]) for lab, cs in (("경우 A · 핸드오버 없음", "A"), ("경우 B · 핸드오버 있음", "B"))]
    ser = [("지금 값 그대로 (예측 안 함)", "var(--gray)"), (f"{S2N[best1]} · 한꺼번에 학습", "var(--s1)"), (f"{S2N[best2]} · 나눠서 학습", "var(--e3)")]
    rowsx = ""
    for n in ("persist", "lgbm", "gru", "lstm", "lgbm_split", "gru_split", "lstm_split"):
        if n not in s2:
            continue
        cells = ""
        for cs in ("A", "B", "all"):
            q = po(n, cs)
            cells += f'<td class="num">{q["mae_cur"]:.2f}</td><td class="num">{q["mae_cand"]:.2f}</td><td class="num">{q["who_acc"] * 100:.0f}%</td>'
        meth = "기준" if n == "persist" else ("나눠서" if "split" in n else "한꺼번에")
        rowsx += f'<tr><td><b>{esc(S2N[n].replace(" (나눠서)", ""))}</b></td><td>{meth}</td>{cells}</tr>'
    m1 = [po(n, "all")["mae_cur"] for n in ("lgbm", "gru", "lstm") if n in s2]
    m2 = [po(n, "all")["mae_cur"] for n in ("lgbm_split", "gru_split", "lstm_split") if n in s2]
    ms = D["s2"]["representatives"]
    nsplit = sum(1 for r in ms.values() if r["representative"] and r["representative"].endswith("_split"))
    miss = None
    body = f'''<div class="note info"><b>교수님 질문.</b> "10초 안에 핸드오버가 일어나는 경우와 아닌 경우를 같은 기준으로 비교해도 되나" · "핸드오버 여부로 나눠서 학습해야 한다"
      -> 결과를 경우 A(10초 안 핸드오버 없음)와 B(있음)로 나눠서 보고, <b>한꺼번에 학습</b>(방법 1)과 <b>나눠서 학습 + 핸드오버 확률로 섞기</b>(방법 2)를 비교함</div>
    <div class="ex">입력: 최근 60초 내 셀·후보 셀 RSRP(보정값) 등 <span class="ar">-></span> 정답: 10초 뒤 내 셀 변화, 후보 셀 변화 (dB)<br>
      예) 지금 내 셀 −98 · 후보 −94 <span class="ar">-></span> 10초 뒤 내 셀 −101 · 후보 −94 <span class="ar">-></span> 정답: 내 셀 −3 dB · 후보 0 dB</div>
    <h3>① 10초 뒤 내 셀 값 오차 (짧을수록 좋음)</h3>
    <div class="figure">{svg_grouped(g_cur, ser, 6, lambda v: f"{v:.1f}", ylab="평균 오차 (dB)")}</div>
    {legend(ser)}
    <h3>② 10초 뒤 누가 더 셀지 맞힌 비율 (높을수록 좋음)</h3>
    <div class="figure">{svg_grouped(g_who, ser, 0.8, lambda v: f"{v * 100:.0f}%", ylab="맞힌 비율", ref=0.5, ref_label="반반 찍기 50%")}</div>
    <ul>
      <li><b>경우 A(핸드오버 없음)에서 예측이 더 잘 맞음</b>: 내 셀 오차 {po("persist", "A")["mae_cur"]:.2f} -> {min(po(best1, "A")["mae_cur"], po(best2, "A")["mae_cur"]):.2f} dB, 누가 셀지 {po("persist", "A")["who_acc"] * 100:.0f}% -> {max(po(n, "A")["who_acc"] for n in s2) * 100:.0f}%</li>
      <li><b>경우 B(핸드오버 있음)는 개선이 작음</b>: 누가 셀지 맞힌 비율이 거의 그대로 -> 옮겨 가는 상황은 미리 알기 어려움</li>
      <li><b>2차와 반대 결과</b>: 2차는 핸드오버 있는 구간에서만 좋아 보였음(측정 차이 때문). 보정 후에는 그 착시가 사라짐 -> 교수님 지적대로 두 경우를 섞어 보면 안 됐음</li>
      <li><b>나눠서 학습(방법 2)이 조금 더 나음</b>: 내 셀 오차 평균 {np.mean(m1):.2f} -> {np.mean(m2):.2f} dB, 회차별 대표 5개 중 {nsplit}개가 방법 2</li>
      <li>후보 셀 예측은 거의 개선 안 됨. 10초 뒤 후보 셀이 이웃 목록에서 사라져 정답을 못 만드는 경우가 38% (내 셀 17%)</li>
    </ul>
    <h3>모델별 전체 결과</h3>
    <div class="tbl"><table><tr><th rowspan="2">모델</th><th rowspan="2">학습</th><th colspan="3" class="c">경우 A (핸드오버 없음)</th><th colspan="3" class="c">경우 B (핸드오버 있음)</th><th colspan="3" class="c">전체</th></tr>
      <tr><th class="num">내 셀</th><th class="num">후보</th><th class="num">누가 셀지</th><th class="num">내 셀</th><th class="num">후보</th><th class="num">누가 셀지</th><th class="num">내 셀</th><th class="num">후보</th><th class="num">누가 셀지</th></tr>{rowsx}</table></div>
    <p class="read">내 셀·후보 = 평균 오차(dB) · 누가 셀지 = 10초 뒤 후보가 나보다 셀지 맞힌 비율 · 경우 A {po("persist", "A")["n"]}개 · B {po("persist", "B")["n"]}개 표본(후보 최대 3개)</p>'''
    P.append(card("05", "2단계: 10초 뒤 나와 후보 셀을 알 수 있나 (교수님 질문)", "핸드오버 없는 경우(A)에서는 예측이 지금 값보다 잘 맞음. 나눠서 학습하는 방법이 조금 더 나음. 핸드오버 있는 경우(B)는 여전히 어려움", body, cid="s5", color="var(--s1)"))

    # ---- 6 비교 대상
    prm = rule["params"]
    def rng(key, act):
        xs = [p[key][act] for p in prm]
        return f"{min(xs):.0f}~{max(xs):.0f}"
    ptab = "".join(f'<tr><td>{ACTN[a]}</td><td class="num">{rng("extra", a)} dB</td><td class="num">{rng("ttt", a)}초</td><td class="num">{rng("recent", a)} dB</td></tr>' for a in ("car", "subway", "walking"))
    body = f'''<div class="grid3">
      <div class="box" style="--c:var(--s2)"><div class="k">기본 A3</div><b>이웃이 3 dB 이상 세면 바로 옮김</b><p>손대지 않는 표준 규칙. 3 dB 넘자마자 옮겨서 스스로 핑퐁을 만들기도 함</p></div>
      <div class="box" style="--c:var(--s2)"><div class="k">조정 A3</div><b>기본 A3에 옮기는 조건 3개를 더하고, 조건 값은 학습 데이터에서 정함</b><p>이동수단별로 값을 200번 바꿔 보며 고름. AI와 같은 기준(신호 지키면서 HO + 4×핑퐁 최소)으로 고름</p></div>
      <div class="box" style="--c:var(--gray)"><div class="k">항상 기다리기</div><b>후보가 생겨도 절대 안 옮김</b><p>원래 셀이 사라질 때만 강제로 옮김. "그냥 막기만 하면?"을 보는 비교 대상</p></div>
    </div>
    <h3>조정 A3가 정한 조건 값 (5회차 범위)</h3>
    <div class="tbl"><table><tr><th>이동수단</th><th class="num">추가 dB (3 dB 위에 더)</th><th class="num">대기 시간</th><th class="num">최근 떠난 셀이면 추가 dB</th></tr>{ptab}</table></div>
    <ul>
      <li><b>"방금 떠난 셀로는 7~10 dB 더 세야 돌아감"</b>이 핑퐁을 없앤 핵심 조건</li>
      <li>지하철은 기준을 높이고(3~6 dB 더), 차량은 기준은 그대로 두고 몇 초 기다림</li>
      <li>결과: 핸드오버 {red(rule["ho_red"])}, 핑퐁 {red(rule["pp_red"])} -> 이동은 가장 많이 줄였지만 신호 손실 {rule["rsrp_loss"]:.2f} dB로 기준(1 dB)을 시험 데이터에서 살짝 넘김</li>
      <li>항상 기다리기: 핸드오버 {red(hold["ho_red"])} · 핑퐁 {red(hold["pp_red"])}이지만 손실 {hold["rsrp_loss"]:.2f} dB · 약한 신호 {f1(hold["weak_delta_pp"])}%p -> 기준 실패. AI는 질문 3번 중 1번꼴로 옮김(DQN 33%·SAC 31%·PPO 18%) -> 그냥 막는 게 아니라 <b>언제 옮겨야 신호를 안 잃는지</b>를 배움</li>
    </ul>'''
    P.append(card("06", "비교 대상: 기본 A3 · 조정 A3 · 항상 기다리기", "AI가 이겨야 할 가장 센 상대는 조정 A3. 무조건 버티기는 신호를 너무 잃어서 실패", body))

    # ---- 7 주 실험
    pts = [(0, 0, "실제 망", "var(--gray)", "sq"), (a3["rsrp_loss"], a3["ho_red"], "기본 A3", "var(--s2)", "sq"),
           (rule["rsrp_loss"], rule["ho_red"], "조정 A3", "var(--s2)", "di"), (hold["rsrp_loss"], hold["ho_red"], "항상 기다리기", "var(--gray)", "di")]
    for (cfgn, p), v in sorted(M.items()):
        pts.append((v["rsrp_loss"], v["ho_red"], f"{POLN[p]}" if cfgn == "A" else "", POLC[p], "ci"))
    trs = ""
    for cfgn in "ABCD":
        for p in ("dqn", "ppo", "sac"):
            v = M.get((cfgn, p))
            if not v:
                continue
            trs += (f'<tr><td>{esc(CFGN[cfgn])}</td><td><b style="color:{POLC[p]}">●</b> {POLN[p]}</td><td class="num">{red(v["ho_red"])}</td><td class="num">{red(v["pp_red"])}</td>'
                    f'<td class="num">{f1(v["weak_delta_pp"])}%p</td><td class="num">{f1(v["rsrp_loss"])} dB</td><td class="num">{v["ho_red_min"] * 100:.0f}~{v["ho_red_max"] * 100:.0f}%</td>'
                    f'<td class="c">{v["pass_share"] * v["n"]:.0f}/{v["n"]}</td></tr>')
    eff = []
    for p in ("dqn", "ppo", "sac"):
        if ("A", p) not in M:
            continue
        a_ = M[("A", p)]
        eff.append((POLN[p], [(M[(c, p)]["ho_red"] - a_["ho_red"]) * 100 for c in "BCD"]))
    effsvg = []
    for name, vals in eff:
        effsvg.append(f"<tr><td><b>{name}</b></td>" + "".join(f'<td class="num">{v:+.1f}%p</td>' for v in vals) + "</tr>")
    spread = max(M[(c, p)]["ho_red_max"] - M[(c, p)]["ho_red_min"] for (c, p) in M) * 100
    body = f'''<div class="figure">{svg_scatter(pts)}</div>
    {legend([("실제 망 · 항상 기다리기", "var(--gray)"), ("규칙 (기본 A3 · 조정 A3)", "var(--s2)"), ("Double DQN", POLC["dqn"]), ("PPO", POLC["ppo"]), ("SAC", POLC["sac"])])}
    <p class="read">점 하나 = 방법 하나 (AI는 구성 A~D 각각, 반복 5회 평균) · 초록 칸 안이 손실·핸드오버 기준 통과 · 왼쪽 위로 갈수록 좋음 · 점에 마우스를 올리면 숫자</p>
    <ul>
      <li>AI 점은 모두 통과 구역 안. DQN·SAC는 왼쪽(신호 손실 적음), PPO는 위(이동 더 줄임, 신호 더 잃음)</li>
      <li>조정 A3는 더 위에 있지만 손실 1 dB 선을 살짝 넘음. 항상 기다리기는 오른쪽 밖</li>
    </ul>
    <h3>예측을 넣으면 얼마나 달라지나 (구성 A 대비 핸드오버 감소 차이)</h3>
    <div class="tbl"><table><tr><th>모델</th><th class="num">B +10초 뒤 신호</th><th class="num">C +핑퐁 확률</th><th class="num">D +둘 다</th></tr>{"".join(effsvg)}</table></div>
    <p class="read">+면 예측을 넣었을 때 핸드오버를 더 줄임 · 같은 구성을 5번 반복했을 때 흔들리는 폭이 최대 {spread:.0f}%p</p>
    <ul><li>차이가 ±2%p 안 -> 반복할 때 흔들리는 폭과 비슷함 -> <b>예측이 판단에 도움이 됐다고 말할 수 없음</b></li>
      <li>이유 추정: 판단에 필요한 정보(지금 차이, 머문 시간, 최근 떠난 셀인지)를 판단 모델이 이미 받고 있음. 1·2단계 예측이 그 이상을 거의 못 더함</li></ul>
    <h3>전체 표</h3>
    <p class="read"><b>약한 신호</b> = 신호가 −105 dBm 이하였던 시간이 전체 시간 중 몇 %p 늘었나 (끊기기 쉬운 시간이 늘었는지, 실제 망은 1.26%) · <b>신호 손실</b> = 옮기지 않고 기다리는 동안 우리가 있는 셀 신호가 실제 망이 쓰던 셀보다 평균 몇 dB 약했나 (기다린 대가)</p>
    <div class="tbl"><table><tr><th>구성</th><th>모델</th><th class="num">핸드오버</th><th class="num">핑퐁</th><th class="num">약한 신호</th><th class="num">신호 손실</th><th class="num">핸드오버 감소 범위</th><th class="c">통과</th></tr>{trs}</table></div>
    <p class="read">구성 B·C·D에 넣은 1·2단계 모델은 회차마다 설정 고르기 묶음 1위 (모든 조합 결과는 10절)</p>'''
    P.append(card("07", "3단계 주 실험: AI가 옮길지 말지를 잘 정하나", "모든 AI가 4기준 통과. DQN·SAC는 신호를 아끼고 PPO는 이동을 더 줄임. 예측을 넣고 빼도 차이 없음", body, color="var(--e3)"))

    # ---- 8 숫자가 정확히 뭘 센 건가
    pp = D["pp"]
    hb = D["hob"]
    def hrow(lab, v, note=""):
        return (f'<tr><td><b>{esc(lab)}</b></td><td class="num">{v["ho"]:,.0f}</td><td class="num">{v.get("policy", 0):,.0f}</td>'
                f'<td class="num">{v.get("forced", 0):,.0f}</td><td class="num">{(v["net"] if lab != "실제 망 기록" else 0):,.0f}</td><td class="num"><b>{v["pp"]:,.0f}</b></td><td>{esc(note)}</td></tr>')
    tb = hrow("실제 망 기록", hb["network"], "기록에 찍힌 셀 변경 그대로")
    tb += hrow("기본 A3", hb["a3"])
    tb += hrow("조정 A3", hb["rule"])
    for p_ in ("dqn", "sac", "ppo"):
        if p_ in hb:
            tb += hrow(POLN[p_], hb[p_], "반복 5회 평균")
    body = f'''<div class="note info"><b>정의 (코드 그대로).</b><br>
      · <b>핸드오버</b> = 시뮬레이션에서 우리가 있는 셀이 바뀐 횟수. 세 종류를 다 셈: ① 판단 모델이 "옮김"을 고름 ② <b>강제 이동</b>(원래 셀이 이웃 목록에서 사라져서 실제 망이 간 셀로 옮김) ③ 다른 주파수 이동(실제 망을 그대로 따라감)<br>
      · <b>핑퐁</b> = 셀을 바꿀 때, 그 셀이 <b>30초 안에 떠났던 셀</b>이면 1건 (예: A -> B -> A, 다시 A로 온 순간 1건)<br>
      · <b>세는 범위</b> = 31개 기록 약 {D["hours"]:.1f}시간 전체. 각 기록은 그 기록을 학습에 안 쓴 모델로 1번씩 시험<br>
      · <b>비교</b> = 같은 기록에서 "실제 망이 바꾼 횟수" vs "판단 모델을 따랐을 때 바뀐 횟수". 실제로 줄인 게 아니라 <b>시뮬레이션 안에서의 횟수</b></div>
    <h3>핸드오버·핑퐁 숫자 뜯어보기 (31개 기록 합계)</h3>
    <div class="tbl"><table><tr><th>방법</th><th class="num">핸드오버 전체</th><th class="num">① 직접 옮김</th><th class="num">② 강제 이동</th><th class="num">③ 다른 주파수</th><th class="num">핑퐁</th><th>비고</th></tr>{tb}</table></div>
    <p class="read">핑퐁 −98% = 실제 망 {hb["network"]["pp"]:.0f}건 -> DQN {hb["dqn"]["pp"]:.0f}건 · 핸드오버 −35% = {hb["network"]["ho"]:,.0f}건 -> {hb["dqn"]["ho"]:,.0f}건</p>
    <ul>
      <li><b>AI 핸드오버의 약 1/3은 강제 이동</b>: 기다리다가 원래 셀이 안 보이게 되면 어쩔 수 없이 옮긴 것. AI가 "직접 고른" 이동은 {hb["dqn"]["policy"]:,.0f}건</li>
      <li>조정 A3는 직접 옮김이 {hb["rule"]["policy"]:,.0f}건뿐이고 강제 이동이 {hb["rule"]["forced"]:,.0f}건 -> 거의 버티다가 밀려서 옮기는 방식 -> 그래서 신호를 더 잃음</li>
    </ul>
    <h3>핑퐁이 이렇게 많이 줄어드는 이유</h3>
    <div class="total">
      <div><div class="k">실제 망 핑퐁 중 처음 옮길 때 새 셀이 3 dB도 안 셌던 비율</div><div class="v">{pp["lt3"] * 100:.0f}%</div><div class="s">보정 후 기준, 중앙값 {pp["margin_med"]:+.0f} dB ({pp["n_m"]}건 중)</div></div>
      <div><div class="k">5초 안에 되돌아온 핑퐁</div><div class="v">{pp["le5"] * 100:.0f}%</div><div class="s">10초 안 {pp["le10"] * 100:.0f}% · 중앙값 {pp["dwell_med"]:.1f}초 ({pp["n"]}건 중)</div></div>
      <div><div class="k">기본 A3의 핑퐁 감소</div><div class="v">{red(a3["pp_red"])}</div><div class="s">3 dB 넘자마자 옮겨서 새 핑퐁을 만듦</div></div>
    </div>
    <ul>
      <li>시뮬레이션은 이웃이 3 dB 이상 셀 때만 "옮길래?"를 물음 -> 실제 망 핑퐁의 {pp["lt3"] * 100:.0f}%는 판단 모델이 질문조차 안 받는 상황 -> 원래 셀에 그대로 있으니 핑퐁이 안 생김</li>
      <li>나머지도 대부분 몇 초 만에 되돌아온 것 -> 잠깐 기다리기만 하면 사라짐. AI와 조정 A3는 이걸 배움 (기본 A3는 못 함)</li>
      <li><b>한계</b>: 실제로는 핸드오버를 망이 결정하고, 우리가 못 보는 이유(기지국 부하 등)로 옮겼을 수 있음. 시뮬레이션은 "안 옮기고 버틸 수 있다"고 가정함 -> 98%는 "이 기록 안에서 불필요해 보이는 핑퐁의 비율"로 읽어야 함</li>
    </ul>'''
    P.append(card("08", "핸드오버·핑퐁 숫자가 정확히 뭘 센 건가", "핑퐁 −98% = 31개 기록에서 실제 망 353건이 시뮬레이션 안에서 8건으로 줄었다는 뜻. 대부분 몇 초 만에 되돌아온 핑퐁이라 기다리기만 해도 사라짐", body))

    # ---- 9 판단 장면
    exb = ""
    ex0 = D["ex"].get("dqn")
    if ex0:
        t0, t1 = best_window(ex0)
        for p in ("dqn", "sac"):
            ex = D["ex"].get(p)
            if not ex:
                continue
            w = window_counts(ex, t0, t1)
            tot = ex["policy"]["totals"]
            ntot = ex["network"]["totals"]
            exb += f'''<h3>{POLN[p]}</h3>
            <div class="figure scroll">{svg_timeline(ex, t0, t1)}</div>
            <ul><li>이 {t1 - t0:.0f}초 동안: 실제 망 핸드오버 {w["net"][0]}건(핑퐁 {w["net"][1]}) -> {POLN[p]} {w["pol"][0]}건(핑퐁 {w["pol"][1]}) · "옮길래?" {w["asked"]}번 중 {w["moved"]}번 옮김 · 평균 신호 차이 {w["loss"]:+.1f} dB</li>
            <li>이 기록 전체: 실제 망 {ntot["ho"]:.0f}건(핑퐁 {ntot["pp"]:.0f}) -> {POLN[p]} {tot["ho"]:.0f}건(핑퐁 {tot["pp"]:.0f})</li></ul>'''
        exb = f'''<p>기록: 2026-09-24 지하철 (핑퐁이 가장 많았던 기록, 회차 3의 시험 기록 -> 학습 때 안 본 기록) · 구성 A로 다시 학습한 모델</p>
        {legend([("실제 망 서빙 셀 신호", "var(--gray)"), ("AI가 있는 셀 신호 (기다리는 중이면 이웃 목록 값 +3 dB)", "var(--s1)")], line=True)}
        {legend([("핸드오버 (막대)", "var(--ink-3)"), ("핑퐁 (다이아몬드)", "var(--s2)")])}
        {exb}
        <ul><li>읽는 법: 회색 선과 파란 선이 겹치면 같은 셀에 있는 것. 회색 줄의 막대(실제 망 이동)가 파란 줄에 없으면 AI가 기다린 것</li>
        <li>AI는 실제 망이 왔다 갔다 한 구간에서 원래 셀에 머물고, 신호 차이가 크게 벌어질 때만 옮김</li></ul>'''
    P.append(card("09", "판단 장면 예시 2개 (DQN · SAC)", "실제 망이 몇 초 간격으로 왔다 갔다 할 때 AI는 기다리고, 신호가 확실히 나빠질 때만 옮김", exb or '<div class="pending">예시 준비 중</div>'))

    # ---- 10 모든 조합
    G = D["grid"]
    gb = ""
    for p in ("ppo", "dqn"):
        n = D["n_grid"].get(p, 0)
        if n < 240:
            gb += f'<div class="pending">{POLN[p]} 모든 조합: {n}/240 진행 중 -> 끝나면 이 자리에 표가 들어감</div>'
            continue
        cells = [v for (pp_, *_), v in G.items() if pp_ == p]
        vals = [v["ho_red"] for v in cells]
        lo, hi = min(vals), max(vals)
        def cell(v):
            a = 0 if hi == lo else (v["ho_red"] - lo) / (hi - lo)
            mark = "" if all(crit(v)) else " ×"
            return f'<td class="h" style="background:color-mix(in srgb,var(--s1) {10 + 45 * a:.0f}%,transparent)" title="손실 {v["rsrp_loss"]:+.2f} dB, 핑퐁 {red(v["pp_red"])}">{red(v["ho_red"])}{mark}</td>'
        head = "<tr><th>1단계 \\ 2단계</th><th>없음</th>" + "".join(f"<th>{esc(S2N[x])}</th>" for x in S2N) + "</tr>"
        body_r = ""
        for r in [None] + list(S1N):
            row = f"<tr><td><b>{esc(S1N.get(r, '없음'))}</b></td>"
            for x in [None] + list(S2N):
                cfgn = "A" if (r is None and x is None) else ("B" if r is None else ("C" if x is None else "D"))
                v = G.get((p, cfgn, r, x))
                row += cell(v) if v else "<td></td>"
            body_r += row + "</tr>"
        gb += f'''<h3>{POLN[p]} · 핸드오버 감소 (48개 구성 × 5회차, 반복 1회)</h3>
        <div class="tbl heat"><table>{head}{body_r}</table></div>
        <p class="read">진할수록 핸드오버를 더 줄임 · × = 4기준 중 하나 이상 실패 · 칸에 마우스를 올리면 신호 손실·핑퐁 · 범위 {red(hi)} ~ {red(lo)}</p>'''
    P.append(card("10", "모든 조합: 1단계 × 2단계 모델을 다 바꿔 보면", "어떤 예측 모델을 넣어도 결과가 비슷한지 확인 (PPO 먼저, DQN 다음)", gb))

    # ---- 11 보조 실험
    A_ = D["aux"]
    ab = ""
    rows_aux = []
    for key, lab in ((("method_other", "B"), "B: 2단계를 다른 방법 대표로"), (("method_other", "D"), "D: 2단계를 다른 방법 대표로"),
                     (("sinr", "A"), "A + SINR 벌점"), (("sinr", "D"), "D + SINR 벌점")):
        for p in ("dqn", "ppo", "sac"):
            v = A_.get(key + (p,))
            if v:
                base_v = M.get((key[1], p))
                rows_aux.append(f'<tr><td>{esc(lab)}</td><td>{POLN[p]}</td><td class="num">{red(v["ho_red"])}</td><td class="num">{red(v["pp_red"])}</td><td class="num">{f1(v["rsrp_loss"])} dB</td>'
                                f'<td class="num">{f1(v["sinr_loss"])} dB</td><td class="num">{red(base_v["ho_red"]) if base_v else "−"}</td><td class="c">{ok(all(crit(v)))}</td></tr>')
    if rows_aux:
        ab += ('<h3>2단계 방법 바꾸기 · SINR 벌점</h3><div class="tbl"><table><tr><th>실험</th><th>모델</th><th class="num">핸드오버</th><th class="num">핑퐁</th><th class="num">신호 손실</th><th class="num">SINR 손실</th><th class="num">주 실험 같은 구성 HO</th><th class="c">통과</th></tr>'
               + "".join(rows_aux) + '</table></div><p class="read">반복 1회 · 주 실험은 반복 5회 평균</p>')
    else:
        ab += '<div class="pending">2단계 방법 바꾸기 · SINR 벌점: 진행 중</div>'
    if D["corr"]:
        cr = []
        for c, lab in (("c0", "0 dB (2차 방식)"), ("c3", "+3 dB (주 실험)"), ("c5", "+5 dB")):
            if c == "c3":
                pol = {k: v for k, v in M.items() if k[0] in "AD"}
                bb = B
            elif c in D["corr"]:
                pol, bb = D["corr"][c]["pol"], D["corr"][c]["base"]
            else:
                continue
            for (cfgn, p), v in sorted(pol.items()):
                if cfgn == "A":
                    cr.append(f'<tr><td>{lab}</td><td>{POLN[p]}</td><td class="num">{red(v["ho_red"])}</td><td class="num">{red(v["pp_red"])}</td><td class="num">{f1(v["rsrp_loss"])} dB</td><td class="c">{ok(all(crit(v)))}</td></tr>')
            r_ = bb.get(("S1", "rule"))
            if r_:
                cr.append(f'<tr><td>{lab}</td><td>조정 A3</td><td class="num">{red(r_["ho_red"])}</td><td class="num">{red(r_["pp_red"])}</td><td class="num">{f1(r_["rsrp_loss"])} dB</td><td class="c">{ok(all(crit(r_)))}</td></tr>')
        ab += ('<h3>보정값을 바꾸면 (구성 A)</h3><div class="tbl"><table><tr><th>보정값</th><th>방법</th><th class="num">핸드오버</th><th class="num">핑퐁</th><th class="num">신호 손실</th><th class="c">통과</th></tr>'
               + "".join(cr) + '</table></div><p class="read">보정값 0·5 dB는 반복 1회 · 결론이 보정값에 따라 달라지는지 보는 용도</p>')
    else:
        ab += '<div class="pending">보정값 0 · 5 dB 실험: 진행 중</div>'
    S2r = D["s2run"]
    if S2r:
        rs = []
        for (cfgn, p), v in sorted(S2r.items()):
            rs.append(f'<tr><td>{esc(CFGN[cfgn])}</td><td>{POLN[p]}</td><td class="num">{red(v["ho_red"])}</td><td class="num">{red(v["pp_red"])}</td><td class="num">{f1(v["sinr_loss"])} dB</td><td class="num">{f1(v["weak_delta_pp"])}%p</td></tr>')
        r2 = B.get(("S2", "rule"))
        if r2:
            rs.append(f'<tr><td>조정 A3 (S2)</td><td>규칙</td><td class="num">{red(r2["ho_red"])}</td><td class="num">{red(r2["pp_red"])}</td><td class="num">{f1(r2["sinr_loss"])} dB</td><td class="num">{f1(r2["weak_delta_pp"])}%p</td></tr>')
        ab += ('<h3>S2: 다른 주파수로 옮기는 것까지 고르게 하면 (참고용)</h3><div class="tbl"><table><tr><th>구성</th><th>모델</th><th class="num">핸드오버</th><th class="num">핑퐁</th><th class="num">SINR 손실</th><th class="num">약한 신호</th></tr>'
               + "".join(rs) + '</table></div><p class="read">다른 주파수 이웃 값은 보정 못 함(쓸 수 있는 핸드오버 6건) · 반복 1회 · 참고용</p>')
    else:
        ab += '<div class="pending">S2 (다른 주파수 이동): 진행 중</div>'
    P.append(card("11", "보조 실험", "결론이 설정을 바꿔도 유지되는지 확인", ab))

    # ---- 12 이동수단별
    AC = D["act"]
    rr = ""
    for a in ("car", "subway", "walking", "home"):
        for who, lab in (("rule", "조정 A3"), ("dqn", "Double DQN"), ("sac", "SAC"), ("ppo", "PPO")):
            v = AC.get((who, a))
            if not v:
                continue
            rr += (f'<tr><td>{ACTN[a]}</td><td>{lab}</td><td class="num">{v["ho_net"]:.0f}</td><td class="num">{red(v["ho_red"])}</td><td class="num">{red(v["pp_red"]) if v["pp_red"] == v["pp_red"] else "−"}</td>'
                   f'<td class="num">{f1(v["weak_delta_pp"])}%p</td><td class="num">{f1(v["rsrp_loss"])} dB</td></tr>')
    body = f'''<p class="read"><b>약한 신호</b> = 신호가 −105 dBm 이하였던 시간이 전체 시간 중 몇 %p 늘었나 (끊기기 쉬운 시간이 늘었는지, 실제 망은 1.26%) · <b>신호 손실</b> = 옮기지 않고 기다리는 동안 우리가 있는 셀 신호가 실제 망이 쓰던 셀보다 평균 몇 dB 약했나 (기다린 대가)</p><div class="tbl"><table><tr><th>이동수단</th><th>방법</th><th class="num">실제 망 핸드오버</th><th class="num">핸드오버</th><th class="num">핑퐁</th><th class="num">약한 신호</th><th class="num">신호 손실</th></tr>{rr}</table></div>
    <p class="read">AI는 구성 A, 반복 5회 합침 · 도보·정지는 판단 순간이 적어서 참고만</p>'''
    P.append(card("12", "이동수단별 결과", "차량·지하철 모두 같은 경향. 도보·정지는 기록이 적어 참고용", body))

    # ---- 13 한계
    body = '''<ul>
      <li><b>이웃 값 보정은 폰 1대 기준</b>이고 원인(모뎀 내부 처리)은 확인 못 함 -> 루팅 폰 + 모뎀 로그(MobileInsight·QXDM)로 확인 필요</li>
      <li><b>시뮬레이션은 실제 망 반응을 반영 못 함</b>: 안 옮기고 버틸 수 있다고 가정. 실제 핸드오버는 망이 결정함</li>
      <li><b>마지막 확인 미실시</b>: 11/16 이후 새 측정 기록이 아직 없음 -> 발표 후 차량·지하철 각 2회 이상 측정해서 설정 고정 후 1회 시험</li>
      <li><b>판단 모델에 60초 시계열 직접 입력은 안 함</b>: 학습 시간 7~9배 -> 다음 실험(구성 A·D만)</li>
      <li><b>예측이 판단에 도움 안 된 이유</b>를 따로 확인해야 함: 판단 모델이 이미 받는 정보와 겹치는지</li>
    </ul>'''
    P.append(card("13", "한계와 다음 할 일", "결과는 시뮬레이션 안에서의 결과. 새 측정 기록으로 마지막 확인이 남음", body))

    # ---- 14 용어
    terms = [("RSRP", "셀 신호 세기(dBm). −80 강함, −105 이하 약함"), ("서빙 셀 / 이웃 셀", "지금 붙어 있는 셀 / 주변에서 같이 재는 셀"),
             ("핸드오버 / 핑퐁", "셀을 바꾸는 것 / 바꿨다가 30초 안에 원래 셀로 돌아오는 것"), ("A3 규칙", "이웃이 일정 dB 이상 세면 옮기는 기본 규칙"),
             ("경우 A / B", "판단 순간부터 10초 안에 실제 망이 셀을 안 바꿈 / 바꿈"), ("PR-AUC", "드문 사건(핑퐁)을 얼마나 잘 골라내는지 점수(0~1)"),
             ("평균 오차", "예측과 실제 차이의 평균(dB), 낮을수록 좋음"), ("구성 A~D", "판단 모델에 예측 없음 / 10초 뒤 신호 / 핑퐁 확률 / 둘 다를 넣은 것"),
             ("Double DQN · PPO · SAC", "판단 모델(강화학습) 세 종류. 점수 추정 / 확률 직접 학습 / 둘을 섞고 탐험 보너스"),
             ("회차 · 반복", "데이터 5묶음을 돌아가며 시험하는 것 / 같은 설정을 시작값만 바꿔 다시 학습하는 것")]
    body = '<div class="tbl"><table><tr><th>용어</th><th>뜻</th></tr>' + "".join(f"<tr><td><b>{esc(a)}</b></td><td>{esc(b)}</td></tr>" for a, b in terms) + "</table></div>"
    P.append(card("14", "용어", "", body))

    toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in (("s01", "1 요약"), ("s01b", "1-1 숫자 읽는 법"), ("s02", "2 방법"), ("s03", "3 보정 점검"), ("s4a", "4 1단계"), ("s5", "5 2단계"),
                                                          ("s06", "6 비교 대상"), ("s07", "7 주 실험"), ("s08", "8 숫자의 정의"), ("s09", "9 판단 장면"),
                                                          ("s10", "10 모든 조합"), ("s11", "11 보조 실험"), ("s12", "12 이동수단별"), ("s13", "13 한계"), ("s14", "14 용어")))
    stamp = time.strftime("%Y-%m-%d %H:%M")
    return f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>3차 연구 결과</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{CSS}</style></head><body><div class="wrap">
<a class="back" href="index.html">← 결과 모아보기</a> · <a class="back" href="research_v3_architecture.html">3차 연구 구조도</a>
<div class="eyebrow">핸드오버 AI 연구 · 3차 결과 · {stamp} 기준</div>
<h1>3차 연구 결과</h1>
<p class="dek">이웃 값 +3 dB 보정 후 1·2·3단계를 다시 돌린 결과. 각 절 맨 위 회색 칸이 결론이고, 그 아래가 근거.</p>
<nav class="toc">{toc}</nav>
{"".join(P)}
<footer>결과 파일: analysis_output/research_v3/ · 코드: analysis/research_v3/ · 이전: <a href="research_v2_results.html">2차 결과</a></footer>
</div></body></html>'''


def main():
    t0 = time.time()
    D = collect()
    OUTP.write_text(build(D), encoding="utf-8")
    print(f"-> {OUTP}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

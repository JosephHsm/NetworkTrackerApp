"""2차 연구 결과 보고서 (쉬운 말) → viz_build/research_v2_results.html

python -B analysis/research_v2/summarize.py && python -B analysis/research_v2/build_report.py
읽는 것: stage0/stage0.json, pred/stage{1,2}_summary.json, summary.json
"""
from __future__ import annotations

import html
import json
import math
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

DST = C.ROOT / "viz_build" / "research_v2_results.html"

NAME1 = {"rule": "자동 위험 규칙", "logistic": "Logistic", "xgb": "XGBoost", "lgbm": "LightGBM", "gru": "GRU"}
NAME2 = {"persist": "현재값 유지", "trend": "자동 감쇠 추세", "lgbm": "LightGBM", "gru": "GRU", "lstm": "LSTM"}
NAMEP = {"dqn": "Double DQN", "ppo": "PPO"}
NAMEB = {"network": "실제 망", "a3": "고정 A3 (3 dB)", "rule": "자동 최적 규칙", "tableq": "표 Q-learning"}
CFG = {"A": "A 현재만", "B": "B +신호", "C": "C +위험", "D": "D +둘 다", "E": "E 직접 읽기"}


def J(p):
    p = C.OUT / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def e(s):
    return html.escape(str(s))


def pct(x, sign=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.0%}" if sign else f"{x:.0%}"


def num(x, d=2, sign=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ok(b):
    return '<span class="ok">✔ 통과</span>' if b else '<span class="no">✘ 미달</span>'


# ── 작은 SVG 차트 ──────────────────────────────────────────────────────────

def hbar(rows, vmax, fmt, ref=None, ref_label="", unit="", best_low=False, width=640):
    """rows: [(라벨, 값, 강조여부, 툴팁)] — 가로 막대. 값 라벨은 막대 끝에."""
    lab_w, pad, bh, gap = 150, 70, 22, 10
    top = 26 if ref is not None else 8
    h = len(rows) * (bh + gap) + 26 + top
    plot = width - lab_w - pad
    out = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = lab_w + plot * t
        out.append(f'<line x1="{x:.1f}" y1="{top - 2}" x2="{x:.1f}" y2="{h - 22}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{h - 6}" class="axis" text-anchor="middle">{fmt(vmax * t)}</text>')
    for n, (lab, v, hi, tip) in enumerate(rows):
        y = top + n * (bh + gap)
        w = max(plot * v / vmax, 2) if vmax else 2
        out.append(f'<g class="hov" data-tip="{e(tip)}"><rect x="0" y="{y - 4}" width="{width}" height="{bh + 8}" fill="transparent"/>'
                   f'<text x="{lab_w - 10}" y="{y + bh / 2 + 4}" class="lab" text-anchor="end">{e(lab)}</text>'
                   f'<path d="M{lab_w},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{bh - 8} a4,4 0 0 1 -4,4 h-{w - 4:.1f} z" '
                   f'class="{"bar hi" if hi else "bar"}"/>'
                   f'<text x="{lab_w + w + 6:.1f}" y="{y + bh / 2 + 4}" class="val">{e(fmt(v))}{unit}</text></g>')
    if ref is not None:
        x = lab_w + plot * ref / vmax
        out.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{h - 22}" class="ref"/>'
                   f'<text x="{x:.1f}" y="12" class="axis" text-anchor="middle">{e(ref_label)}</text>')
    out.append("</svg>")
    return "".join(out)


def scatter(points, width=720, height=420):
    """points: [dict(x=RSRP 손실, y=HO 감소, kind, label, tip)]. 목표 영역(x≤1, y≥0.3) 음영."""
    L, R, T, B = 56, 20, 16, 46
    xs = [p["x"] for p in points] + [0, 1.2]
    ys = [p["y"] for p in points] + [0, 0.35]
    x0, x1 = min(xs) - 0.1, max(xs) + 0.1
    y0, y1 = min(min(ys) - 0.03, 0), max(ys) + 0.04
    sx = lambda v: L + (v - x0) / (x1 - x0) * (width - L - R)
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (height - T - B)
    o = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    o.append(f'<rect x="{sx(x0):.1f}" y="{sy(y1):.1f}" width="{sx(1.0) - sx(x0):.1f}" height="{sy(0.30) - sy(y1):.1f}" class="goal"/>'
             f'<text x="{sx(x0) + 8:.1f}" y="{sy(y1) + 16:.1f}" class="goal-t">목표 영역: 신호 손실 1 dB 이내 · HO 30% 이상 감소</text>')
    step = 0.5 if x1 - x0 > 2 else 0.25
    v = math.ceil(x0 / step) * step
    while v <= x1:
        o.append(f'<line x1="{sx(v):.1f}" y1="{T}" x2="{sx(v):.1f}" y2="{height - B}" class="grid"/>'
                 f'<text x="{sx(v):.1f}" y="{height - B + 16}" class="axis" text-anchor="middle">{v:+.2f}</text>')
        v += step
    v = math.ceil(y0 / 0.1) * 0.1
    while v <= y1 + 1e-9:
        o.append(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{width - R}" y2="{sy(v):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" class="axis" text-anchor="end">{v:.0%}</text>')
        v += 0.1
    o.append(f'<text x="{(L + width - R) / 2:.0f}" y="{height - 8}" class="axis" text-anchor="middle">평균 RSRP 손실 (dB, 실제 망 대비 · 오른쪽일수록 신호를 더 잃음)</text>'
             f'<text x="14" y="{(T + height - B) / 2:.0f}" class="axis" text-anchor="middle" transform="rotate(-90 14 {(T + height - B) / 2:.0f})">HO 감소율 (위일수록 좋음)</text>')
    order = {"grid-ppo": 0, "grid-dqn": 1, "base": 2}
    for p in sorted(points, key=lambda p: order.get(p["kind"], 3)):
        cx, cy = sx(p["x"]), sy(p["y"])
        if p["kind"] == "base":
            o.append(f'<g class="hov" data-tip="{e(p["tip"])}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="12" fill="transparent"/>'
                     f'<rect x="{cx - 6:.1f}" y="{cy - 6:.1f}" width="12" height="12" class="pt-base"/>'
                     f'<text x="{cx + 10:.1f}" y="{cy + (22 if p["label"] == "표 Q-learning" else -8):.1f}" class="lab">{e(p["label"])}</text></g>')
        else:
            cls = "pt-dqn" if p["kind"] == "grid-dqn" else "pt-ppo"
            o.append(f'<g class="hov" data-tip="{e(p["tip"])}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="10" fill="transparent"/>'
                     f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" class="{cls}"/></g>')
    o.append("</svg>")
    return "".join(o)


def heat(grid, pol, metric, fmt, lo, hi, rows_order, cols_order):
    """D 구성: 행=위험 모델, 열=신호 모델. 한 가지 색(파랑) 밝기 = 값."""
    cw, ch, lw, th = 104, 40, 130, 30
    W = lw + cw * len(cols_order) + 4
    H = th + ch * len(rows_order) + 6
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img">']
    for j, c in enumerate(cols_order):
        o.append(f'<text x="{lw + cw * j + cw / 2:.0f}" y="18" class="lab" text-anchor="middle">{e(NAME2[c])}</text>')
    ramp = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab"]
    for i, r in enumerate(rows_order):
        o.append(f'<text x="{lw - 10}" y="{th + ch * i + ch / 2 + 5:.0f}" class="lab" text-anchor="end">{e(NAME1[r])}</text>')
        for j, c in enumerate(cols_order):
            v = grid.get(f"{pol}|D|{r}|{c}")
            x, y = lw + cw * j, th + ch * i
            if not v:
                o.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="4" class="cell-na"/>')
                continue
            val = v[metric]
            t = 0 if hi == lo else min(max((val - lo) / (hi - lo), 0), 1)
            col = ramp[int(round(t * (len(ramp) - 1)))]
            ink = "#fff" if t > 0.55 else "#0b0b0b"
            tip = (f"{NAMEP[pol]} · 위험 {NAME1[r]} + 신호 {NAME2[c]}\n효용 {pct(v['util'])} · HO {pct(v['ho_red'])} · 핑퐁 {pct(v['pp_red'])}"
                   f"\n약전계 {num(v['weak_delta_pp'])}%p · RSRP 손실 {num(v['rsrp_loss'])} dB")
            o.append(f'<g class="hov" data-tip="{e(tip)}"><rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="4" fill="{col}"/>'
                     f'<text x="{x + cw / 2:.0f}" y="{y + ch / 2 + 5:.0f}" text-anchor="middle" class="cellv" fill="{ink}">{e(fmt(val))}</text></g>')
    o.append("</svg>")
    return "".join(o)


# ── 본문 ─────────────────────────────────────────────────────────────────

def build():
    s0 = J("stage0/stage0.json")
    p1 = J("pred/stage1_summary.json")
    p2 = J("pred/stage2_summary.json")
    S = J("summary.json") or {}
    base = S.get("baselines", {})
    grid = S.get("grid", {})
    today = date.today().isoformat()
    n_grid = sum(v["n_runs"] for v in grid.values())

    # 핵심 숫자
    def b(name, sp="S1"):
        return base.get(f"{name}|{sp}")
    feas = {k: v for k, v in grid.items() if v["verdict"]["weak"] and v["verdict"]["loss"]}          # 엄격(구간 상한)
    pfeas = {k: v for k, v in grid.items() if v["weak_delta_pp"] <= 0.2 and v["rsrp_loss"] <= 1.0}   # 평균값 기준
    best_key = S.get("grid_best")
    best = grid.get(best_key) if best_key else None
    all4 = [k for k, v in grid.items() if v["verdict"]["all"]]
    rule = b("rule")

    def cfg_mean(pol, c, m="util"):
        xs = [v[m] for k, v in grid.items() if k.startswith(f"{pol}|{c}|")]
        return sum(xs) / len(xs) if xs else float("nan")

    def label(k):
        pol, cfg, r, s = k.split("|")
        return f"{NAMEP[pol]} · {CFG[cfg]}" + (f" · 위험 {NAME1[r]}" if r != "None" else "") + (f" · 신호 {NAME2[s]}" if s != "None" else "")
    top_util = max(grid.items(), key=lambda kv: kv[1]["util"]) if grid else None
    gv = S.get("grid_variance", {}).get("util", {})

    P = []
    P.append(f"""
<a class="back" href="index.html">← 결과 모아보기</a>
<div class="eyebrow">핸드오버 AI 연구 · 2차 · 첫 실행 결과 · {today}</div>
<h1>2차 연구 첫 결과: 무엇을 알아냈나</h1>
<p class="dek">설계도(<a href="research_architecture.html">연구 구조도 3판</a>)대로 0단계 점검부터 전체 조합 탐색까지 처음으로 끝까지 돌렸다.
이 페이지는 그 결과를 처음 읽는 사람도 알 수 있게 쉬운 말로 정리한 것이다. 모든 숫자는 <b>학습에 쓰지 않은 평가 세션</b>에서 잰 값이고,
"실제 망"(측정 당시 기지국이 실제로 한 판단)과 비교한 것이다.</p>
<nav class="toc"><a href="#tldr">한눈에</a><a href="#s0">0단계 점검</a><a href="#bias">중요 발견</a><a href="#s1">1단계 위험</a><a href="#s2">2단계 신호</a>
<a href="#base">기준선</a><a href="#grid">전체 조합</a><a href="#heat">조합 지도</a><a href="#why">무엇이 결과를 바꾸나</a><a href="#mean">의미</a><a href="#who">모델이 찾는 것</a><a href="#free">3 dB 풀기</a><a href="#next">다음 할 일</a><a href="#how">실험 방법</a></nav>
""")

    # 한눈에
    tiles = []
    tiles.append(("4가지 성공 기준을 모두 넘은 조합", f"{len(all4)} / {len(grid)}", "약전계 기준(95% 구간 위쪽 끝 ≤ +0.2%p)에서 전부 걸림"))
    if best:
        tiles.append(("평균값으로 허용치를 지킨 것 중 최고", label(best_key),
                      f"HO {pct(best['ho_red'])} · 핑퐁 {pct(best['pp_red'])} · 약전계 {num(best['weak_delta_pp'])}%p · 손실 {num(best['rsrp_loss'])} dB"))
    if top_util:
        k, v = top_util
        tiles.append(("허용치 무시하고 HO를 가장 많이 줄인 쪽", label(k),
                      f"HO {pct(v['ho_red'])} · 핑퐁 {pct(v['pp_red'])} · 대신 약전계 {num(v['weak_delta_pp'])}%p · 손실 {num(v['rsrp_loss'])} dB"))
    tiles.append(("돌린 정책 학습", f"{n_grid}회", "72구성 × 5분할 × 시드 2 (+ 기준선 35회) · 43분"))
    P.append('<div class="card" id="tldr"><div class="num">한눈에</div><h2>결과 요약</h2><div class="tiles">' +
             "".join(f'<div class="tile2"><div class="k">{e(k)}</div><div class="v">{e(v)}</div><div class="s">{e(s)}</div></div>' for k, v, s in tiles) +
             "</div>")
    P.append(f"""<ul class="big">
<li><b>핑퐁은 거의 다 없앨 수 있다.</b> 강화학습 정책 대부분이 핑퐁을 90% 넘게 줄였다(목표 80%). HO도 30% 안팎 줄었다(목표 30%).</li>
<li><b>진짜 벽은 "약한 신호 시간이 늘지 않게"다.</b> 이동을 줄이면 약전계(−105 dBm 이하) 시간이 조금씩 는다. 72개 조합 모두 이 기준을 엄격하게(95% 구간 위쪽 끝으로) 보면 통과하지 못했다. 평균값으로만 보면 {len(pfeas)}개가 허용치 안이다.</li>
<li><b>미래 예측(1·2단계)을 넣어도 평균적으로 나아지지 않았다.</b> Double DQN 기준 예측 없음(A) 효용 {pct(cfg_mean('dqn', 'A'))}, 둘 다 넣음(D) 평균 {pct(cfg_mean('dqn', 'D'))}. 결과 차이를 가장 많이 만든 건 예측기가 아니라 <b>정책 종류</b>(차이의 {gv.get('policy', 0):.0%})였다.</li>
<li><b>측정 자체에 큰 함정이 있었다.</b> 폰이 이웃 셀 신호를 서빙 셀보다 4~6 dB 낮게 보고한다(<a href="#bias">중요 발견</a>). 그래서 지금의 "약전계 증가"는 실제보다 부풀려졌을 수 있다. 이번 결과로 "AI가 실패했다"고 결론 내리기는 이르다.</li>
</ul></div>""")

    # 0단계
    c1, c3, c4, c6 = s0["c1"], s0["c3"], s0["c4"], s0["c6"]
    P.append(f"""<div class="card" id="s0"><div class="num">01 · 0단계</div><h2>재생 환경 점검: 시뮬레이터를 믿어도 되나</h2>
<p>모든 실험은 측정 로그를 다시 틀어 "이때 다르게 판단했다면?"을 계산하는 재생 환경 위에서 돈다. 그래서 먼저 이 환경이 제대로 도는지 7가지를 점검했다.</p>
<div class="tbl"><table><tr><th>점검</th><th>무엇을 봤나</th><th>결과</th><th class="c">판정</th></tr>
<tr><td>① 원본 재현</td><td>실제 망 행동을 그대로 넣으면 원래 HO·핑퐁 수가 나오나</td><td>HO {c1['total']['env_ho']}/{c1['total']['key_ho']}건, 핑퐁 {c1['total']['env_pp']}/{c1['total']['key_pp']}건 (31세션 전부 일치)</td><td class="c">{ok(s0['pass']['c1'])}</td></tr>
<tr><td>② 기존 코드와 일치</td><td>고정 A3 규칙 결과가 예전 <code>ho_review</code>와 같은가</td><td>HO {s0['c2']['total']['ho']} · 핑퐁 {s0['c2']['total']['pp']} · 강제 {s0['c2']['total']['forced']} 모두 일치</td><td class="c">{ok(s0['pass']['c2'])}</td></tr>
<tr><td>③ 이웃 vs 서빙 측정</td><td>HO 직전 "이웃으로 본" 목표 셀 RSRP − 직후 "서빙으로 본" RSRP</td><td>중앙값 {c3['nbr_minus_serv']['p50']} dB (이웃 값이 낮음) → G2 보정값 {c3['g2_offset']} dB</td><td class="c"><span class="warn">⚠ 아래 발견</span></td></tr>
<tr><td>④ 보류 가시율</td><td>옮긴 뒤에도 원래 셀이 이웃 목록에 보이는 비율</td><td>30초 안 {c4['visibility_after_ho']['within_30s']:.0%}, 60초 안 {c4['visibility_after_ho']['within_60s']:.0%}</td><td class="c"><span class="warn">⚠ 절반 수준</span></td></tr>
<tr><td>⑤ 누수 점검</td><td>판단 시점 뒤의 데이터를 지워도 입력이 똑같나</td><td>{s0['c5']['tested']}건 무작위 검사 전부 같음</td><td class="c">{ok(s0['pass']['c5'])}</td></tr>
<tr><td>⑥ SINR 추정기</td><td>HO 직전 추정 SINR vs 직후 실측 SINR 오차</td><td>LightGBM {c6['models']['lgbm']['handover_mae']:.1f} dB · 선형식 {c6['models']['linear']['handover_mae']:.1f} dB</td><td class="c">{ok(s0['pass']['c6'])}</td></tr>
<tr><td>⑦ 주파수 간 보정</td><td>대역 쌍별 이웃→서빙 차이</td><td>목표 셀이 직전에 보인 주파수 간 HO {s0['c7']['n_inter']}건뿐 → 대역 쌍마다 5건 이하</td><td class="c"><span class="warn">⚠ 표본 부족</span></td></tr>
</table></div>
<p class="small">SINR 추정 오차 약 5 dB는 작지 않다. 그래서 SINR 관련 숫자는 이 페이지에서 참고용으로만 쓴다. 주파수 간 이동(S2)은 표본이 너무 적어 이번 실행에서는 결론을 내지 않는다.</p></div>""")

    # 중요 발견
    nb = s0["neighbor_bias"]
    ov = s0["stage1_overlap"]
    P.append(f"""<div class="card" id="bias"><div class="num">02 · 중요 발견</div><h2>폰은 이웃 셀 신호를 실제보다 낮게 보고한다</h2>
<div class="callout"><b>한 줄로:</b> 같은 셀이라도 "이웃"으로 잴 때가 "서빙"으로 잴 때보다 4~6 dB 낮게 찍힌다. 그리고 이웃 값은 자주 갱신되지 않고 멈춰 있다.</div>
<div class="tiles">
<div class="tile2"><div class="k">원래 셀: 서빙 → 이웃으로 바뀌는 순간</div><div class="v">{nb['source_nbr_after_minus_serv_before']['p50']:+.0f} dB</div><div class="s">중앙값 (n={nb['source_nbr_after_minus_serv_before']['n']}) · 셀은 그대로인데 값만 뚝 떨어짐</div></div>
<div class="tile2"><div class="k">목표 셀: HO 직전 두 행 사이 변화</div><div class="v">{nb['target_nbr_change_last_two_rows']['zero_share']:.0%}</div><div class="s">가 정확히 0 dB · 이웃 값이 멈춰 있음(동결)</div></div>
<div class="tile2"><div class="k">실제 HO 직전, 목표 셀이 3 dB 이상 셌던 비율</div><div class="v">{nb['target_margin_before_ho']['ge3_share']:.0%}</div><div class="s">중앙값으로는 오히려 {abs(nb['target_margin_before_ho']['p50']):.0f} dB 약하게 보임</div></div>
</div>
<h3>이게 왜 중요한가</h3>
<ul>
<li><b>보류 결과가 불리하게 나온다.</b> 정책이 이동을 보류하면 원래 셀 신호를 이웃 목록에서 읽는다(가정 G1). 그런데 이웃 값이 4~6 dB 낮게 찍히니, 보류하면 신호가 실제보다 나빠진 것처럼 계산된다. 즉 <b>지금 결과의 "신호 손실"과 "약전계 증가"는 실제보다 부풀려졌을 가능성이 크다.</b></li>
<li><b>"3 dB 기준"이 사실상 7~9 dB 기준이 된다.</b> 실제 망은 폰 눈에 목표 셀이 아직 약해 보일 때 이미 옮긴다. 그래서 "이웃이 3 dB 이상 세지면 후보"라는 규칙은 실제 망보다 훨씬 늦게 반응한다.</li>
<li><b>1단계가 배운 상황과 정책이 묻는 상황이 다르다.</b> 1단계는 "실제 망이 옮긴 순간"으로 배우는데, 그 순간이 A3 후보 시점이었던 경우는 {ov['candidate_share']:.1%}뿐이다. 그래서 1단계 성능이 정책 개선으로 잘 이어지지 않을 수 있다.</li>
</ul>
<p class="small">처음 설계한 G2(보수) 규칙은 "이웃 값이 높게 나오면 깎는다"였는데, 실제로는 반대 방향이라 보정값이 0이 됐다. 다음 단계에서 "이웃 값에 +4 dB 정도를 더하는" 보정 가정을 추가해 결과가 얼마나 바뀌는지 보는 것을 제안한다.</p></div>""")

    # 1단계
    m1 = p1["models"]
    rows = sorted(((NAME1[n], v["pooled"].get("pr_auc", 0), n == max(m1, key=lambda x: m1[x]["pooled"].get("pr_auc", 0)),
                    f"{NAME1[n]}\nPR-AUC {v['pooled'].get('pr_auc', 0):.3f} · ROC-AUC {v['pooled'].get('roc_auc', 0):.3f}\nBrier {v['pooled']['brier']:.3f}\n묶음별 {', '.join(f'{x:.2f}' for x in v['pr_auc_folds'])}")
                   for n, v in m1.items()), key=lambda r: -r[1])
    base_rate = ov["pp_rate"]
    P.append(f"""<div class="card" id="s1"><div class="num">03 · 1단계</div><h2>핑퐁이 될 이동을 미리 알 수 있나</h2>
<p>실제 망이 셀을 옮긴 {ov['n_events']}건마다 "30초 안에 원래 셀로 돌아왔나"를 맞히게 했다. 돌아온 비율은 {base_rate:.0%}다.
점수는 <b>PR-AUC</b>(핑퐁이라고 짚은 것 중 진짜 비율과 진짜 핑퐁 중 잡아낸 비율을 함께 보는 점수)로 본다. 아무것도 모르고 찍으면 {base_rate:.2f}이 나온다.</p>
{hbar([(a, v, h, t) for a, v, h, t in rows], 0.6, lambda x: f"{x:.2f}", ref=base_rate, ref_label=f"찍기 수준 {base_rate:.2f}")}
<ul><li><b>가장 단순한 Logistic이 1등</b>이었다. 복잡한 트리(XGBoost·LightGBM)나 GRU가 이기지 못했다. 데이터가 2천 건 정도라 복잡한 모델의 이점이 없다.</li>
<li>찍기 수준({base_rate:.2f})의 약 2배라서 <b>정보는 분명히 있지만, 핑퐁을 확실하게 짚을 수준은 아니다</b>. 핑퐁의 80%를 잡으려면 정상 이동도 꽤 많이 막아야 한다.</li>
<li>자동 위험 규칙("최근 떠난 셀로 돌아가나" + 문턱)도 0.35로 학습 모델과 크게 차이 나지 않는다.</li></ul></div>""")

    # 2단계
    m2 = p2["models"]
    rows = sorted(((NAME2[n], v["horizons"]["10"], n == min(m2, key=lambda x: m2[x]["horizons"]["10"]),
                    f"{NAME2[n]}\n10초 뒤 오차 {v['horizons']['10']:.2f} dB\n5초 {v['horizons']['5']:.2f} · 15초 {v['horizons']['15']:.2f}\n현재값 대비 {v['improve_vs_persist']:+.1%}\n3 dB 이상 하락 적중 {v['drop3_recall']:.0%}")
                   for n, v in m2.items()), key=lambda r: r[1])
    tr = m2.get("trend", {}).get("auto_params", [{}])[0] or {}
    P.append(f"""<div class="card" id="s2"><div class="num">04 · 2단계</div><h2>10초 뒤 신호를 미리 알 수 있나</h2>
<p>지금 셀의 RSRP가 10초 뒤 몇 dB 변할지 맞히게 했다. 점수는 평균 오차(MAE, 낮을수록 좋음)다.</p>
{hbar(rows, 7.0, lambda x: f"{x:.2f}", unit=" dB")}
<div class="tbl"><table><tr><th>모델</th><th class="c">5초 뒤</th><th class="c">10초 뒤</th><th class="c">15초 뒤</th><th class="c">현재값 대비</th><th class="c">3 dB 이상 하락 적중</th></tr>
{''.join(f"<tr><td><b>{NAME2[n]}</b></td><td class='c'>{v['horizons']['5']:.2f}</td><td class='c'>{v['horizons']['10']:.2f}</td><td class='c'>{v['horizons']['15']:.2f}</td><td class='c'>{v['improve_vs_persist']:+.1%}</td><td class='c'>{v['drop3_recall']:.0%}</td></tr>" for n, v in m2.items())}
</table></div>
<ul><li><b>학습 모델 3개(LightGBM·GRU·LSTM)가 거의 똑같이</b> "그대로 유지"보다 오차를 약 9% 줄였다. 어떤 모델이냐보다 학습을 하느냐가 중요했다.</li>
<li>큰 하락(3 dB 이상)은 약 45%를 미리 맞혔다. 절반 가까이는 놓친다.</li>
<li><b>자동 감쇠 추세는 "추세를 믿지 마라"는 답을 찾았다.</b> 자동 탐색이 고른 감쇠 k가 거의 0이다(차량 {tr.get('car', {}).get('k', 0):.5f}). 즉 최근 기울기를 연장하면 오히려 틀린다. 신호가 출렁이기만 하고 방향성이 없다는 뜻이다.</li></ul></div>""")

    # 기준선
    def brow(name, v, sp="S1"):
        c = v["ci95"]
        vd = v["verdict"]
        return (f"<tr><td><b>{e(name)}</b></td><td class='c'>{pct(v['ho_red'])}<span class='ci'>[{pct(c['ho_red'][0])}, {pct(c['ho_red'][1])}]</span></td>"
                f"<td class='c'>{pct(v['pp_red'])}</td><td class='c'>{num(v['weak_delta_pp'])}<span class='ci'>[{num(c['weak_delta_pp'][0])}, {num(c['weak_delta_pp'][1])}]</span></td>"
                f"<td class='c'>{num(v['rsrp_loss'])}</td><td class='c'>{'✔' if vd['weak'] else '✘'}{'✔' if vd['loss'] else '✘'}{'✔' if vd['ho'] else '✘'}{'✔' if vd['pp'] else '✘'}</td></tr>")
    hdr = ("<tr><th>방법</th><th class='c'>HO 감소 <span class='ci'>[95%]</span></th><th class='c'>핑퐁 감소</th><th class='c'>약전계 변화 %p <span class='ci'>[95%]</span></th>"
           "<th class='c'>RSRP 손실 dB</th><th class='c'>기준 ①②③④</th></tr>")
    trs = "".join(brow(NAMEB[n], b(n)) for n in ("network", "a3", "rule", "tableq") if b(n))
    P.append(f"""<div class="card" id="base"><div class="num">05 · 기준선</div><h2>AI가 이겨야 할 상대들</h2>
<p>자동 최적 규칙과 표 Q-learning은 사람이 숫자를 고르지 않고 자동 탐색(Optuna, 200회)이 학습 세션에서 최적값을 찾았다(구조도 5-1절).
기준 ①~④는 순서대로 <b>약전계 증가 없음</b>(95% 구간 위쪽 끝 ≤ +0.2%p) · <b>신호 손실 1 dB 이내</b> · <b>HO 30% 이상 감소</b> · <b>핑퐁 80% 이상 감소</b>다.</p>
<div class="tbl"><table>{hdr}{trs}</table></div>
<ul><li><b>고정 A3</b>는 신호는 지키지만 HO를 9%밖에 못 줄인다.</li>
<li><b>자동 최적 규칙은 학습 세션에서는 허용치를 지켰는데 평가 세션에서는 넘었다.</b> 이동수단별로 파라미터 13개를 맞추다 보니 학습 데이터에 과하게 맞춰진(과적합) 것이다. "규칙이니까 안전하다"는 생각이 틀릴 수 있다는 결과다.</li>
<li><b>표 Q-learning</b>은 HO {pct(b('tableq')['ho_red'])} · 핑퐁 {pct(b('tableq')['pp_red'])}로 꽤 강하다. 신경망 정책이 "꼭 필요했다"고 말하려면 이걸 확실히 이겨야 한다.</li></ul></div>""" if base else "")

    # 전체 조합: 산점도
    if grid:
        pts = []
        for k, v in grid.items():
            pol, cfg, r, s = k.split("|")
            name = CFG[cfg] + (f" · 위험 {NAME1[r]}" if r != "None" else "") + (f" · 신호 {NAME2[s]}" if s != "None" else "")
            tip = (f"{NAMEP[pol]} · {name}\nHO {pct(v['ho_red'])} · 핑퐁 {pct(v['pp_red'])}\n약전계 {num(v['weak_delta_pp'])}%p · RSRP 손실 {num(v['rsrp_loss'])} dB"
                   f"\n4기준 {'모두 통과' if v['verdict']['all'] else '미달'}")
            pts.append(dict(x=v["rsrp_loss"], y=v["ho_red"], kind=f"grid-{pol}", tip=tip))
        for n in ("network", "a3", "rule", "tableq"):
            v = b(n)
            if v:
                pts.append(dict(x=v["rsrp_loss"], y=v["ho_red"], kind="base", label=NAMEB[n],
                                tip=f"{NAMEB[n]} (기준선)\nHO {pct(v['ho_red'])} · 핑퐁 {pct(v['pp_red'])}\n약전계 {num(v['weak_delta_pp'])}%p · 손실 {num(v['rsrp_loss'])} dB"))
        top = sorted(grid.items(), key=lambda kv: (-(kv[0] in pfeas), -kv[1]["util"]))[:12]
        rows_html = ""
        for k, v in top:
            pol, cfg, r, s = k.split("|")
            nm = f"{NAMEP[pol]} · {CFG[cfg]}" + (f" · {NAME1[r]}" if r != "None" else "") + (f" · {NAME2[s]}" if s != "None" else "")
            rows_html += brow(nm, v)
        P.append(f"""<div class="card" id="grid"><div class="num">06 · 전체 조합</div><h2>72가지 조합을 다 돌려 봤다</h2>
<p>위험 모델 5 × 신호 모델 5 × 켜고 끄기(A·B·C·D) × 정책 2 = 72구성을, 5분할 × 시드 2로 {n_grid}번 학습했다. 점 하나가 한 구성이다(시드·분할 합산).
마우스를 올리면 자세한 값이 나온다.</p>
<div class="legend"><span><i class="sw dqn"></i>Double DQN</span><span><i class="sw ppo"></i>PPO</span><span><i class="sw base"></i>기준선</span><span><i class="sw goal"></i>목표 영역</span></div>
{scatter(pts)}
<ul><li><b>점들이 오른쪽 위로 비스듬한 띠를 이룬다.</b> HO를 많이 줄인 구성일수록 신호를 더 잃는다. 공짜 점심은 없다.</li>
<li><b>초록 목표 영역 안에 들어온 점도 있지만</b>, 이 그림에 없는 세 번째 기준(약전계 시간 증가 없음)에서 걸린다.</li>
<li><b>Double DQN(파랑)은 위쪽·오른쪽, PPO(주황)는 아래쪽·왼쪽</b>에 몰린다. DQN은 HO를 더 줄이고 신호를 더 잃고, PPO는 덜 줄이고 신호를 더 지킨다.</li>
<li>평균값으로 허용치(약전계 +0.2%p·손실 1 dB)를 지킨 구성은 <b>{len(pfeas)}개 / {len(grid)}개</b>(대부분 PPO). 약전계를 95% 구간 위쪽 끝으로 엄격하게 보면 <b>{len(feas)}개</b>, 네 기준을 모두 넘은 구성도 <b>{len(all4)}개</b>다.</li>
<li>예측 없이 가장 단순한 <b>PPO · A 현재만</b>이 HO {pct(grid.get('ppo|A|None|None', {}).get('ho_red'))} · 약전계 {num(grid.get('ppo|A|None|None', {}).get('weak_delta_pp'))}%p · 손실 {num(grid.get('ppo|A|None|None', {}).get('rsrp_loss'))} dB로, 허용치 안에서 꽤 좋은 절충을 보였다.</li></ul>
<h3>평균값으로 허용치를 지킨 구성 우선, 효용 순 상위 12</h3>
<p class="small">효용 = HO 1점 + 핑퐁 4점으로 센 벌점이 실제 망보다 몇 % 줄었나. 대괄호는 평가 세션을 다시 뽑아 잰 95% 구간. 앞의 {min(len(pfeas), 12)}개가 평균값 기준 허용치(약전계 +0.2%p·손실 1 dB) 안이다.</p>
<div class="tbl"><table>{hdr}{rows_html}</table></div></div>""")

        # 히트맵
        r1 = ["rule", "logistic", "xgb", "lgbm", "gru"]
        r2 = ["persist", "trend", "lgbm", "gru", "lstm"]
        vals = [v["util"] for k, v in grid.items() if k.split("|")[1] == "D"]
        lo, hi = (min(vals), max(vals)) if vals else (0, 1)
        maps = "".join(f'<div><h3>{NAMEP[pol]}</h3>{heat(grid, pol, "util", lambda x: f"{x:+.0%}", lo, hi, r1, r2)}</div>' for pol in ("dqn", "ppo"))
        abc = ""
        for pol in ("dqn", "ppo"):
            a = grid.get(f"{pol}|A|None|None")
            if a:
                abc += f"<tr><td><b>{NAMEP[pol]}</b></td><td class='c'>{pct(a['util'])}</td>"
                bs = [grid[f"{pol}|B|None|{s}"]["util"] for s in r2 if f"{pol}|B|None|{s}" in grid]
                cs = [grid[f"{pol}|C|{r}|None"]["util"] for r in r1 if f"{pol}|C|{r}|None" in grid]
                ds = [grid[k]["util"] for k in grid if k.startswith(f"{pol}|D|")]
                abc += "".join(f"<td class='c'>{pct(sum(x) / len(x)) if x else '–'}</td>" for x in (bs, cs, ds)) + "</tr>"
        chk = S.get("grid_check_B_persist", {})

        def spread(pol):
            w = sorted(v["seed_spread"]["util"][1] - v["seed_spread"]["util"][0] for k, v in grid.items()
                       if k.startswith(pol + "|") and "seed_spread" in v)
            return w[len(w) // 2] if w else float("nan")
        sp_d, sp_p = spread("dqn"), spread("ppo")
        P.append(f"""<div class="card" id="heat"><div class="num">07 · 조합 지도</div><h2>어떤 예측기끼리 붙이면 좋은가 (D 구성)</h2>
<p>칸 하나 = 위험 모델(세로) × 신호 모델(가로)을 둘 다 넣은 정책의 효용. 진할수록 좋다. 같은 색 범위({pct(lo)} ~ {pct(hi)})를 두 정책에 함께 썼다.</p>
<div class="maps">{maps}</div>
<h3>켜고 끄기 평균 (효용)</h3>
<div class="tbl"><table><tr><th>정책</th><th class="c">A 현재만</th><th class="c">B +신호 (5개 평균)</th><th class="c">C +위험 (5개 평균)</th><th class="c">D +둘 다 (25개 평균)</th></tr>{abc}</table></div>
<p class="small">검산: "B + 현재값 유지"는 정책이 받는 신호 예측이 항상 0이라 A와 같아야 한다. 결과 차이 {', '.join(f"{NAMEP[p]} {v['diff'] * 100:+.1f}%p" for p, v in chk.items()) or '–'}.
같은 구성에서 시드 2개 사이 효용 차이의 중앙값이 Double DQN {sp_d * 100:.1f}%p, PPO {sp_p * 100:.1f}%p라서 두 차이 모두 흔들림 범위 안이다.
입력 칸이 하나만 늘어도 신경망 시작값이 달라지기 때문이다. <b>PPO는 시드에 따라 결과가 크게 흔들리므로, PPO의 B·C 평균이 낮은 것도 우연일 수 있다</b>(주 실험의 시드 5개로 다시 확인).</p></div>""")

        # 분산 분해
        gv = S.get("grid_variance", {})
        if gv:
            fac = {"policy": "정책 종류 (DQN/PPO)", "config": "켜고 끄기 (A/B/C/D)", "risk": "위험 모델 종류", "signal": "신호 모델 종류", "seed": "시드 (우연)"}
            u = gv["util"]
            rows = sorted(((fac[f], u[f], False, f"{fac[f]}: 효용 차이의 {u[f]:.0%} 설명") for f in fac), key=lambda r: -r[1])
            mx = rows[0][1]
            rows = [(a, v, v == mx, t) for a, v, _, t in rows]
            rk = S.get("grid_rank_consistency", {})
            rk_txt = " · ".join(f"{NAMEP[k.split('|')[0]]} {k.split('|')[1].replace('stage', '')}단계 {v['spearman']:+.2f}"
                                for k, v in rk.items() if v.get("spearman") is not None and not math.isnan(v["spearman"]))
            P.append(f"""<div class="card" id="why"><div class="num">08 · 원인 나누기</div><h2>결과 차이는 어디서 오나</h2>
<p>72구성의 효용 차이를 다섯 가지 요인으로 나눠, 각 요인이 차이의 몇 %를 설명하는지 쟀다(요인별 평균 차이의 제곱합 비율). 막대가 길수록 결과를 크게 바꾸는 요인이다.</p>
{hbar(rows, max(mx, 0.01) * 1.15, lambda x: f"{x:.0%}")}
<ul><li><b>정책 종류(DQN이냐 PPO냐)가 {u['policy']:.0%}로 가장 크다.</b> 예측을 켜고 끄기({u['config']:.0%}), 위험 모델 종류({u['risk']:.0%}), 신호 모델 종류({u['signal']:.0%})는 시드 우연({u['seed']:.0%})과 비슷하거나 작다. 즉 <b>어떤 예측기를 붙이느냐는 효용에 거의 영향이 없었다.</b></li>
<li>다섯 막대를 더해도 100%가 안 되는 나머지({1 - sum(u[f] for f in fac):.0%})는 요인끼리의 궁합과 분할(세션)마다의 차이다. 세션이 31개뿐이라 이 몫이 크다.</li>
<li>다만 <b>신호 모델 종류는 "신호 손실"의 차이를 {gv.get('rsrp_loss', {}).get('signal', 0):.0%} 설명</b>한다. 신호 예측은 효용을 올리기보다 정책이 절충선 위 어디에 설지(HO를 더 줄이고 신호를 더 잃을지)를 바꾼다.</li>
<li><b>단독 순위가 조합에서도 유지되나</b> (순위 상관, +1이면 완전히 같음): {rk_txt or '–'}. 낮으면 "단독 1등을 대표로 붙이는" 7절 방식이 꼭 최선은 아니라는 뜻이다.</li></ul></div>""")

    # 의미 / 다음
    FREE = free_section(S, s0)
    P.append(f"""<div class="card" id="mean"><div class="num">09 · 의미</div><h2>그래서 무슨 뜻인가</h2>
<div class="qa"><div class="q"><b>Q1. 미리 알 수 있나?</b><span>어느 정도는. 핑퐁 위험은 찍기의 2배, 10초 뒤 신호는 그대로 두기보다 9% 정확. 하지만 확실하게 짚을 수준은 아니다.</span></div>
<div class="q"><b>Q2. 예측이 판단에 도움이 되나?</b><span>이번 첫 실행에서는 뚜렷하지 않다. 켜고 끄기 평균 차이가 작고, 차이 상당 부분이 시드(우연)와 정책 종류에서 온다.</span></div>
<div class="q"><b>Q3. 새 데이터에서도 되나?</b><span>아직 확인 전. 잠가 둘 새 측정 세션이 아직 없다(목표: 차량·지하철·도보 각 2개 이상).</span></div></div>
<ul><li><b>"핑퐁 줄이기"는 거의 풀린 문제</b>이고, <b>"신호를 지키며 이동 줄이기"가 진짜 문제</b>다. 성공 기준 1번(약전계 증가 없음)이 대부분의 구성을 떨어뜨렸다.</li>
<li>그런데 그 약전계·신호 손실 숫자 자체가 <b>이웃 측정 편향 때문에 부풀려졌을 수 있다</b>. 그래서 지금 "AI가 실패했다"고 결론 내리기는 이르다. 재생 가정을 고친 뒤 다시 봐야 한다.</li>
<li>자동 최적 규칙이 평가에서 허용치를 넘은 것처럼, <b>학습 세션에서 잘 맞춘 설정이 새 세션에서 무너질 수 있다</b>. 세션이 31개뿐이라 생기는 한계다.</li></ul></div>
<div class="card" id="who"><div class="num">09-1 · 추가 (11/16)</div><h2>지금 모델이 스스로 찾는 것, 사람이 정해 둔 것</h2>
<p>한 줄로: <b>"언제 옮길지·벌점을 얼마나 셀지"는 모델이 찾고, "언제 물어볼지·무엇이 좋은 결과인지"는 사람이 정해 두었다.</b></p>
<h3>모델·자동 탐색이 찾는 것</h3>
<div class="tbl"><table><tr><th>대상</th><th>찾는 값</th><th>방법</th></tr>
<tr><td><b>정책</b> (DQN·PPO·표 Q)</td><td>후보가 생긴 순간 보류할지 옮길지</td><td>보상으로 학습</td></tr>
<tr><td><b>벌점 크기</b></td><td>약전계·RSRP 손실·SINR 손실 벌점의 세기(λ)</td><td>학습 중 자동 조정(라그랑주)</td></tr>
<tr><td><b>자동 최적 규칙</b></td><td>추가 히스테리시스·TTT·최근 떠난 셀 벌점(이동수단별), RSRQ 하한 사용 여부와 값</td><td>Optuna 200회</td></tr>
<tr><td><b>표 Q</b></td><td>칸 개수·칸 경계·학습률·탐색률</td><td>Optuna</td></tr>
<tr><td><b>자동 위험 규칙 · 자동 감쇠 추세</b></td><td>문턱·가중 / 기울기 창 길이·감쇠 k</td><td>Optuna</td></tr>
<tr><td><b>SINR 추정기 · G2 보정값</b></td><td>RSRP·RSRQ·RSSI→SINR 관계 / 이웃 값 보정 dB</td><td>데이터로 학습·결정</td></tr>
<tr><td><b>대표 예측기 · 최종 체크포인트</b></td><td>어떤 모델·어느 시점을 쓸지</td><td>검증 점수 규칙</td></tr></table></div>
<h3>사람이 정해 둔 것</h3>
<div class="tbl"><table><tr><th>항목</th><th>값</th><th>영향</th></tr>
<tr><td><b>이동 후보 기준</b></td><td>같은 주파수 이웃이 <b>3 dB 이상</b> 셀 때만 정책에 물어봄</td><td><span class="no">가장 큼</span></td></tr>
<tr><td>이동 대상</td><td>같은 주파수 최강 이웃 하나 (2위는 못 고름)</td><td>중간</td></tr>
<tr><td>S2 다른 주파수 후보</td><td>추정 SINR이 3 dB 이상 높은 셀</td><td>중간</td></tr>
<tr><td>보상 비율</td><td>HO −1 · 핑퐁 −4 · 강제 이동 −3</td><td>중간 (민감도 실험 2·8 예정)</td></tr>
<tr><td>허용치</td><td>약전계 +0.2%p · RSRP 1 dB · SINR 1 dB</td><td>성공 판정 자체</td></tr>
<tr><td>정의값·학습 설정</td><td>핑퐁 창 30초 · 약전계 −105 dBm · γ 0.97/초 · 예측 10초 · 후보 목록·신경망 크기·30에폭</td><td>작음</td></tr></table></div>
<div class="callout"><b>가장 큰 제약은 "3 dB 후보 기준"이다.</b> 정책은 이웃이 3 dB 이상 셀 때만 질문을 받는다. 그래서 <b>3 dB보다 일찍 옮기는 판단은 배울 수 없고, 늦추기(보류)만 할 수 있다.</b>
여기에 이웃 측정 편향(4~6 dB 낮게 보고)이 겹쳐 실제로는 7~9 dB 기준처럼 작동한다. 실제 망이 옮긴 순간 중 이 기준에 걸린 비율은 5%뿐이었다.
그래서 이 기준을 풀어 모델이 직접 찾게 한 재실행을 아래에 붙였다.</div></div>
{FREE}<div class="card" id="next"><div class="num">10 · 다음 할 일</div><h2>다음 할 일 (제안)</h2>
<ol class="steps">
<li><b>보류 가정 보정 추가 (G4)</b><span class="when">이웃 값에 +4~6 dB 보정을 더한 가정으로 기준선·대표 조합을 다시 돌린다. 결론이 뒤집히는지가 핵심.</span></li>
<li><b>주 실험 (A·B·C·D × 정책 2 × 시드 5)</b><span class="when">명령: <code>run_policies.py --mode main</code>. 전체 조합보다 시드가 많아 흔들림을 더 정확히 잰다.</span></li>
<li><b>보조 실험 · S2</b><span class="when">대표 교체, G2·G3, 직접 읽기(E), 핑퐁 벌점 2·8 / 다른 주파수 결정(S2, 탐색적).</span></li>
<li><b>새 세션 측정 → 잠금 → 최종 1회 검증</b><span class="when">앱 v1.4로 측정하면 이웃 목록 신선도가 좋아져 편향도 줄어들 수 있다.</span></li>
</ol></div>
<div class="card" id="how"><div class="num">부록</div><h2>실험 방법 요약</h2>
<ul><li><b>데이터:</b> {s0['data']['sessions']}세션 · {s0['data']['rows']:,}행 (차량·지하철·도보·집). 같은 날 측정한 세션은 같은 묶음으로, 5묶음 교차 평가.</li>
<li><b>공정성:</b> 설정 선택은 평가 묶음을 빼고 그 안의 검증 묶음으로만. 정책에 들어가는 예측값은 그 세션을 보지 않은 모델이 낸 값. 모든 정책의 경험 예산(30에폭) 같음.</li>
<li><b>보상:</b> HO −1 · 핑퐁 추가 −4 · 강제 이동 추가 −3. 약전계·신호 손실 벌점 크기는 학습 중 자동 조정(라그랑주). γ=0.97/초.</li>
<li><b>코드:</b> <code>analysis/research_v2/</code> · 결과 원본 <code>analysis_output/research_v2/</code> (summary.json, policy/*.jsonl).</li></ul></div>
<footer>NetworkTrackerApp · 핸드오버 AI 연구 2차 · 첫 실행 결과 · {today} 자동 생성 (build_report.py)</footer>
""")
    return "\n".join(P)


def linechart(series, refs, x0=-15, x1=20, width=720, height=340):
    """series: [(이름, css클래스, [(dB, 이동비율, n)])] — dB별 '옮긴 비율' 곡선. refs: [(dB, 라벨)]"""
    L, R, T, B = 50, 20, 40, 46
    sx = lambda v: L + (v - x0) / (x1 - x0) * (width - L - R)
    sy = lambda v: T + (1 - v) * (height - T - B)
    o = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{width - R}" y2="{sy(v):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" class="axis" text-anchor="end">{v:.0%}</text>')
    for v in range(x0, x1 + 1, 5):
        o.append(f'<text x="{sx(v):.1f}" y="{height - B + 16}" class="axis" text-anchor="middle">{v:+d}</text>')
    o.append(f'<text x="{(L + width - R) / 2:.0f}" y="{height - 8}" class="axis" text-anchor="middle">같은 주파수 최강 이웃 − 지금 셀 (dB, 폰이 보고한 값)</text>')
    for n, (v, lab) in enumerate(refs):
        o.append(f'<line x1="{sx(v):.1f}" y1="{T - 8 - 14 * n}" x2="{sx(v):.1f}" y2="{height - B}" class="ref"/>'
                 f'<text x="{sx(v) + 4:.1f}" y="{T - 10 - 14 * n}" class="axis">{e(lab)}</text>')
    for name, cls, pts in series:
        pts = [(d, m, c) for d, m, c in pts if x0 <= d <= x1 and c >= 15]
        if not pts:
            continue
        path = " ".join(f"{'M' if i == 0 else 'L'}{sx(d):.1f},{sy(m):.1f}" for i, (d, m, c) in enumerate(pts))
        o.append(f'<path d="{path}" class="ln {cls}" fill="none"/>')
        for d, m, c in pts:
            tip = f"{name}\n{d:+d} dB일 때 {m:.0%} 옮김 (결정 {c}건)"
            o.append(f'<g class="hov" data-tip="{e(tip)}"><circle cx="{sx(d):.1f}" cy="{sy(m):.1f}" r="9" fill="transparent"/>'
                     f'<circle cx="{sx(d):.1f}" cy="{sy(m):.1f}" r="3.5" class="dot {cls}"/></g>')
    o.append("</svg>")
    return "".join(o)


def free_section(S, s0):
    F = J("summary_free.json")
    if not F or not F.get("grid"):
        return ('<div class="card" id="free"><div class="num">09-2 · 재실행</div><h2>3 dB 기준까지 모델이 찾게 한 재실행</h2>'
                '<p>실행 중이다. 끝나면 이 자리에 결과가 들어간다.</p></div>')
    g0, g1 = S.get("grid", {}), F["grid"]
    b0, b1 = S.get("baselines", {}), F.get("baselines", {})

    def pf(g):
        return {k: v for k, v in g.items() if v["weak_delta_pp"] <= 0.2 and v["rsrp_loss"] <= 1.0}
    pf0, pf1 = pf(g0), pf(g1)
    all0 = sum(v["verdict"]["all"] for v in g0.values())
    all1 = sum(v["verdict"]["all"] for v in g1.values())

    def lab(k):
        pol, cfg, r, s_ = k.split("|")
        return f"{NAMEP[pol]} · {CFG[cfg]}" + (f" · {NAME1[r]}" if r != "None" else "") + (f" · {NAME2[s_]}" if s_ != "None" else "")
    best1 = max(pf1.items(), key=lambda kv: kv[1]["util"]) if pf1 else max(g1.items(), key=lambda kv: kv[1]["util"])
    best0 = max(pf0.items(), key=lambda kv: kv[1]["util"]) if pf0 else None

    def thr(v):
        m = (v or {}).get("margins") or {}
        return m.get("threshold_db")

    def curve(v):
        m = (v or {}).get("margins") or {}
        return [(c["db"], c["move"], c["n"]) for c in m.get("curve", [])]
    dA, pA = g1.get("dqn|A|None|None"), g1.get("ppo|A|None|None")
    rule1 = b1.get("rule|S1")
    tq1 = b1.get("tableq|S1")
    thr_all = sorted(thr(v) for v in g1.values() if thr(v) is not None)
    thr_med = thr_all[len(thr_all) // 2] if thr_all else None
    net_med = s0["neighbor_bias"]["target_margin_before_ho"]["p50"]

    def t(x):
        return "–" if x is None else f"{x:+d} dB"
    tiles = [
        ("모델이 찾은 '옮기기 시작하는' 기준 (72구성 중앙값)", t(thr_med), f"이전 고정값 +3 dB · 실제 망 HO 직전 중앙값 {net_med:+.0f} dB"),
        ("Double DQN · A / PPO · A가 찾은 기준", f"{t(thr(dA))} / {t(thr(pA))}", "절반 넘게 옮기기 시작하는 이웃 우위"),
        ("자동 최적 규칙이 찾은 기준", t(thr(rule1)), "이동수단별 문턱을 합친 실제 동작 기준"),
        ("4기준 모두 통과", f"{all1} / {len(g1)}", f"3 dB 고정 때 {all0} / {len(g0)} · 평균값 허용치 안 {len(pf1)}개 (전 {len(pf0)}개)"),
    ]
    tiles_html = "".join(f'<div class="tile2"><div class="k">{e(k)}</div><div class="v">{e(v)}</div><div class="s">{e(s_)}</div></div>'
                         for k, v, s_ in tiles)
    series = [("Double DQN · A 현재만", "c1", curve(dA)), ("PPO · A 현재만", "c2", curve(pA)), ("자동 최적 규칙", "c3", curve(rule1))]
    chart = linechart(series, [(3, "이전 고정 기준 +3 dB"), (int(round(net_med)), f"실제 망 HO 직전 중앙값 {net_med:+.0f} dB")])

    def row(name, v0, v1):
        def cell(v, m, f):
            return f(v[m]) if v else "–"
        return (f"<tr><td><b>{e(name)}</b></td>"
                + "".join(f"<td class='c'>{cell(v0, m, f)} → <b>{cell(v1, m, f)}</b></td>"
                          for m, f in (("ho_red", pct), ("pp_red", pct), ("weak_delta_pp", num), ("rsrp_loss", num), ("util", pct)))
                + "</tr>")
    rows = [("자동 최적 규칙", b0.get("rule|S1"), rule1), ("표 Q-learning", b0.get("tableq|S1"), tq1),
            ("Double DQN · A 현재만", g0.get("dqn|A|None|None"), dA), ("PPO · A 현재만", g0.get("ppo|A|None|None"), pA)]
    if best0:
        rows.append((f"3 dB 때 허용치 안 최고: {lab(best0[0])}", best0[1], g1.get(best0[0])))
    rows.append((f"이번 허용치 안 최고: {lab(best1[0])}", g0.get(best1[0]), best1[1]))
    table = ("<div class='tbl'><table><tr><th>방법</th><th class='c'>HO 감소</th><th class='c'>핑퐁 감소</th><th class='c'>약전계 %p</th>"
             "<th class='c'>RSRP 손실 dB</th><th class='c'>효용</th></tr>" + "".join(row(*r) for r in rows) + "</table></div>")

    pts = []
    for k, v in g1.items():
        pol = k.split("|")[0]
        pts.append(dict(x=v["rsrp_loss"], y=v["ho_red"], kind=f"grid-{pol}",
                        tip=f"{lab(k)}\nHO {pct(v['ho_red'])} · 핑퐁 {pct(v['pp_red'])}\n약전계 {num(v['weak_delta_pp'])}%p · 손실 {num(v['rsrp_loss'])} dB\n찾은 기준 {t(thr(v))}"))
    for name, v in (("실제 망", b0.get("network|S1")), ("고정 A3 (3 dB)", b0.get("a3|S1")), ("자동 최적 규칙", rule1), ("표 Q-learning", tq1)):
        if v:
            pts.append(dict(x=v["rsrp_loss"], y=v["ho_red"], kind="base", label=name,
                            tip=f"{name}\nHO {pct(v['ho_red'])} · 핑퐁 {pct(v['pp_red'])}\n약전계 {num(v['weak_delta_pp'])}%p · 손실 {num(v['rsrp_loss'])} dB"))
    gv = (F.get("grid_variance") or {}).get("util", {})
    u0 = [v["util"] for v in g0.values()]
    u1 = [v["util"] for v in g1.values()]
    avg0 = pct(sum(u0) / len(u0)) if u0 else "–"
    avg1 = pct(sum(u1) / len(u1))
    return f"""<div class="card" id="free"><div class="num">09-2 · 재실행 (11/16)</div><h2>3 dB 기준까지 모델이 찾게 한 재실행</h2>
<p><b>무엇을 바꿨나:</b> 정책이 질문을 받는 조건을 "이웃이 3 dB 이상 셀 때"에서 <b>"같은 주파수 이웃이 보이기만 하면"</b>으로 풀었다. 몇 dB에서 옮길지는 정책이 보상을 통해 스스로 찾는다.
자동 최적 규칙도 문턱을 −10 dB까지(3 dB보다 일찍 옮기는 쪽까지) 탐색하게 했다. 나머지(보상·허용치·예측기·분할·시드)는 앞의 실행과 똑같다. 고정 A3와 실제 망은 정의상 그대로다.</p>
<div class="tiles">{tiles_html}</div>
<h3>모델은 몇 dB에서 옮기기로 했나</h3>
<p>평가 세션의 모든 결정에서, 이웃이 지금 셀보다 몇 dB 셌을 때(가로) 실제로 옮긴 비율(세로)이다. 곡선이 50%를 넘는 지점이 그 정책이 찾은 기준이다. 점에 마우스를 올리면 결정 건수가 나온다.</p>
<div class="legend"><span><i class="sw dqn"></i>Double DQN · A</span><span><i class="sw ppo"></i>PPO · A</span><span><i class="sw rul"></i>자동 최적 규칙</span></div>
{chart}
<h3>3 dB 고정 → 기준 풀기: 무엇이 달라졌나</h3>
<p class="small">칸마다 왼쪽이 3 dB 고정 때, 오른쪽(굵게)이 이번 결과. 효용 = HO 1점 + 핑퐁 4점 벌점의 감소율.</p>
{table}
<h3>72구성 다시 보기</h3>
<div class="legend"><span><i class="sw dqn"></i>Double DQN</span><span><i class="sw ppo"></i>PPO</span><span><i class="sw base"></i>기준선</span><span><i class="sw goal"></i>목표 영역</span></div>
{scatter(pts)}
<ul>
<li>72구성 평균 효용: 3 dB 고정 {avg0} → 이번 {avg1}. 평균값 허용치 안 구성 {len(pf0)}개 → {len(pf1)}개, 4기준 모두 통과 {all0}개 → {all1}개.</li>
<li>결과 차이의 요인: 정책 종류 {gv.get('policy', 0):.0%} · 켜고 끄기 {gv.get('config', 0):.0%} · 위험 모델 {gv.get('risk', 0):.0%} · 신호 모델 {gv.get('signal', 0):.0%} · 시드 {gv.get('seed', 0):.0%}.</li>
</ul>
<div class="callout">{FREE_TAKEAWAY}</div></div>
"""


FREE_TAKEAWAY = "해석은 결과를 본 뒤 채운다."

CSS = """
:root{color-scheme:light;--bg:#f3f5f8;--surface:#fff;--surface-2:#eef1f5;--ink:#111519;--ink-2:#4b5462;--ink-3:#7d8794;--line:#dbe0e7;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--e3:#9a55d6;--warn:#b7791f;--good:#0ca30c;--bad:#d03b3b;--goal:rgba(27,175,122,.10);
--shadow:0 1px 2px rgba(16,24,40,.05),0 10px 28px -14px rgba(16,24,40,.16)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#0d1015;--surface:#161b22;--surface-2:#1c222b;--ink:#eef1f5;--ink-2:#a9b2be;--ink-3:#78828f;--line:#2a323d;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--e3:#b276e6;--warn:#d69e2e;--goal:rgba(25,158,112,.16);--shadow:0 1px 2px rgba(0,0,0,.35),0 10px 28px -14px rgba(0,0,0,.7)}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0d1015;--surface:#161b22;--surface-2:#1c222b;--ink:#eef1f5;--ink-2:#a9b2be;--ink-3:#78828f;--line:#2a323d;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--e3:#b276e6;--warn:#d69e2e;--goal:rgba(25,158,112,.16);--shadow:0 1px 2px rgba(0,0,0,.35),0 10px 28px -14px rgba(0,0,0,.7)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:"IBM Plex Sans KR",system-ui,"Malgun Gothic",sans-serif;line-height:1.7}
.wrap{max-width:1000px;margin:0 auto;padding:40px 16px 90px}.back{font-size:13px}a{color:var(--s1)}
.eyebrow{font-family:"IBM Plex Mono",monospace;font-size:11px;letter-spacing:.15em;text-transform:uppercase;color:var(--ink-3);margin-top:18px}
h1{font-size:clamp(26px,4vw,36px);line-height:1.25;font-weight:600;letter-spacing:-.02em;margin:10px 0 0}h2{font-size:21px;font-weight:600;margin:0 0 6px}h3{font-size:16px;font-weight:600;margin:20px 0 6px}
.dek{color:var(--ink-2);max-width:72ch;margin:12px 0 0}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);padding:22px 24px;margin-top:22px}
.card p,.card li{color:var(--ink-2);font-size:14.5px}b,strong{color:var(--ink);font-weight:600}
.num{font-family:"IBM Plex Mono",monospace;font-size:12px;color:var(--ink-3);letter-spacing:.08em}
.small{font-size:13px!important;color:var(--ink-3)!important}
code{font-family:"IBM Plex Mono",monospace;font-size:12.5px;background:var(--surface-2);padding:1px 5px;border-radius:4px}
nav.toc{display:flex;flex-wrap:wrap;gap:6px;margin-top:18px}nav.toc a{font-size:12.5px;text-decoration:none;background:var(--surface);border:1px solid var(--line);border-radius:999px;padding:3px 11px;color:var(--ink-2)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:14px}
.tile2{background:var(--surface-2);border-radius:10px;padding:14px 16px}.tile2 .k{font-size:12.5px;color:var(--ink-3)}.tile2 .v{font-size:22px;font-weight:600;margin:4px 0 2px;line-height:1.3}.tile2 .s{font-size:12.5px;color:var(--ink-2)}
ul.big li{font-size:15px;margin:8px 0}
.callout{background:var(--surface-2);border-left:3px solid var(--s2);border-radius:6px;padding:12px 16px;margin:12px 0;font-size:15px;color:var(--ink)}
.tbl{overflow-x:auto;margin-top:12px}table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--ink-3);font-weight:500;background:var(--surface-2);white-space:nowrap}td.c,th.c{text-align:center;white-space:nowrap}
.ci{display:block;font-size:11.5px;color:var(--ink-3)}
.ok{color:var(--good);font-weight:600;white-space:nowrap}.no{color:var(--bad);font-weight:600;white-space:nowrap}.warn{color:var(--warn);font-weight:600;white-space:nowrap}
.chart{width:100%;height:auto;display:block;margin-top:10px}
.chart .grid{stroke:var(--line);stroke-width:1}.chart .axis{fill:var(--ink-3);font-size:11px}.chart .lab{fill:var(--ink-2);font-size:12px}.chart .val{fill:var(--ink);font-size:12px;font-weight:500}
.chart .bar{fill:var(--ink-3);opacity:.55}.chart .bar.hi{fill:var(--s1);opacity:1}.chart .ref{stroke:var(--s2);stroke-width:2;stroke-dasharray:4 3}
.chart .goal{fill:var(--goal)}.chart .goal-t{fill:var(--s3);font-size:12px;font-weight:500}
.chart .pt-dqn{fill:var(--s1);stroke:var(--surface);stroke-width:2}.chart .pt-ppo{fill:var(--s2);stroke:var(--surface);stroke-width:2}
.chart .ln{stroke-width:2}.chart .ln.c1{stroke:var(--s1)}.chart .ln.c2{stroke:var(--s2)}.chart .ln.c3{stroke:var(--s3)}.chart .dot.c1{fill:var(--s1)}.chart .dot.c2{fill:var(--s2)}.chart .dot.c3{fill:var(--s3)}
.chart .pt-base{fill:var(--ink);stroke:var(--surface);stroke-width:2}.chart .cell-na{fill:var(--surface-2)}.chart .cellv{font-size:12.5px;font-weight:600}
.chart .hov:hover .bar,.chart .hov:hover circle:not([fill=transparent]){opacity:1;stroke:var(--ink);stroke-width:1.5}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12.5px;color:var(--ink-2);margin-top:10px}.legend .sw{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.sw.dqn{background:var(--s1)}.sw.rul{background:var(--s3)}.sw.ppo{background:var(--s2)}.sw.base{background:var(--ink);border-radius:2px}.sw.goal{background:var(--goal);border:1px solid var(--s3);border-radius:2px}
.maps{display:grid;grid-template-columns:1fr;gap:8px;max-width:680px}
.qa{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:10px}@media (max-width:700px){.qa{grid-template-columns:1fr}}
.qa .q{background:var(--surface-2);border-radius:10px;padding:14px 16px;border-top:3px solid var(--e3)}.qa b{display:block;margin-bottom:4px}.qa span{font-size:13.5px;color:var(--ink-2)}
.steps{counter-reset:s;list-style:none;padding:0;margin-top:12px}.steps li{position:relative;padding:10px 0 10px 44px;border-bottom:1px solid var(--line)}.steps li:last-child{border-bottom:0}
.steps li::before{counter-increment:s;content:counter(s);position:absolute;left:0;top:10px;width:28px;height:28px;border-radius:50%;background:var(--surface-2);color:var(--ink);font:600 13px/28px "IBM Plex Mono",monospace;text-align:center}
.steps .when{display:block;font-size:13px;color:var(--ink-3)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--surface);font-size:12.5px;line-height:1.5;padding:8px 10px;border-radius:6px;white-space:pre-line;max-width:320px;opacity:0;transition:opacity .08s;z-index:9}
footer{margin-top:30px;font-size:12.5px;color:var(--ink-3)}
@media (max-width:700px){.card{padding:18px 16px}}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.hov').forEach(g=>{
 g.addEventListener('mousemove',ev=>{tip.textContent=g.dataset.tip;tip.style.opacity=1;
  const x=Math.min(ev.clientX+14,innerWidth-tip.offsetWidth-8);tip.style.left=x+'px';tip.style.top=(ev.clientY+14)+'px';});
 g.addEventListener('mouseleave',()=>tip.style.opacity=0);
});
"""


def main():
    body = build()
    page = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>2차 연구 결과</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{CSS}</style></head><body><div class="wrap">
{body}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    DST.write_text(page, encoding="utf-8")
    print(f"→ {DST} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()

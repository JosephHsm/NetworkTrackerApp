"""5차 보고서 만들기: report.html(본문 틀) 안의 {{식}}을 결과 파일 값으로 채워 viz_build/research_v5.html로 저장한다.
본문 숫자를 손으로 적지 않으려고 만든 것. 결과가 없는 값은 '(미완)'으로 남고 끝에 목록을 찍는다.
먼저: summ.py (전체), RV3_CORR=2 / 2.5 summ.py base main, trace.py, cost.py
python -B -X utf8 analysis/research_v5/report.py"""
from __future__ import annotations

import collections, json, math, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "analysis_output" / "research_v5"
sys.path.insert(0, str(HERE))
J = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
S = J(OUT / "c3" / "summary.json")
SC = {c: J(OUT / f"c{c}" / "summary.json") for c in ("2", "2.5")}
TR, COST, EV, GOAL, VAL = J(OUT / "c3" / "trace.json"), J(OUT / "c3" / "cost.json"), J(OUT / "c3" / "eval_pred.json"), J(OUT / "goal.json"), J(OUT / "validate.json")
FAIR = J(OUT / "c3" / "fair.json")
WHY = J(OUT / "c3" / "why.json")
HZ = J(OUT / "c3" / "horizon.json")
FIN = J(OUT / "c3" / "final_models" / "info.json")
MISS = []
MI = "\u2212"
POL = dict(dqn="DQN", ppo="PPO", sac="SAC", rule="규칙")


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "").replace("+", "")
    return s.replace("-", MI)


def get(k, src=None):
    o = (S if src is None else SC[src]).get(k)
    if o is None:
        MISS.append(k)
    return o


def miss(f):
    def g(*a, **q):
        try:
            return f(*a, **q)
        except (TypeError, KeyError, IndexError, ZeroDivisionError) as e:
            MISS.append(f"{f.__name__}{a}: {e!r}")
            return "(미완)"
    return g


@miss
def un(k, src=None, act=None):
    o = get(k, src)
    return num(100 * (o["act"][act] if act else o["all"])["un_red"][0], 0) + "%"


@miss
def sig(k, src=None, act=None):
    o = get(k, src)
    return num((o["act"][act] if act else o["all"])["sig"][0], 2, True) + " dB"


@miss
def both(k, src=None, act=None):
    return f"{un(k, src, act)} / {sig(k, src, act)}"


def score_(k, src=None, act=None):
    o = get(k, src)
    a = o["act"][act] if act else o["all"]
    return a["un_red"][0] + 0.2 * a["sig"][0]


@miss
def sc(k, src=None, act=None):
    return num(score_(k, src, act), 3)


@miss
def forced(k):
    return num(100 * get(k)["all"]["forced_share"][0], 0) + "%"


@miss
def ci(k, ref="vsRule", src=None):
    a, b, c = get(k, src)[ref]["score"]
    return f"{num(a, 3, True)} [{num(b, 3, True)}, {num(c, 3, True)}]"


def sure(k, ref="vsRule", src=None):
    """95% 구간이 0을 안 걸치면 +1/−1, 걸치면 0"""
    _, b, c = get(k, src)[ref]["score"]
    return 1 if b > 0 else -1 if c < 0 else 0


@miss
def verdict(k, ref="vsRule", src=None):
    return {1: "더 좋음", -1: "더 나쁨", 0: "차이 확인 안 됨"}[sure(k, ref, src)]


@miss
def scene(who, kd, *acts):
    a = TR[who]["scenes"][kd]["act"]
    return num(100 * sum(v[0] for k, v in a.items() if any(k.startswith(x) for x in acts)), 0) + "%"


@miss
def scene_g(who, kd, i):
    """그림 7과 같은 값. i: 0 따라 옮김, 1 늦게, 2 안 옮김, 3 끊겨서"""
    return num(fig_data()["scene"][who][kd]["v"][i], 0) + "%"


@miss
def flip(who, g, act="all"):
    return num(100 * TR[who]["flip"][g][act], 0) + "%"


@miss
def cost(*path, d=None):
    x = COST
    for p in path:
        x = x[p]
    return num(x, d) if d is not None else (f"{x:,}" if isinstance(x, int) else str(x))


@miss
def step(name, key="median_us", d=0):
    """cost.json에서 이름이 name으로 시작하는 단계의 값 (마이크로초)"""
    return num(next(v for k, v in COST["steps"].items() if k.startswith(name))[key], d)


@miss
def net(h, key, d=0):
    return f"{COST['nets'][str(h)][key]:,.{d}f}"


@miss
def iv(v, d=1, m=100):
    """[값, 아래, 위] → 점수 차이 글 (100점 기준)"""
    return f"{num(m * v[0], d, True)} [{num(m * v[1], d, True)}, {num(m * v[2], d, True)}]"


@miss
def fr(k, what, c="c3"):
    """fair.json: un·sig·forced(실제 망 핸드오버 100번당)·total(100점 기준)"""
    v = FAIR[f"{c}|{k}"]["v"]
    return {"un": num(100 * v[0], 0) + "%", "sig": num(v[1], 2, True) + " dB", "forced": num(v[3], 1), "total": num(100 * v[4], 0)}[what]


@miss
def fd(k, ref, what="total", c="c3"):
    o = FAIR[f"{c}|{k}"][ref][{"total": 4, "forced": 3}[what]]
    return iv(o, 1, 100 if what == "total" else 1)


@miss
def why(p, a, b):
    return iv(WHY[f"{p}|{a}|{b}"]["score"])


@miss
def why2(p, a, b):
    """why와 같은 비교를 감소율(%p)과 신호(dB)로 나눠 두 줄로"""
    v = S[f"main|{p}|{a}"]["vsA"] if b == "A" and a == "Sac" else WHY[f"{p}|{a}|{b}"]
    return f"감소율 {iv(v['un_red'])}<br>신호 {iv(v['sig'], 2, 1)}"


@miss
def hz(c, a, k="vs20"):
    return iv(HZ[c][a][k])


@miss
def rdiff(k, src=None):
    return iv(get(k, src)["vsRule"]["score"])


@miss
def ract(k, a, ref="vsRule_act"):
    return iv(get(k)[ref][a]["score"])


# ── 그림 자료 ────────────────────────────────────────────────────────────

def pt(k, src=None):
    o = (S if src is None else SC[src]).get(k)
    return None if o is None else [round(o["all"]["sig"][0], 4), round(100 * o["all"]["un_red"][0], 2)]


def fig_data():
    d = {}
    d["sum"] = dict(rule=pt("base|rule|thr_one"), pred=pt("base|rule|pred10"),
                    m={p: [pt(f"main|{p}|A"), pt(f"main|{p}|Sac")] for p in ("dqn", "ppo", "sac")})
    R = S.get("ranges", {})
    d["ranges"] = {c: {a: [round(100 * x, 2) for x in v[a]["score"]] for a in ("all", "car", "subway", "ktx")} for c, v in R.items()}
    d["abl"] = {p: {n: (lambda o: o and [round(o["all"]["un_red"][0] * 100, 2), round(o["all"]["sig"][0], 3), round(o["all"]["un_red"][0] + .2 * o["all"]["sig"][0], 4)])(S.get(k.format(p=p)))
                    for n, k in (("나중에 벌점 (기본 AI)", "main|{p}|A"), ("바로 벌점 · 같은 크기", "ablate|{p}|Kac"), ("바로 벌점 · 확률만큼", "main|{p}|Sac"), ("바로 벌점 · 정답대로", "ablate|{p}|Zac"))} for p in ("dqn", "ppo", "sac")}
    d["front"] = {**{p: [[w, *(pt(f"reward|{p}|goal{w:g}") or (None, None))] if w != .17 else [w, *(pt(f"main|{p}|A") or (None, None))] for w in (.05, .1, .17, .3, .5, 1.0)] for p in ("dqn", "ppo", "sac")},
                  "rule": [[w, *(pt(f"base|rule|thr_one@{w}" if w != .17 else "base|rule|thr_one") or (None, None))] for w in (.05, .1, .17, .3, .5, 1.0)]}
    d["lite"] = {p: [[h, (COST.get("nets", {}).get(str(h)) or {}).get("params"), round(score_(f"lite|{p}|h{h}" if h != 64 else f"main|{p}|A"), 4)] for h in (4, 8, 16, 32, 64, 128) if (f"lite|{p}|h{h}" if h != 64 else f"main|{p}|A") in S] for p in ("dqn", "ppo", "sac")}
    KD = ("핑퐁", "약해진 이동", "조금 좋아짐", "좋아진 이동", "원래 셀 사라짐")
    GRP = (("따라 옮김", ("같이", "먼저")), ("늦게 옮김", ("늦게",)), ("안 옮김", ("안 옮김", "계속")), ("끊겨서 옮김", ("끊겨서",)))
    d["scene"] = {}
    for w in ("rule|thr_one", "ppo|A", "ppo|Sac", "dqn|A", "dqn|Sac"):
        if w in TR:
            d["scene"][w] = {}
            for kd in KD:
                s = TR[w]["scenes"][kd]
                g = [sum(v[0] for k, v in s["act"].items() if k.startswith(q)) for _, q in GRP]
                t = sum(g)
                d["scene"][w][kd] = dict(n=round(s["n"]), v=[round(100 * x / t, 1) for x in g], sig=s["sig"])
    d["ex"] = [{k: v for k, v in e.items() if k != "session"} if i in (0, 1, 5) else dict(model={}) for i, e in enumerate(TR.get("examples", []))]   # 보고서에 쓰는 장면만
    d["move"] = {w: TR[w]["move"] for w in ("ppo|A", "ppo|Sac") if w in TR}
    return d


NAMES = {"A": "기본 AI", "M": "최근 평균 신호 차이 (예측 아님)", "C": "핑퐁 위험 입력", "Ddw": "신호 예측 + 핑퐁 위험 입력", "CTac": "핑퐁 위험 + 불필요 확률 입력", "MDdw": "최근 평균 + 신호 예측 + 핑퐁 위험 입력",
         "MTdw": "최근 평균 + 불필요 확률 입력 (수단별 ①)", "MTac": "최근 평균 + 불필요 확률 입력 (수단별 ②)", "MCTac": "최근 평균 + 핑퐁 위험 + 불필요 확률 입력"}
for _p, _n in (("B", "신호 예측 입력"), ("T", "불필요 확률 입력"), ("S", "바로 벌점 AI")):
    for _h, _t in (("10", "10초"), ("20", "20초"), ("30", "30초"), ("dw", "수단별 ①"), ("ac", "수단별 ②")):
        NAMES[_p + _h] = f"{_n} ({_t})"
RN = {"a3": "3 dB 세면 바로 옮김", "a3_ban": "3 dB + 방금 떠난 셀로는 안 돌아감", "stay": "끊길 때까지 안 옮김", "thr_one": "단순 규칙 (비교 기준)", "thr_act": "단순 규칙, 수단마다 값 따로", "avg_one": "최근 평균 신호 차이 규칙", "pred10": "불필요 확률 예측만으로 정함 (10초)",
      "pred20": "불필요 확률 예측만으로 정함 (20초)", "pred30": "불필요 확률 예측만으로 정함 (30초)", "predac": "불필요 확률 예측만으로 정함 (수단별 ②)"}
RW = {"goal0.05": "신호 비중 0.05", "goal0.1": "신호 비중 0.1", "goal0.3": "신호 비중 0.3", "goal0.5": "신호 비중 0.5", "goal1": "신호 비중 1.0", "ho1": "핸드오버 횟수·핑퐁 벌점 (3차 방식)", "neg1": "불필요한 핸드오버만 벌점", "old1": "4차 방식 (예전 정의 + 신호 1.0)", "signal1": "신호만 벌점"}


def full_table():
    rows = []

    def add(group, name, k, src=None):
        o = (S if src is None else SC[src]).get(k)
        if not o:
            return
        a = o["all"]
        rows.append((group, name, num(100 * a["un_red"][0], 0) + "%", num(a["sig"][0], 2, True), num(a["un_red"][0] + .2 * a["sig"][0], 3), num(100 * a["ho_red"][0], 0) + "%", num(100 * a["forced_share"][0], 0) + "%",
                     *("{}".format(ci(k, r, src)) if r in o else "" for r in ("vsA", "vsRule")), o["seeds"]))
    for n, t in RN.items():
        add("규칙", t, f"base|rule|{n}")
    for p in ("dqn", "ppo", "sac"):
        for c in ["A", "M", "C", "B10", "B20", "B30", "Bdw", "Bac", "Ddw", "T10", "T20", "T30", "Tdw", "Tac", "CTac", "MDdw", "MTdw", "MTac", "MCTac", "S10", "S20", "S30", "Sdw", "Sac"]:
            add(f"본 실험 · {POL[p]}", NAMES[c], f"main|{p}|{c}")
        add(f"벌점을 주는 방법 비교 · {POL[p]}", "바로 벌점 · 같은 크기", f"ablate|{p}|Kac")
        add(f"벌점을 주는 방법 비교 · {POL[p]}", "바로 벌점 · 정답대로", f"ablate|{p}|Zac")
        for c, t in (("OS10", "신호 정답 입력 (10초)"), ("OS30", "신호 정답 입력 (30초)"), ("OT10", "불필요 여부 정답 입력 (10초)"), ("OT30", "불필요 여부 정답 입력 (30초)")):
            add(f"정답 입력 · {POL[p]}", t, f"oracle|{p}|{c}")
        for c, t in RW.items():
            add(f"신호 비중과 벌점 종류 · {POL[p]}", t, f"reward|{p}|{c}")
        for h in (4, 8, 16, 32, 128):
            add(f"크기 · {POL[p]}", f"은닉 {h}칸", f"lite|{p}|h{h}")
        for c, t in (("new", "새 데이터만 학습"), ("ktx", "KTX만 학습 (KTX 있는 묶음 2개)"), ("noktx", "KTX 빼고 학습 (KTX 있는 묶음 2개)")):
            add(f"학습 데이터 · {POL[p]}", t, f"only|{p}|{c}")
        for q in ("2", "2.5"):
            for c in ("A", "M", "Tac", "Sac"):
                add(f"보정 +{q} dB · {POL[p]}", NAMES[c], f"main|{p}|{c}", q)
    for q in ("2", "2.5"):
        for n in ("thr_one", "pred10"):
            add(f"보정 +{q} dB · 규칙", RN[n], f"base|rule|{n}", q)
    out, last = [], None
    for g, *r in rows:
        if g != last:
            out.append(f'<tr class="g"><th colspan="9">{g}</th></tr>')
            last = g
        out.append("<tr><td>" + r[0] + "</td>" + "".join(f'<td class="n">{x}</td>' for x in r[1:]) + "</tr>")
    return "\n".join(out), len(rows)


def main():
    src = (HERE / "report.html").read_text(encoding="utf-8")
    tbl, n = full_table()
    env = dict(globals(), TABLE=tbl, NTABLE=n, DATA=json.dumps(fig_data(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))

    def rep(m):
        try:
            return str(eval(m.group(1), env))
        except Exception as e:                                   # noqa: BLE001
            MISS.append(f"{m.group(1)}: {e!r}")
            return "(미완)"
    html = re.sub(r"\{\{(.+?)\}\}", rep, src, flags=re.S)
    (ROOT / "viz_build" / "research_v5.html").write_text(html, encoding="utf-8", newline="\n")
    print("저장", len(html), "표", n, "줄. 비어 있는 값", len(MISS))
    for x in dict.fromkeys(MISS):
        print("  ", x)


if __name__ == "__main__":
    main()

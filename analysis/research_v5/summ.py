"""5차 집계: 시드마다 시험 묶음 5개를 합쳐 지표를 내고, 시드 평균 ± 표준편차. 기준 구성과의 차이는 같은 시드·묶음끼리 짝지어 세션 단위 부트스트랩 95% 구간.
python -B analysis/research_v5/summ.py [mode ...]  → summary.json"""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, env as E
POL = C.OUT / "policy"
SH = ("un_red", "pp_red", "ho_red", "neg_red", "sig", "sinr", "weak_delta_pp", "forced_share", "diff_share")
act = lambda n: "mixed" if "20261205_134050" in n else C.activity(n)


def load(mode, pol=POL):
    return [r for r in C.read_jsonl(pol / f"{mode}.jsonl") if "error" not in r]


def key(r):
    if r["mode"] == "base":
        return ("rule", r["name"])
    x = r["config"] if r["mode"] in ("main", "oracle") else {"reward": f"{r['reward']}{r['w']:g}", "lite": f"h{r['hp']['hidden']}", "only": r.get("data"),
                                                            "corr": f"corr{r.get('corr')}", "hp": json.dumps(r["hp"])}.get(r["mode"])
    if r["mode"] == "wsel":
        x = f"w{r['w']:g}"
    return (r["policy"], x)


def fold_rows(rs):
    """시드별 {세션: (시험, 망)}"""
    d = collections.defaultdict(dict)
    for r in rs:
        for n in r["test"]:
            d[r["seed"]][n] = (r["test"][n], r["net"][n], (r.get("test_shuf") or {}).get(n))
    full = max((len(x) for x in d.values()), default=0)          # 묶음이 덜 끝난 시드는 뺌
    return {s: x for s, x in d.items() if len(x) == full}


def agg(d, flt=lambda n: True, j=0):
    out = []
    for s, x in d.items():
        ns = [n for n in x if flt(n) and x[n][j]]
        if ns:
            v = E.versus(E.total({**dict.fromkeys(E.KEYS, 0.0), **x[n][j]} for n in ns), E.total({**dict.fromkeys(E.KEYS, 0.0), **x[n][1]} for n in ns))
            out.append([v[k] for k in SH])
    a = np.array(out)
    return {k: (round(float(a[:, i].mean()), 4), round(float(a[:, i].std(ddof=1)), 4) if len(a) > 1 else 0.0) for i, k in enumerate(SH)} if len(a) else None


def pair_ci(da, db, B=1000):
    """a − b 차이의 95% 구간 (세션을 다시 뽑고, 시드 평균). un_red, sig, 점수(un_red + 0.2 × sig)"""
    if len(db) == 1 and len(da) > 1:                  # 규칙은 시드가 없음 → 같은 값을 시드마다 씀
        db = {s: next(iter(db.values())) for s in da}
    seeds = sorted(set(da) & set(db))
    np.seterr(divide="ignore", invalid="ignore")
    ns = sorted(set.intersection(*[set(da[s]) & set(db[s]) for s in seeds]))
    g = lambda d, k, j: np.array([[d[s][n][j][k] for n in ns] for s in seeds])
    U = [g(x, "un", 0) for x in (da, db)]; N = g(da, "un", 1)
    S = [g(x, "rsrp_w", 0) - g(x, "serv_w", 0) for x in (da, db)]; W = [g(x, "w", 0) for x in (da, db)]
    f = lambda i: ((U[1][:, i].sum(1) - U[0][:, i].sum(1)) / N[:, i].sum(1), S[0][:, i].sum(1) / W[0][:, i].sum(1) - S[1][:, i].sum(1) / W[1][:, i].sum(1))
    r = np.random.default_rng(0)
    bs = []
    for _ in range(B):
        x, y = f(r.integers(0, len(ns), len(ns)))
        z = r.integers(0, len(seeds), len(seeds))
        bs.append((x[z].mean(), y[z].mean(), (x + E.SCORE_DB * y)[z].mean()))
    bs = np.array(bs)
    x, y = f(np.arange(len(ns)))
    pt = [float(x.mean()), float(y.mean()), float((x + E.SCORE_DB * y).mean())]
    return {k: [round(pt[i], 4)] + [round(float(np.nanpercentile(bs[:, i], q)), 4) for q in (2.5, 97.5)] for i, k in enumerate(("un_red", "sig", "score"))}


_REF = {}


def ref_of(pol, x):
    """비교 기준: main의 구성 A·M 또는 규칙 thr_one"""
    if (pol, x) not in _REF:
        rs = [r for r in load("base" if pol == "rule" else "main") if key(r) == (pol, x)]
        _REF[(pol, x)] = fold_rows(rs) if len({r["k"] for r in rs}) == 5 else None
    return _REF[(pol, x)]


def ranges():
    """2-3: 수단별로 예측 범위 10·20·30초·수단별(dw 머문 시간, ac 잘 맞는 범위)을 비교. 세 모델 × 시드를 같이 묶은 평균과 A 대비 95% 구간"""
    g = collections.defaultdict(list)
    for r in load("main"):
        g[r["config"]].append(r)
    if "A" not in g:
        return {}
    pool = lambda rs: {f"{p}{s}": x for p in ("dqn", "ppo", "sac") for s, x in fold_rows([r for r in rs if r["policy"] == p]).items() if len(x) == max(len(y) for y in fold_rows(rs).values())}
    base, out = pool(g["A"]), {}
    for c in ("B10", "B20", "B30", "Bdw", "Bac", "T10", "T20", "T30", "Tdw", "Tac", "S10", "S20", "S30", "Sdw", "Sac"):
        if c in g:
            d = pool(g[c])
            out[c] = {a: pair_ci({s: {n: v for n, v in x.items() if a == "all" or act(n) == a} for s, x in d.items()}, {s: {n: v for n, v in x.items() if a == "all" or act(n) == a} for s, x in base.items()}, 400) for a in ("all", "car", "subway", "ktx")}
            print(f"  {c:4s}", {a: "불필요{:+.1%} 신호{:+.2f} 점수{:+.3f}[{:+.3f},{:+.3f}]".format(v["un_red"][0], v["sig"][0], *v["score"]) for a, v in out[c].items()})
    return out


def main(modes):
    out = {}
    for m in modes:
        g = collections.defaultdict(list)
        for r in load(m):
            g[key(r)].append(r)
        if not g:
            continue
        print(f"== {m}")
        D = {k: fold_rows(v) for k, v in g.items()}
        for k in sorted(D, key=str):
            full = {s: x for s, x in D[k].items()}
            o = dict(n=len(g[k]), seeds=len(full), all=agg(full), act={a: agg(full, lambda n, a=a: act(n) == a) for a in ("car", "subway", "ktx", "walking", "mixed")})
            if any("test_shuf" in r for r in g[k]):
                o["shuf"] = agg(full, j=2)
            sub = lambda d, a: {s: {n: v for n, v in x.items() if act(n) == a} for s, x in d.items()}
            refs = {"vsA": ref_of(k[0], "A"), "vsM": ref_of(k[0], "M") if str(k[1]).startswith("M") else None, "vsRule": ref_of("rule", "thr_one")}
            for nm, rd in refs.items():
                if not rd or k == ("rule", "thr_one") or (nm == "vsA" and k[1] == "A") or (nm == "vsM" and k[1] == "M") or (m == "base" and "@" in k[1]):
                    continue
                o[nm] = pair_ci(full, rd)
                o[nm + "_act"] = {a: pair_ci(sub(full, a), sub(rd, a), 400) for a in ("car", "subway", "ktx") if any(act(n) == a for x in full.values() for n in x)}
            out["|".join((m,) + tuple(map(str, k)))] = o
            a = o["all"]
            print(f"{k[0]:5s}{str(k[1]):10s} n{o['n']:3d} 불필요{a['un_red'][0]:+.0%}±{a['un_red'][1]:.0%} 핑퐁{a['pp_red'][0]:+.0%} HO{a['ho_red'][0]:+.0%} 예전{a['neg_red'][0]:+.0%} 신호{a['sig'][0]:+.2f}±{a['sig'][1]:.2f} SINR{a['sinr'][0]:+.2f} 약{a['weak_delta_pp'][0]:+.2f} 끊김{a['forced_share'][0]:.0%}"
                  + f" 점수{a['un_red'][0] + E.SCORE_DB * a['sig'][0]:.3f}" + "".join(f" | {t} {o[q]['un_red'][0]:+.1%}/{o[q]['sig'][0]:+.2f} 점수{o[q]['score'][0]:+.3f}[{o[q]['score'][1]:+.3f},{o[q]['score'][2]:+.3f}]" for q, t in (("vsA", "A대비"), ("vsM", "M대비"), ("vsRule", "규칙대비")) if q in o) + (f" 섞으면 {o['shuf']['un_red'][0]:+.0%}/{o['shuf']['sig'][0]:+.2f}" if o.get("shuf") else "")
                  + " | " + " ".join(f"{q}{v['un_red'][0]:+.0%}/{v['sig'][0]:+.2f}" for q, v in o["act"].items() if v and q in ("car", "subway", "ktx")))
    if "main" in modes:
        out["ranges"] = ranges()
    old = json.loads((C.OUT / "summary.json").read_text(encoding="utf-8")) if (C.OUT / "summary.json").exists() else {}
    C.dump(C.OUT / "summary.json", {**old, **out})


if __name__ == "__main__":
    main(sys.argv[1:] or ["base", "main", "reward", "oracle", "lite", "only", "hp"])

"""0단계: 공통 준비·재생 환경 점검 (완료 조건 ①~⑦) → R1·R11 자료.

python -B analysis/research_v2/run_stage0.py
출력: analysis_output/research_v2/stage0/stage0.json (+ 콘솔 요약)
여기서 확정되는 값: G2 보정값, SINR 추정기 종류, 약전계 '증가 없음' 허용 폭.
"""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # ho_review (점검 ②)

import common as C
import env as E
import features as F
import rules
import sinr as S

OUT = C.OUT / "stage0"


class HoldAll:
    """모든 후보에서 보류 — 가시율·강제 이동·추정 SINR 비율을 재는 용도"""
    def act(self, c):
        return 0


def check1(ss):
    """① 실제 망 행동을 넣으면 원본 HO·핑퐁 수가 재현되는가"""
    rows, ok = [], True
    for s in ss:
        R = s.rows
        ho = pp = 0
        left = []
        for i in range(1, len(R)):
            if R[i].sk != R[i - 1].sk:
                t = R[i].t
                ho += 1
                pp += any(k == R[i].sk and t - ts < C.PP_S for k, ts in left)
                left = [(R[i - 1].sk, t)] + [(k, ts) for k, ts in left if t - ts < C.PP_S]
        T, _ = E.Replay(E.EnvCfg(network=True)).run(s)
        same = (int(T["ho"]), int(T["pp"])) == (ho, pp)
        ok &= same
        rows.append(dict(sess=s.name, key_ho=ho, key_pp=pp, env_ho=int(T["ho"]), env_pp=int(T["pp"]),
                         app_ho=sum(r.ho_flag for r in R), app_pp=sum(r.pp_flag for r in R), match=same))
    tot = {k: sum(r[k] for r in rows) for k in ("key_ho", "key_pp", "env_ho", "env_pp", "app_ho", "app_pp")}
    return dict(pass_=ok, total=tot, per_session=rows,
                note="키(EARFCN,PCI) 기준 재계산과 재생 결과가 같아야 통과. 앱 플래그(cell_id 기준)와의 차이는 참고.")


def check2(ss):
    """② 고정 A3 재생이 기존 ho_review.replay와 일치하는가"""
    import ho_review as hr
    bad = []
    tot = dict(ho=0, pp=0, forced=0)
    for s in ss:
        a = hr.replay(hr.frames(hr.load(s.path)), hyst=3, ttt=1)
        T, _ = E.Replay(E.EnvCfg(follow_inter=False)).run(s, rules.a3_fixed())
        x = (a["ho"], a["pp"], a["forced"], a["rows"], round(a["rsrp_sum"], 3))
        y = (int(T["ho"]), int(T["pp"]), int(T["forced"]), int(T["rows"]), round(T["rsrp_sum"], 3))
        for k, v in zip(("ho", "pp", "forced"), y):
            tot[k] += v
        if x != y:
            bad.append(dict(sess=s.name, ho_review=x, env=y))
    return dict(pass_=not bad, mismatches=bad, total=tot)


def quant(x, qs=(5, 25, 50, 75, 95)):
    x = np.asarray(x, float)
    return {f"p{q}": round(float(np.percentile(x, q)), 2) for q in qs} if len(x) else {}


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [math.nan, math.nan]
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (n, len(x))), axis=1)
    return [round(float(np.percentile(meds, 2.5)), 2), round(float(np.percentile(meds, 97.5)), 2)]


def check3_7(ss):
    """③ 이웃으로 본 목표 셀 RSRP(직전) vs 서빙으로 본 같은 셀 RSRP(직후) → G2 보정값
       ⑦ 주파수 간 이동의 대역 쌍별 보정값"""
    pairs = S.handover_pairs(ss)
    intra = [p for p in pairs if not p["inter"]]
    d_intra = [p["nbr_pre"] - p["serv_post"] for p in intra]
    q75 = float(np.percentile(d_intra, 75)) if d_intra else 0.0
    g2 = round(max(0.0, q75), 2)
    by_pair = {}
    for p in pairs:
        if p["inter"]:
            by_pair.setdefault(f"B{p['pair'][0]}→B{p['pair'][1]}", []).append(p["serv_post"] - p["nbr_pre"])
    c7 = {k: dict(n=len(v), median=round(float(np.median(v)), 2), ci95=boot_ci(v), low_n=len(v) < 20)
          for k, v in sorted(by_pair.items())}
    return dict(
        c3=dict(n=len(intra), nbr_minus_serv=quant(d_intra), mean=round(float(np.mean(d_intra)), 2),
                g2_offset=g2,
                rule="G2 보정값 = max(0, 75번째 백분위(직전 이웃 RSRP − 직후 서빙 RSRP)). 이웃 측정이 서빙보다 "
                     "높게 나오는 쪽을 보수적으로 깎는다. 핸드오버 직전 목표 셀은 세지는 중이라 이 차이는 음수로 치우칠 수 있다."),
        c7=dict(n_inter=sum(p["inter"] for p in pairs), share=round(sum(p["inter"] for p in pairs) / max(len(pairs), 1), 4),
                serv_minus_nbr_by_pair=c7))


def check4(ss):
    """④ 보류했을 때 원래 셀이 이웃 목록에 계속 보이는 비율 — 실제 망이 옮긴 뒤 원래 셀 가시율"""
    vis = {30: [0, 0], 60: [0, 0]}
    for s in ss:
        R = s.rows
        for i in range(1, len(R)):
            if R[i].sk == R[i - 1].sk:
                continue
            c = R[i - 1].sk
            for j in range(i, len(R)):
                dt = R[j].t - R[i].t
                if dt > 60:
                    break
                if not R[j].fresh:
                    continue
                for h in (30, 60):
                    if dt <= h:
                        vis[h][0] += c in R[j].m
                        vis[h][1] += 1
    out = {f"within_{h}s": round(a / max(b, 1), 4) for h, (a, b) in vis.items()}
    res = {}
    sm = S.fit_sinr(ss, "lgbm")
    tabs = {s.name: sm.table(s) for s in ss}
    for hold in ("G1", "G2", "G3"):
        Ts = [E.Replay(E.EnvCfg(hold=hold, g2_offset=0.0)).run(s, HoldAll(), tabs[s.name])[0] for s in ss]
        T = E.total(Ts)
        res[hold] = dict(forced=int(T["forced"]), net=int(T["net"]), decisions=int(T["decisions"]),
                         sinr_est_share=round(T["ws_est"] / max(T["ws"], 1e-9), 4))
    return dict(visibility_after_ho=out, hold_all=res,
                note="가시율이 낮으면 보류 결과의 해석 범위를 줄인다. hold_all은 모든 후보를 보류했을 때의 강제 이동 수.")


def check5(ss, n=300, seed=0):
    """⑤ 누수 점검: 행 i 뒤의 데이터를 잘라내도 특징이 똑같아야 한다"""
    import copy
    rng = random.Random(seed)
    bad, tested = [], 0
    for _ in range(n):
        s = rng.choice(ss)
        if len(s) < 5:
            continue
        i = rng.randrange(1, len(s) - 1)
        r = s.rows[i]
        b = F.best_same_key(r.m, r.sk)
        f1, q1 = F.decision_features(s, i, r.sk, b, (12.0, 1, False, 30.0))
        cut = copy.copy(s)
        cut.rows = s.rows[: i + 1]
        cut.t = s.t[: i + 1]
        f2, q2 = F.decision_features(cut, i, r.sk, b, (12.0, 1, False, 30.0))
        tested += 1
        if not (np.allclose(f1, f2, equal_nan=True) and np.allclose(q1, q2)):
            bad.append(dict(sess=s.name, i=i))
    table = [dict(feature=nm, when="판단 시점(행 i) 값" if nm in F.BASE else
                  ("행 i 이전 60초" if nm in F.HIST else "행 i까지의 이동 이력"), leak_free=True) for nm in F.NAMES]
    return dict(pass_=not bad, tested=tested, failures=bad[:20], features=table,
                excluded=["미래 신호·핸드오버 직후 값", "is_5g_actual (전 세션 0%)", "probe_dl_mbps", "위도·경도"])


def check6(ss, fold):
    """⑥ SINR 추정기: 세션 단위 5분할. 서빙 MAE와 핸드오버 직전 추정 vs 직후 실측 MAE"""
    res = {}
    for kind in ("linear", "lgbm"):
        serv_err, ho_err, ho_rows = [], [], []
        for k in range(C.N_FOLDS):
            tr = [s for s in ss if fold[s.name] != k]
            te = [s for s in ss if fold[s.name] == k]
            m = S.fit_sinr(tr, kind)
            X, y, _ = S.serving_samples(te)
            if len(y):
                serv_err += list(np.abs(m.predict(X) - y))
            pairs = [p for p in S.handover_pairs(te) if not math.isnan(p["sinr_post"])]
            if pairs:
                pr = m.predict([p["x"] for p in pairs])
                for p, v in zip(pairs, pr):
                    ho_err.append(abs(v - p["sinr_post"]))
                    ho_rows.append((f"B{p['pair'][0]}→B{p['pair'][1]}", p["inter"], v, p["sinr_post"]))
        by_pair = {}
        for pair, inter, v, y in ho_rows:
            by_pair.setdefault(pair, []).append(abs(v - y))
        res[kind] = dict(serving_mae=round(float(np.mean(serv_err)), 3), handover_mae=round(float(np.mean(ho_err)), 3),
                         n_handover=len(ho_err),
                         handover_mae_inter=round(float(np.mean([abs(v - y) for _, i, v, y in ho_rows if i] or [math.nan])), 3),
                         by_pair={k: dict(n=len(v), mae=round(float(np.mean(v)), 3)) for k, v in sorted(by_pair.items())},
                         scatter=[(round(v, 1), round(y, 1)) for _, _, v, y in ho_rows][:3000])
    best = min(res, key=lambda k: res[k]["handover_mae"])
    return dict(models=res, chosen=best,
                better_than_linear=res["lgbm"]["handover_mae"] < res["linear"]["handover_mae"],
                rule="핸드오버 직전 추정 vs 직후 실측 MAE가 작은 쪽을 쓴다.")


def neighbor_bias(ss):
    """이웃 측정값이 서빙 측정값과 체계적으로 다른가 (보류 가정 해석에 직접 영향)"""
    rise, src, ctrl, margin = [], [], [], []
    for s in ss:
        R = s.rows
        for i in range(1, len(R)):
            a, r = R[i - 1], R[i]
            if r.sk == a.sk:
                if a.fresh and r.fresh:
                    ctrl.append(r.m[r.sk][0] - a.m[a.sk][0])
                continue
            if r.sk[0] != a.sk[0]:
                continue
            if a.sk in r.m:
                src.append(r.m[a.sk][0] - a.m[a.sk][0])
            if r.sk in a.m:
                margin.append(a.m[r.sk][0] - a.m[a.sk][0])
                if i >= 2 and R[i - 2].sk == a.sk and r.sk in R[i - 2].m:
                    rise.append(a.m[r.sk][0] - R[i - 2].m[r.sk][0])
    return dict(
        source_nbr_after_minus_serv_before=quant(src) | dict(mean=round(float(np.mean(src)), 2), n=len(src)),
        target_nbr_change_last_two_rows=quant(rise) | dict(zero_share=round(float(np.mean(np.array(rise) == 0)), 3), n=len(rise)),
        serving_change_control=quant(ctrl) | dict(mean=round(float(np.mean(ctrl)), 2)),
        target_margin_before_ho=quant(margin) | dict(ge3_share=round(float(np.mean(np.array(margin) >= 3)), 3)),
        note="원래 셀이 서빙→이웃으로 바뀌는 순간 RSRP가 크게 떨어지고, 목표 셀의 이웃 값은 직전 두 행 사이 거의 변하지 않으면 "
             "이웃 측정이 서빙 측정보다 낮게(또는 늦게) 보고된다는 뜻이다. 그러면 G1(이웃 값 그대로)은 보류를 불리하게 평가하고, "
             "A3 3 dB 후보 기준은 실제로는 더 높은 문턱이 된다.")


def stage1_overlap(ss):
    """1단계 라벨 시점(실제 핸드오버)과 정책 결정 시점(A3 후보)이 얼마나 겹치나"""
    xs = []
    for s in ss:
        xs += F.stage1_samples(s)
    n = len(xs)
    cand = sum(x["is_cand"] for x in xs)
    intra = [x for x in xs if not x["inter"]]
    return dict(n_events=n, pp_rate=round(sum(x["y"] for x in xs) / max(n, 1), 4),
                candidate_share=round(cand / max(n, 1), 4),
                candidate_share_intra=round(sum(x["is_cand"] for x in intra) / max(len(intra), 1), 4),
                note="실제 핸드오버 중 직전 행이 A3 후보(최강 이웃이 목표 셀이고 3 dB 이상)였던 비율. "
                     "낮을수록 1단계가 배운 상황과 정책이 묻는 상황이 다르다.")


def main():
    t0 = time.time()
    ss = C.load_sessions()
    fold = C.make_folds(ss)
    out = dict(data=dict(sessions=len(ss), rows=sum(len(s) for s in ss), hash=C.data_hash(ss),
                         locked_sessions=[Path(f).name for f in C.locked_files()],
                         folds={n: j for n, j in sorted(fold.items())}))
    out["c1"] = check1(ss)
    out["c2"] = check2(ss)
    c37 = check3_7(ss)
    out["c3"], out["c7"] = c37["c3"], c37["c7"]
    out["c4"] = check4(ss)
    out["c5"] = check5(ss)
    out["c6"] = check6(ss, fold)
    out["stage1_overlap"] = stage1_overlap(ss)
    out["neighbor_bias"] = neighbor_bias(ss)
    stale = sum(not r.fresh for s in ss for r in s.rows)
    out["stale_share"] = round(stale / out["data"]["rows"], 4)
    out["fixed"] = dict(g2_offset=out["c3"]["g2_offset"], sinr_model=out["c6"]["chosen"],
                        weak_allow_pp=E.ALLOW["weak"], rsrp_allow_db=E.ALLOW["rsrp"], sinr_allow_db=E.ALLOW["sinr"])
    out["pass"] = dict(c1=out["c1"]["pass_"], c2=out["c2"]["pass_"], c5=out["c5"]["pass_"],
                       c6=out["c6"]["better_than_linear"])
    out["elapsed_s"] = round(time.time() - t0, 1)
    C.dump(OUT / "stage0.json", out)

    print(f"[데이터] {out['data']['sessions']}세션 {out['data']['rows']}행  잠금 세션 {len(out['data']['locked_sessions'])}개  stale {out['stale_share']:.1%}")
    c1 = out["c1"]["total"]
    print(f"① 실제 망 재현: {'통과' if out['c1']['pass_'] else '실패'}  HO {c1['env_ho']}/{c1['key_ho']}  핑퐁 {c1['env_pp']}/{c1['key_pp']}  (앱 플래그 HO {c1['app_ho']} 핑퐁 {c1['app_pp']})")
    print(f"② A3 = ho_review: {'통과' if out['c2']['pass_'] else '실패'}  {out['c2']['total']}")
    c3 = out["c3"]
    print(f"③ 이웃−서빙 차이 n={c3['n']} {c3['nbr_minus_serv']} 평균 {c3['mean']} → G2 보정값 {c3['g2_offset']} dB")
    print(f"④ 가시율 {out['c4']['visibility_after_ho']}  모두 보류 시 {out['c4']['hold_all']}")
    print(f"⑤ 누수 점검: {'통과' if out['c5']['pass_'] else '실패'} ({out['c5']['tested']}건)")
    for k, v in out["c6"]["models"].items():
        print(f"⑥ SINR {k:6s} 서빙 MAE {v['serving_mae']}  HO 직전→직후 MAE {v['handover_mae']} (n={v['n_handover']}, 주파수 간 {v['handover_mae_inter']})")
    print(f"   → 선택 {out['c6']['chosen']}")
    print(f"⑦ 주파수 간 {out['c7']['n_inter']}건 ({out['c7']['share']:.1%}) {out['c7']['serv_minus_nbr_by_pair']}")
    print(f"[1단계 시점 겹침] {out['stage1_overlap']}")
    nb = out["neighbor_bias"]
    print(f"[이웃 측정 편향] 원래 셀 서빙→이웃 {nb['source_nbr_after_minus_serv_before']}")
    print(f"   목표 셀 직전 두 행 변화 {nb['target_nbr_change_last_two_rows']}  HO 직전 목표 셀 여유 {nb['target_margin_before_ho']}")
    print(f"→ {OUT / 'stage0.json'}  ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()

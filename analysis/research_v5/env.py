"""5차 재생 환경 (4차 env.py를 다시 씀: 같은 규칙, 빠른 반복문 + 새 목표 정의).

5차에서 바뀐 것 (12/22 피드백 2-1, 근거 analysis_output/research_v5/goal.json):
- 불필요한 핸드오버(un) = ① 핑퐁: 30초 안에 떠난 셀로 되돌아옴  ② 약해진 이동: 새 셀에 머문 동안(최대 30초) 평균이 원래 셀보다 약함
  예전 정의(neg)는 '10초 안에 또 다른 셀로 감'과 '3 dB도 안 좋아짐'까지 셌는데, 그중 대부분은 실제로 신호가 좋아진 이동이었음(+3.9 dB) → 비교용으로만 함께 셈.
- 신호 변화(sig, ±) = 우리가 고른 셀 − 실제 망 서빙 셀 (dB 시간 평균, +면 망보다 좋음).
- 규칙(TTT) 타이머는 후보가 사라질 때만 초기화 (4차는 1초 간격 제한에 걸린 행에서도 초기화되는 버그가 있었음).

판단 순간(문맥)은 contexts.py가 미리 만들어 둔 번호(gid)로 찾는다: S1(같은 주파수 후보만), 보류 가정 G1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from common import PP_S, WEAK

GAMMA = 0.97
PEN_HO, PEN_PP, PEN_FORCED, PEN_UN = 1.0, 4.0, 3.0, 5.0
STAY_S, GAIN_DB, WIN_S = 10.0, 3.0, 30.0        # 예전 정의용
SCORE_DB = 0.2                                  # 최선 시점 고르기: 1 dB 손해 = 불필요한 핸드오버 감소 20%p (4차와 같음)
SIG_SCALE = 0.1
ALLOW = dict(weak=0.2, rsrp=1.0)
KEYS = ("ho", "pp", "un", "un_pp", "un_weak", "neg", "forced", "net", "policy", "decisions", "w", "rsrp_w", "serv_w",
        "weak_w", "serv_weak_w", "rloss_w", "ws", "sinr_w", "serv_sinr_w", "diff_w")


@dataclass
class Cfg:
    reward: str = "goal"        # goal 새 정의 | ho 기존(HO1+핑퐁4+강제3) | neg 새 정의 불필요만 | signal 신호만 | old 4차 combo(예전 정의) | goalho goal+HO마다 1
    w_sig: float = 1.0
    dec_s: float = 1.0
    gate: object = None         # gate(gid) → False면 이 순간은 묻지 않음(머묾)
    shape: object = None        # 옮기는 순간 바로 줄 벌점 확률 (gid → 0~1). 있으면 un 소급 벌점 대신 씀
    network: bool = False


class Ctx:
    __slots__ = ("gid", "t", "i", "cur", "b", "margin", "rsrq", "dwell", "ho30", "recent_b", "since", "act")


class View:
    """세션 하나를 빠르게 재생하기 위한 배열 묶음"""

    def __init__(self, s, ctx_rows, sinr_tab=None):
        R = s.rows
        self.name, self.act, self.n = s.name, s.act, len(R)
        self.t = [r.t for r in R]
        self.dt = [r.dt for r in R]
        self.sk = [r.sk for r in R]
        self.fresh = [r.fresh for r in R]
        self.v = [{k: x[0] for k, x in r.m.items()} for r in R]
        self.q = [{k: x[1] for k, x in r.m.items()} for r in R]
        self.sinr = [r.sinr for r in R]
        self.ctx = ctx_rows          # 행마다 None 또는 {cur: (gid, b, margin)}
        self.tab = sinr_tab
        self.inter = [False] + [R[i].sk[0] != R[i - 1].sk[0] for i in range(1, len(R))]
        self._neg, self._wk = {}, {}

    def old_small_gain(self, i, a, b):
        """예전 정의 ④: 옮긴 뒤 30초 평균 이득 < 3 dB (원래 셀이 절반 이상 보일 때)"""
        key = (i, a, b)
        r = self._neg.get(key)
        if r is None:
            t0, n, seen, g = self.t[i], 0, 0, []
            j = i
            while j < self.n and self.t[j] - t0 <= WIN_S:
                m = self.v[j]
                n += 1
                if a in m:
                    seen += 1
                    if b in m:
                        g.append(m[b] - m[a])
                j += 1
            r = bool(n and seen / n >= 0.5 and g and sum(g) / len(g) < GAIN_DB)
            self._neg[key] = r
        return r

    def weaker(self, i, i_end, a, b):
        """새 정의 ②: 새 셀 b에 머문 동안(i ~ i_end 앞, 최대 30초) 평균이 원래 셀 a보다 약함 (원래 셀이 절반 이상 보일 때)"""
        key = (i, i_end, a, b)
        r = self._wk.get(key)
        if r is None:
            t0, n, seen, g = self.t[i], 0, 0, 0.0
            c = 0
            for j in range(i, i_end):
                if self.t[j] - t0 > WIN_S:
                    break
                m = self.v[j]
                n += 1
                x = m.get(a)
                if x is not None:
                    seen += 1
                    y = m.get(b)
                    if y is not None:
                        g += y - x
                        c += 1
            r = bool(n and seen * 2 >= n and c and g < 0)
            self._wk[key] = r
        return r


def run(V, agent, cfg, collect=False, trace=None):
    """collect=True면 학습용 경험(obs, a, 비용4, dt, obs2, done, extra)만, False면 지표만 계산"""
    T = dict.fromkeys(KEYS, 0.0)
    n, t_, dt_, SK, fresh, VV, CT, inter = V.n, V.t, V.dt, V.sk, V.fresh, V.v, V.ctx, V.inter
    net, rew, dec_s, gate = cfg.network, cfg.reward, cfg.dec_s - 1e-6, cfg.gate
    lng = math.log(GAMMA)
    cur, left, moves, t_enter, last_dec = None, [], [], 0.0, -1e9
    pend, trans, hos = None, [], []
    use_un = rew in ("goal", "neg", "goalho") and cfg.shape is None
    use_old = rew == "old"
    sigw = {"goal": cfg.w_sig, "goalho": cfg.w_sig, "old": cfg.w_sig, "signal": 1.0}.get(rew, 0.0) * SIG_SCALE
    forced_pen = PEN_FORCED if rew in ("goal", "goalho", "old", "ho") else 0.0
    idle = getattr(agent, "idle", None)
    if agent is not None and hasattr(agent, "reset"):
        agent.reset(V)

    def flag(rec, why):
        if not rec["un"]:
            rec["un"] = True
            T["un"] += 1
            T["un_pp" if why == "pp" else "un_weak"] += 1
            if use_un and rec["c"] is not None:
                rec["c"][0] += rec["f"] * PEN_UN

    def flag_old(rec):
        if not rec["neg"]:
            rec["neg"] = True
            T["neg"] += 1
            if use_old and rec["c"] is not None:
                rec["c"][0] += rec["f"] * PEN_UN

    for i in range(n):
        t, sk, m = t_[i], SK[i], VV[i]
        if cur is None:
            cur, t_enter = sk, t
        new = kind = None
        if net:
            if sk != cur:
                new, kind = sk, "net"
        else:
            if inter[i] and cur[0] != sk[0]:
                new, kind = sk, "net"
            elif cur not in m:
                new, kind = sk, "forced"
            elif fresh[i]:
                e = CT[i]
                e = e.get(cur) if e is not None else None
                if e is None or (gate is not None and not gate(e[0])):
                    if idle is not None:
                        idle(i)
                elif t - last_dec >= dec_s:
                    c = Ctx()
                    c.gid, c.b, c.margin = e
                    c.t, c.i, c.cur, c.act = t, i, cur, V.act
                    c.rsrq = V.q[i][cur]
                    c.dwell = t - t_enter
                    c.ho30 = sum(1 for tm in moves if t - tm < PP_S)
                    c.since = PP_S
                    for k, ts in left:
                        if k == c.b and t - ts < c.since:
                            c.since = t - ts
                    c.recent_b = c.since < PP_S
                    a = agent.act(c)
                    last_dec = t
                    T["decisions"] += 1
                    if collect:
                        obs = agent.last_obs
                        if pend is not None:
                            trans.append((pend[0], pend[1], pend[2], t - pend[3], obs, False, pend[4]))
                        pend = (obs, a, np.zeros(4), t, agent.last_extra)
                    if trace is not None:
                        trace.append((i, t, cur, c.b, c.gid, a, c.margin, c.dwell, c.ho30, c.recent_b, sk))
                    if a == 1:
                        new, kind = c.b, "policy"
                        if collect and cfg.shape is not None:
                            pend[2][0] += PEN_UN * float(cfg.shape[c.gid])
        if new is not None and new != cur:
            pp = False
            for k, ts in left:
                if k == new and t - ts < PP_S:
                    pp = True
                    break
            T["ho"] += 1
            T["pp"] += pp
            T[kind] += 1
            if pend is not None:
                f = math.exp(lng * (t - pend[3]))
                if rew == "ho":
                    pend[2][0] += f * (PEN_HO + PEN_PP * pp + PEN_FORCED * (kind == "forced"))
                else:
                    if kind == "forced":
                        pend[2][0] += f * forced_pen
                    if rew == "goalho":
                        pend[2][0] += f * PEN_HO
            if hos:
                h = hos[-1]
                if V.weaker(h["i"], i, h["frm"], h["to"]):
                    flag(h, "weak")
                if t - h["t"] <= STAY_S and new != h["frm"]:
                    flag_old(h)
            if pp:
                for h in reversed(hos):
                    if h["frm"] == new and t - h["t"] < PP_S:
                        if h["un"] and not h.get("pp"):       # 이미 '약해짐'으로 셌으면 핑퐁으로 옮겨 셈 (합계는 그대로)
                            T["un_weak"] -= 1
                            T["un_pp"] += 1
                        flag(h, "pp")
                        h["pp"] = True
                        flag_old(h)
                        break
            rec = dict(t=t, i=i, frm=cur, to=new, un=False, neg=False, kind=kind,
                       c=pend[2] if pend is not None else None, f=f if pend is not None else 0.0)
            hos.append(rec)
            if (use_old or not collect) and V.old_small_gain(i, cur, new):
                flag_old(rec)
            left = [(cur, t)] + [x for x in left if t - x[1] < PP_S]
            moves = [x for x in moves if t - x < PP_S]
            moves.append(t)
            cur, t_enter = new, t
        if fresh[i]:
            rs = m.get(cur)
            if rs is not None:
                w, serv = dt_[i], m[sk]
                if collect:
                    if pend is not None and w > 0:
                        d = math.exp(lng * (t - pend[3])) * w
                        c0 = pend[2]
                        if rs != serv:
                            c0[0] += d * (serv - rs) * sigw
                            if serv > rs:
                                c0[2] += d * (serv - rs)
                        if rs <= WEAK:
                            c0[1] += d
                else:
                    T["w"] += w
                    T["rsrp_w"] += rs * w
                    T["serv_w"] += serv * w
                    if rs <= WEAK:
                        T["weak_w"] += w
                    if serv <= WEAK:
                        T["serv_weak_w"] += w
                    if serv > rs:
                        T["rloss_w"] += (serv - rs) * w
                    if cur != sk:
                        T["diff_w"] += w
                    ss = V.sinr[i]
                    if ss == ss:
                        cs = ss if cur == sk else (V.tab[i].get(cur, math.nan) if V.tab is not None else math.nan)
                        if cs == cs:
                            T["ws"] += w
                            T["sinr_w"] += cs * w
                            T["serv_sinr_w"] += ss * w
    if hos:
        h = hos[-1]
        if V.weaker(h["i"], n, h["frm"], h["to"]):
            flag(h, "weak")
    if collect and pend is not None:
        trans.append((pend[0], pend[1], pend[2], 0.0, None, True, pend[4]))
    if trace is not None:
        T["_hos"] = [(h["i"], h["t"], h["frm"], h["to"], h["un"], h["neg"], h.get("pp", False), h["kind"]) for h in hos]
    return T, trans


# ── 집계 ────────────────────────────────────────────────────────────────

def total(Ts):
    acc = dict.fromkeys(KEYS, 0.0)
    for T in Ts:
        for k in KEYS:
            acc[k] += T[k]
    return acc


def versus(T, B):
    """실제 망(B) 대비. sig = 평균 신호 변화(+면 망보다 좋음)"""
    w, ws = max(T["w"], 1e-9), max(T["ws"], 1e-9)
    red = lambda k: 1 - T[k] / max(B[k], 1)
    return dict(ho=T["ho"], pp=T["pp"], un=T["un"], neg=T["neg"], forced=T["forced"], decisions=T["decisions"],
                ho_red=red("ho"), pp_red=red("pp"), un_red=red("un"), neg_red=red("neg"),
                sig=(T["rsrp_w"] - T["serv_w"]) / w, sinr=(T["sinr_w"] - T["serv_sinr_w"]) / ws,
                weak_delta_pp=100 * (T["weak_w"] - T["serv_weak_w"]) / w, hinge=T["rloss_w"] / w,
                diff_share=T["diff_w"] / w, forced_share=T["forced"] / max(T["ho"], 1), hours=T["w"] / 3600)


def score(T, B, reward="goal"):
    """검증 묶음에서 최선 시점 고르기: (허용치 지킴, −위반량, 효용)"""
    v = versus(T, B)
    viol = max(v["weak_delta_pp"] - ALLOW["weak"], 0) / ALLOW["weak"] + max(-v["sig"] - ALLOW["rsrp"], 0) / ALLOW["rsrp"]
    if reward == "ho":
        base = B["ho"] + PEN_PP * B["pp"]
        u = 1 - (T["ho"] + PEN_PP * T["pp"]) / max(base, 1)
    elif reward == "neg":
        u = v["un_red"]
    elif reward == "signal":
        u = v["sig"]
    elif reward == "old":
        u = v["neg_red"] + SCORE_DB * v["sig"]
    else:
        u = v["un_red"] + SCORE_DB * v["sig"]
    return (viol <= 1e-12, -viol, u), v

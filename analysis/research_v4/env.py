"""재생 환경 (4차: 3차 env.py + 결정 간격 dec_s, 보상 combo).

4차 변경 (12/19):
- dec_s: 결정은 마지막 결정 뒤 dec_s초가 지난 행에서만 (새 데이터 0.5초 행 → 1초마다, 기존 5초 행 → 행마다).
- reward="combo": 부정적 핸드오버 벌점 PEN_NEG(소급) + 강제 이동 벌점 PEN_FORCED + 신호 비용 w_sig × (망 서빙 − 내 셀) dB·초 × SIG_SCALE.
  "부정적만" 방식에서 강제 이동이 공짜라 버티기를 배운 문제(research_v4.html 4번)를 막는다.

3차 설명: 이웃 값 보정은 common.Session에서 이미 들어가 있다.

측정 로그를 시간순으로 다시 돌리며 "이 순간 다르게 판단했다면?"을 계산한다.
- 이동 후보: 같은 주파수 최강 이웃이 지금 셀보다 A3_DB 이상 셀 때 (fresh 행에서만).
- 보류하면 원래 셀 신호를 이웃 목록의 같은 (EARFCN, PCI) 값으로 읽는다(보류 가정 G1·G2·G3).
- 원래 셀이 안 보이면 강제 이동(실제 망이 고른 셀로).
- S1: 같은 주파수 후보만 정책이 결정하고, 실제 망의 주파수 간 이동은 따라간다.
  S2: 0 보류 / 1 같은 주파수 최강 / 2 다른 주파수 후보 (실제 망의 주파수 간 이동도 따를지 고른다).
- 지표는 행이 아니라 '건'과 '초'로 센다. 보상 성분은 결정 시점부터 γ^(경과초)로 할인한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from common import A3_DB, PP_S, WEAK, band_of

GAMMA = 0.97                       # 초당 할인율 (반감기 약 23초)
PEN_HO, PEN_PP, PEN_FORCED = 1.0, 4.0, 3.0
# 12/01 보상 실험: 부정적 핸드오버(기존 망에서 불필요했던 핸드오버) 판정 — diag_combo_analyze.hindsight와 같은 기준
#   핑퐁(30초 안에 떠난 셀로 되돌아감) · 잠깐 들른 셀(10초 안에 또 다른 셀로) · 이득 작음(옮긴 뒤 30초 평균 새−원래 < 3 dB)
NEG_STAY_S, NEG_GAIN_DB, NEG_WIN_S = 10.0, 3.0, 30.0
PEN_NEG = 5.0                      # reward="neg"일 때 부정적 핸드오버 한 번의 벌점 (기존 핑퐁 1+4와 같은 크기)
COMBO_DB = 0.2                     # 4차 combo 최선 시점 고르기: 효용 = 부정적 HO 감소율 − 0.2 × 평균 RSRP 손해(dB)
SIG_SCALE = 0.1                    # reward="signal": (망 서빙 − 내 셀) dB·초 × 0.1 을 비용으로 (부호 그대로: 망보다 좋으면 보상)
TOT_KEYS = ("ho", "pp", "neg", "forced", "net", "policy", "decisions", "rows", "rsrp_sum",
            "w", "rsrp_w", "serv_w", "weak_w", "serv_weak_w", "rloss_w",
            "ws", "sinr_w", "serv_sinr_w", "sloss_w", "le0_w", "serv_le0_w", "ws_meas", "ws_est")


@dataclass
class EnvCfg:
    hold: str = "G1"            # G1 기본 | G2 보수 | G3 낙관
    g2_offset: float = 0.0      # G2: 이웃 측정값에서 빼는 값 (0단계 점검 ③에서 확정)
    g3_hold_s: float = 10.0     # G3: 안 보여도 마지막 값을 유지하는 시간
    space: str = "S1"           # S1 | S2
    follow_inter: bool = True   # S1에서 실제 망의 주파수 간 이동을 따름 (점검 ②에서는 False)
    a3_db: float = A3_DB
    gamma: float = GAMMA
    network: bool = False       # 실제 망 그대로 (기준선)
    pp_extra: float = PEN_PP    # 핑퐁 벌점 민감도 확인용 (2·8)
    sinr_pen: bool = False      # 3차: SINR 손실 벌점 (보조 실험에서만 켬)
    reward: str = "ho"          # "ho" 기존(HO 1 + 핑퐁 4 + 강제 3) | "neg" 부정적 핸드오버만 벌점 | "signal" 신호 세기만 | "combo" 4차
    dec_s: float = 1.0          # 4차: 결정 최소 간격 (초)
    w_sig: float = 1.0          # 4차 combo: 신호 비용 가중치
    gate: object = None         # 4차 ③ 예측 게이트: gate(ctx) → False면 그 후보로는 못 옮김 (후보가 없으면 결정 없음)
    neg_pred: object = None     # 4차 ③ 벌점 바로 주기(reward="combo_pred"): neg_pred(ctx) → 부정적 HO 확률

    def n_actions(self):
        return 3 if self.space == "S2" else 2


class Ctx:
    """결정 시점 정보. 판단 시점(행 i)까지의 값만 담는다."""
    __slots__ = ("sess", "i", "row", "t", "cur", "cur_val", "cur_sinr", "cur_meas", "b", "b_val", "margin",
                 "b2", "b2_val", "b2_sinr", "net_inter", "mask", "dwell", "ho30", "recent_b", "recent_b2",
                 "left", "sinr_row", "space")


def best_same(m: dict, cur):
    """같은 주파수에서 cur 말고 가장 센 셀 — ho_review.replay와 같은 동률 규칙(첫 번째 최대)"""
    best, bv = None, -1e9
    for k, v in m.items():
        if k != cur and k[0] == cur[0] and v[0] > bv:
            best, bv = k, v[0]
    return best


def best_other(m: dict, cur, sinr_row: dict):
    """다른 주파수 후보: 주파수별 최강 셀 중 추정 SINR이 가장 높은 셀"""
    per = {}
    for k, v in m.items():
        if k[0] == cur[0]:
            continue
        if k[0] not in per or v[0] > m[per[k[0]]][0]:
            per[k[0]] = k
    if not per:
        return None
    return max(per.values(), key=lambda k: (sinr_row.get(k, -99.0), m[k][0]))


def new_totals():
    return dict.fromkeys(TOT_KEYS, 0.0)


class Replay:
    def __init__(self, cfg: EnvCfg):
        self.cfg = cfg

    # 보류 가정에 따른 지금 셀 값
    def _value(self, r, cur, st):
        if cur == r.sk:
            v = r.m[cur]
            st["last"], st["seen"] = v, r.t
            return v
        h = self.cfg.hold
        if h == "G2" and not r.fresh:
            return None                      # 신선하지 않으면 남아 있다고 보지 않는다
        v = r.m.get(cur)
        if v is not None:
            st["last"], st["seen"] = v, r.t
            if h == "G2":
                return (v[0] - self.cfg.g2_offset, v[1], v[2])
            return v
        if h == "G3" and st["last"] is not None and r.t - st["seen"] <= self.cfg.g3_hold_s:
            return st["last"]
        return None

    def _sinr(self, r, i, cur, sinr_tab):
        if cur == r.sk and not math.isnan(r.sinr):
            return r.sinr, True
        if sinr_tab is None:
            return math.nan, False
        return sinr_tab[i].get(cur, math.nan), False

    def run(self, sess, agent=None, sinr_tab=None, collect=False, trace=None):
        cfg, g = self.cfg, self.cfg.gamma
        R = sess.rows
        cur, left, moves, t_enter = None, [], [], 0.0
        st = {"last": None, "seen": -1e9}
        T = new_totals()
        pend, trans = None, []
        hos = []                       # 이번 궤적의 핸드오버 기록 (부정적 판정용)
        last_dec = -1e9                # 4차: 마지막 결정 시각

        def flag(rec):
            if rec["neg"]:
                return
            rec["neg"] = True
            T["neg"] += 1
            if cfg.reward in ("neg", "combo") and rec["c"] is not None:
                rec["c"][0] += rec["f"] * PEN_NEG      # 그 핸드오버를 만든 결정의 비용에 소급해서 더함
        if agent is not None and hasattr(agent, "reset"):
            agent.reset(sess)
        for i, r in enumerate(R):
            t = r.t
            if cur is None:
                cur, t_enter = r.sk, t
            new = kind = None
            if cfg.network:
                if r.sk != cur:
                    new, kind = r.sk, "net"
            else:
                net_inter = i > 0 and r.sk[0] != R[i - 1].sk[0]
                val = self._value(r, cur, st)
                if cfg.space == "S1" and cfg.follow_inter and net_inter and r.sk != cur and cur[0] != r.sk[0]:
                    new, kind = r.sk, "net"
                elif val is None:
                    new, kind = r.sk, "forced"
                elif r.fresh:
                    ctx = (self._ctx(sess, i, r, cur, val, net_inter, left, moves, t_enter, sinr_tab)
                           if t - last_dec >= cfg.dec_s - 1e-6 else None)
                    if ctx is not None and cfg.gate is not None and ctx.mask[1] and not cfg.gate(ctx):
                        ctx.mask[1] = False
                        if not ctx.mask[1:].any():
                            ctx = None
                    if ctx is None:
                        if agent is not None and hasattr(agent, "idle"):
                            agent.idle(i)
                    else:
                        a = int(agent.act(ctx)) if agent is not None else 0
                        last_dec = t
                        if not ctx.mask[a]:
                            a = 0
                        T["decisions"] += 1
                        if collect:
                            obs = getattr(agent, "last_obs", None)
                            if pend is not None:
                                trans.append((pend["obs"], pend["mask"], pend["a"], pend["c"], t - pend["t0"],
                                              obs, ctx.mask, False, pend["extra"]))
                            pend = dict(obs=obs, mask=ctx.mask, a=a, t0=t, c=np.zeros(4),
                                        extra=getattr(agent, "last_extra", None))
                        if a == 1:
                            new, kind = ctx.b, "policy"
                            if collect and cfg.reward == "combo_pred" and pend is not None and cfg.neg_pred is not None:
                                pend["c"][0] += PEN_NEG * float(cfg.neg_pred(ctx))     # 옮기는 순간 예측 벌점
                        elif a == 2:
                            new, kind = ctx.b2, "policy"
            if new is not None and new != cur:
                pp = any(k == new and t - ts < PP_S for k, ts in left)
                T["ho"] += 1
                T["pp"] += pp
                T[kind] += 1
                if pend is not None and cfg.reward == "ho":
                    pen = PEN_HO + cfg.pp_extra * pp + PEN_FORCED * (kind == "forced")
                    pend["c"][0] += g ** (t - pend["t0"]) * pen
                elif pend is not None and cfg.reward in ("combo", "combo_pred") and kind == "forced":
                    pend["c"][0] += g ** (t - pend["t0"]) * PEN_FORCED
                # 부정적 핸드오버 판정 (보상 방식과 무관하게 셈)
                if hos and t - hos[-1]["t"] <= NEG_STAY_S and new != hos[-1]["frm"]:
                    flag(hos[-1])                                   # 직전에 들어온 셀을 10초 안에 또 떠남
                if pp:
                    back = next((h for h in reversed(hos) if h["frm"] == new and t - h["t"] < PP_S), None)
                    if back is not None:
                        flag(back)                                  # 그 셀을 떠났던 핸드오버가 핑퐁
                rec = dict(t=t, frm=cur, to=new, neg=False,
                           c=pend["c"] if pend is not None else None,
                           f=g ** (t - pend["t0"]) if pend is not None else 0.0)
                hos.append(rec)
                gains, a_seen, n = [], 0, 0
                for r2 in R[i:]:
                    if r2.t - t > NEG_WIN_S:
                        break
                    n += 1
                    if cur in r2.m:
                        a_seen += 1
                        if new in r2.m:
                            gains.append(r2.m[new][0] - r2.m[cur][0])
                if n and a_seen / n >= 0.5 and gains and np.mean(gains) < NEG_GAIN_DB:
                    flag(rec)
                left = [(cur, t)] + [(k, ts) for k, ts in left if t - ts < PP_S]
                moves.append(t)
                cur, t_enter = new, t
                st = {"last": None, "seen": -1e9}
            if trace is not None:          # 판단 장면 예시용: (시각, 우리 셀, 실제 망 셀, 우리 셀 값, 실제 서빙 값, 이번 행 이동 종류)
                vv = self._value(r, cur, dict(st))
                trace.append((t, cur, r.sk, vv[0] if vv else None, r.m[r.sk][0], kind if new is not None else None))
            if r.fresh:
                v = self._value(r, cur, st)
                if v is not None:
                    w, rs, serv = r.dt, v[0], r.m[r.sk][0]
                    T["rows"] += 1
                    T["rsrp_sum"] += rs
                    T["w"] += w
                    T["rsrp_w"] += rs * w
                    T["serv_w"] += serv * w
                    weak = w * (rs <= WEAK)
                    T["weak_w"] += weak
                    T["serv_weak_w"] += w * (serv <= WEAK)
                    rl = max(0.0, serv - rs) * w
                    T["rloss_w"] += rl
                    cs, meas = self._sinr(r, i, cur, sinr_tab)
                    sl = 0.0
                    if not math.isnan(cs) and not math.isnan(r.sinr):
                        T["ws"] += w
                        T["sinr_w"] += cs * w
                        T["serv_sinr_w"] += r.sinr * w
                        sl = max(0.0, r.sinr - cs) * w
                        T["sloss_w"] += sl
                        T["le0_w"] += w * (cs <= 0)
                        T["serv_le0_w"] += w * (r.sinr <= 0)
                        T["ws_meas" if meas else "ws_est"] += w
                    if pend is not None:
                        d = g ** (t - pend["t0"])
                        if cfg.reward == "signal":
                            pend["c"][0] += d * (serv - rs) * w * SIG_SCALE
                        elif cfg.reward in ("combo", "combo_pred"):
                            pend["c"][0] += d * (serv - rs) * w * SIG_SCALE * cfg.w_sig
                        pend["c"][1] += d * weak
                        pend["c"][2] += d * rl
                        pend["c"][3] += d * sl
        if collect and pend is not None:
            trans.append((pend["obs"], pend["mask"], pend["a"], pend["c"], 0.0, None, None, True, pend["extra"]))
        return T, trans

    def _ctx(self, sess, i, r, cur, val, net_inter, left, moves, t_enter, sinr_tab):
        cfg, m, t = self.cfg, r.m, r.t
        sinr_row = sinr_tab[i] if sinr_tab is not None else {}
        b = best_same(m, cur)
        margin = (m[b][0] - val[0]) if b is not None else -99.0
        ok1 = b is not None and margin >= cfg.a3_db
        b2, ok2 = None, False
        cs, meas = self._sinr(r, i, cur, sinr_tab)
        if cfg.space == "S2":
            if net_inter and r.sk[0] != cur[0]:
                b2, ok2 = r.sk, True
            else:
                b2 = best_other(m, cur, sinr_row)
                if b2 is not None:
                    s2 = sinr_row.get(b2, math.nan)
                    ok2 = (not math.isnan(s2)) and (math.isnan(cs) or s2 >= cs + 3.0)
        if not ok1 and not ok2:
            return None
        c = Ctx()
        c.sess, c.i, c.row, c.t, c.cur, c.cur_val = sess, i, r, t, cur, val
        c.cur_sinr, c.cur_meas = cs, meas
        c.b, c.b_val, c.margin = b, (m[b] if b is not None else None), margin
        c.b2, c.b2_val = b2, (m[b2] if b2 is not None else None)
        c.b2_sinr = sinr_row.get(b2, math.nan) if b2 is not None else math.nan
        c.net_inter = net_inter and r.sk[0] != cur[0]
        c.mask = np.array([True, ok1, ok2][: cfg.n_actions()])
        c.dwell = t - t_enter
        c.ho30 = sum(1 for tm in moves if t - tm < PP_S)
        c.recent_b = b is not None and any(k == b and t - ts < PP_S for k, ts in left)
        c.recent_b2 = b2 is not None and any(k == b2 and t - ts < PP_S for k, ts in left)
        c.left, c.sinr_row, c.space = left, sinr_row, cfg.space
        return c


# ── 집계 ────────────────────────────────────────────────────────────────

def add(acc, T):
    for k in TOT_KEYS:
        acc[k] = acc.get(k, 0.0) + T[k]
    return acc


def total(Ts):
    acc = new_totals()
    for T in Ts:
        add(acc, T)
    return acc


def versus(T, B):
    """실제 망(B) 대비 지표. 손실·약전계는 같은 행에서 짝지어 비교한다."""
    w, ws = max(T["w"], 1e-9), max(T["ws"], 1e-9)
    return dict(
        ho=T["ho"], pp=T["pp"], neg=T["neg"], forced=T["forced"], decisions=T["decisions"],
        ho_red=1 - T["ho"] / max(B["ho"], 1), pp_red=1 - T["pp"] / max(B["pp"], 1),
        neg_red=1 - T["neg"] / max(B["neg"], 1),
        weak_delta_pp=100 * (T["weak_w"] - T["serv_weak_w"]) / w,
        rsrp_loss=(T["serv_w"] - T["rsrp_w"]) / w,
        rsrp_loss_hinge=T["rloss_w"] / w,
        sinr_loss=(T["serv_sinr_w"] - T["sinr_w"]) / ws,
        sinr_le0_delta_pp=100 * (T["le0_w"] - T["serv_le0_w"]) / ws,
        sinr_est_share=T["ws_est"] / ws,
        weak_share=T["weak_w"] / w, mean_rsrp=T["rsrp_w"] / w,
        hours=T["w"] / 3600,
    )


# 제약 허용치 (6절): 약전계 증가 %p, RSRP 손실 dB, SINR 손실 dB
ALLOW = dict(weak=0.2, rsrp=1.0, sinr=1.0)


def objective(v: dict, space="S1", allow=ALLOW, pp_w=PEN_PP):
    """모든 정책·규칙 공통 선택 기준(사전 선언): 허용치를 지킨 것 중 HO + 4×핑퐁 감소가 큰 것.
    반환값은 클수록 좋다: (허용 여부, -위반량, 효용)"""
    viol = max(v["weak_delta_pp"] - allow["weak"], 0) / allow["weak"]
    if space == "S1":
        viol += max(v["rsrp_loss"] - allow["rsrp"], 0) / allow["rsrp"]
    else:
        viol += max(v["sinr_loss"] - allow["sinr"], 0) / allow["sinr"]
    util = v["_util"] if "_util" in v else None
    return viol <= 1e-12, -viol, util


def utility(T, B, pp_w=PEN_PP):
    """HO + 4×핑퐁 벌점의 실제 망 대비 감소율"""
    base = B["ho"] + pp_w * B["pp"]
    return 1 - (T["ho"] + pp_w * T["pp"]) / max(base, 1)


def score(T, B, space="S1", allow=ALLOW, reward="ho"):
    """검증 묶음에서 최선 시점 고르기. 보상 방식에 맞춰 효용을 바꾼다:
    ho → HO+4×핑퐁 감소율 | neg → 부정적 핸드오버 감소율 | signal → 망 대비 평균 RSRP 이득"""
    v = versus(T, B)
    if reward == "neg":
        v["_util"] = v["neg_red"]
    elif reward in ("combo", "combo_pred"):            # 4차 사전 선언: 1 dB 손해 = 부정적 핸드오버 감소 20%p
        v["_util"] = v["neg_red"] - COMBO_DB * v["rsrp_loss"]
    elif reward == "signal":
        v["_util"] = -v["rsrp_loss"]
    else:
        v["_util"] = utility(T, B)
    return objective(v, space, allow), v

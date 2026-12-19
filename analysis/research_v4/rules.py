"""규칙 기준선 (5절 3단계 기준선 사다리, 5-1절 자동 최적화).

- 고정 A3: 후보(이웃이 3 dB 이상 셈)가 생기면 바로 옮긴다. 손대지 않는 표준 기준.
- 자동 최적 규칙: 추가 히스테리시스·TTT(초)·최근 떠난 셀 추가 dB를 이동수단별로, RSRQ 하한은 쓸지 말지까지
  Optuna가 학습 세션에서 찾는다. 선택 기준은 정책과 같은 env.score.
"""
from __future__ import annotations

import math

import numpy as np

from common import ACTS


class RuleAgent:
    """params:
      extra[act]  : A3 후보 기준(3 dB) 위에 더 요구하는 dB
      ttt[act]    : 조건이 유지돼야 하는 시간(초). 0이면 즉시
      recent[act] : 후보가 최근 30초 안에 떠난 셀이면 추가로 요구하는 dB
      rsrq_floor  : None이면 미사용. 값이 있으면 지금 셀 RSRQ가 이 값 이하일 때만 이동 고려
      S2 전용: follow_net(실제 망 주파수 간 이동 따름), sinr_floor(지금 SINR이 이 값 미만일 때만 다른 주파수로),
               other_rsrq_min(다른 대역 후보 RSRQ 하한)
    """

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.extra = p.get("extra", {a: 0.0 for a in ACTS})
        self.ttt = p.get("ttt", {a: 0.0 for a in ACTS})
        self.recent = p.get("recent", {a: 0.0 for a in ACTS})
        self.rsrq_floor = p.get("rsrq_floor")
        self.follow_net = p.get("follow_net", True)
        self.sinr_floor = p.get("sinr_floor", -99.0)
        self.other_rsrq_min = p.get("other_rsrq_min", -99.0)
        self.params = p
        self.reset(None)

    def reset(self, sess):
        self.act_name = sess.act if sess is not None else "car"
        self.cand, self.t_first = None, None

    def idle(self, i):
        self.cand, self.t_first = None, None

    def act(self, c):
        a, an = 0, self.act_name
        if c.mask[1]:
            need = 3.0 + self.extra[an] + (self.recent[an] if c.recent_b else 0.0)
            rq = c.cur_val[1]
            gate = self.rsrq_floor is None or math.isnan(rq) or rq <= self.rsrq_floor
            if c.margin >= need and gate:
                if self.cand != c.b:
                    self.cand, self.t_first = c.b, c.t
                if c.t - self.t_first >= self.ttt[an]:
                    a = 1
            else:
                self.cand, self.t_first = None, None
        if a == 0 and len(c.mask) > 2 and c.mask[2]:
            if c.net_inter:
                a = 2 if self.follow_net else 0
            else:
                rq2 = c.b2_val[1] if c.b2_val is not None else math.nan
                low = math.isnan(c.cur_sinr) or c.cur_sinr < self.sinr_floor
                if low and (math.isnan(rq2) or rq2 >= self.other_rsrq_min):
                    a = 2
        if a:
            self.cand, self.t_first = None, None
        return a


def a3_fixed():
    return RuleAgent({})


def suggest_rule(trial, space="S1", extra_lo=0.0):
    """extra_lo<0이면 3 dB보다 일찍 옮기는 규칙도 탐색 (후보 기준을 푼 실행)"""
    p = dict(extra={}, ttt={}, recent={})
    for a in ACTS:
        p["extra"][a] = trial.suggest_float(f"extra_{a}", extra_lo, 10.0)
        p["ttt"][a] = trial.suggest_float(f"ttt_{a}", 0.0, 15.0)
        p["recent"][a] = trial.suggest_float(f"recent_{a}", 0.0, 10.0)
    if trial.suggest_categorical("use_rsrq", [False, True]):
        p["rsrq_floor"] = trial.suggest_float("rsrq_floor", -20.0, -5.0)
    if space == "S2":
        p["follow_net"] = trial.suggest_categorical("follow_net", [True, False])
        p["sinr_floor"] = trial.suggest_float("sinr_floor", -10.0, 20.0)
        p["other_rsrq_min"] = trial.suggest_float("other_rsrq_min", -20.0, -5.0)
    return p

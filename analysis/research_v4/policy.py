"""3차 3단계 판단 모델: Double DQN · PPO · SAC(선택지가 몇 개뿐인 경우용) + 자동 벌점 조정 (구조도 11·11-3절).
(표 Q-learning·직접 읽기 E는 2차 코드에서 넘어온 것으로 3차 실험에는 쓰지 않음)

입력 구성 (7절): A 현재만 / B +신호 예측 / C +위험 확률 / D +둘 다 / E 시퀀스 직접 읽기(예측 단계 없음)
보상: −(HO 1 + 핑퐁 4 + 강제 3) − λ약·약전계초 − λRSRP·손실dB초 − λSINR·손실dB초, γ=0.97/초.
λ는 0에서 시작해 에폭마다 검증 세션의 제약 지표로 조정한다: λ ← max(0, λ + η(측정값 − 허용치)).
최종 체크포인트: 검증에서 허용치를 지킨 것 중 HO+4×핑퐁 감소가 가장 큰 것 (env.score, 모든 정책 공통).
"""
from __future__ import annotations

import copy
import math
import pickle
import time

import numpy as np

import common as C
import env as E
import features as F
from common import ACTS, BANDS, band_of

ETA = dict(weak=0.05, rsrp=0.01, sinr=0.01)     # 라그랑주 조정 보폭 (고정)


# ── 예측값 공급기 (안 본 데이터 원칙, 8절) ───────────────────────────────────

class Bank:
    """세션별로 쓸 예측 모델: 그 세션의 학습 묶음 j를 빼고 학습한 모델(oof[j]), 평가 세션은 바깥 모델."""

    def __init__(self, stage, name, k, fold, pred_dir=None):
        import run_predictors as RP
        p = RP.model_path(stage, name, k)
        with open(p, "rb") as fp:
            d = pickle.load(fp)
        self.stage, self.name, self.fold = stage, name, fold
        self.outer, self.oof = d["outer"], d["oof"]
        self.cache = {}

    def model_for(self, sess_name):
        return self.oof.get(self.fold[sess_name], self.outer)

    def __call__(self, c):
        s = c.sess
        if self.stage == 2:
            key = (s.name, c.i, c.cur, c.b)
        else:
            tr = F.traj_from_ctx(c)
            key = (s.name, c.i, c.cur, c.b, round(tr[0]), tr[1], tr[2], round(tr[3]))
        v = self.cache.get(key)
        if v is None:
            if self.stage == 2:
                if c.b is None:
                    v = (0.0, 0.0)
                else:
                    tab, seq = F.decision_features(s, c.i, c.cur, c.b, None, c.sinr_row)
                    pr = np.asarray(self.model_for(s.name).predict(tab[None], seq[None]), float).reshape(-1)
                    v = tuple(float(x) if math.isfinite(x) else 0.0 for x in pr[:2])
            else:
                tab, seq = F.decision_features(s, c.i, c.cur, c.b, F.traj_from_ctx(c), c.sinr_row)
                v = float(self.model_for(s.name).predict(tab[None], seq[None])[0])
                if not math.isfinite(v):
                    v = 0.0
            self.cache[key] = v
        return v


# ── 관측 벡터 ─────────────────────────────────────────────────────────────

def _n(x, a, b, fill=0.0):
    return fill if x is None or (isinstance(x, float) and math.isnan(x)) else (x - a) / b


# 12/01 이슈 ⑥: 입력 빼기 실험. RV3_DROP="other_band,act,speed"처럼 주면 해당 칸을 0으로 지운다(차원은 그대로).
# 기본(빈 값)이면 아무것도 안 바뀐다.
DROP_GROUPS = {"other_band": range(11, 23), "act": range(28, 33), "speed": range(33, 35), "band": range(8, 11)}   # 4차: 이동수단 5개
DROP_IDX = sorted({i for g in filter(None, __import__("os").environ.get("RV3_DROP", "").split(",")) for i in DROP_GROUPS[g]})


def obs_vector(c, risk=None, signal=None, seq=False, tgt=None):
    r = c.row
    cv, bv = c.cur_val, c.b_val
    o = [_n(cv[0], -90, 20), _n(cv[1], -12, 6), _n(c.cur_sinr, 0, 10), float(math.isnan(c.cur_sinr)), float(c.cur_meas),
         _n(c.margin if bv is not None else math.nan, 0, 10), _n(bv[1] if bv else math.nan, -12, 6),
         sum(1 for k in r.m if k[0] == c.cur[0] and k != c.cur) / 10]
    cb = band_of(c.cur[0])
    o += [float(cb == b) for b in BANDS]
    for band in BANDS:
        ks = [k for k in r.m if band_of(k[0]) == band and k[0] != c.cur[0]]
        if ks:
            k = max(ks, key=lambda k: r.m[k][0])
            o += [1.0, _n(r.m[k][0], -90, 20), _n(r.m[k][1], -12, 6), _n(c.sinr_row.get(k, math.nan), 0, 10)]
        else:
            o += [0.0, 0.0, 0.0, 0.0]
    since = min((c.t - ts for k, ts in c.left if k == c.b), default=C.PP_S)
    o += [min(c.dwell, 300) / 60, c.ho30 / 5, float(c.recent_b), since / C.PP_S, min(r.age, 30) / 10]
    o += [float(c.sess.act == a) for a in ACTS]
    o += [_n(r.speed, 0, 30), float(math.isnan(r.speed))]
    o += [float(getattr(c.sess, "era", "old") == "new")]     # 4차: 새 데이터(1초 이하 행)인지
    b2 = c.b2_val
    o += [float(b2 is not None), _n(b2[0] if b2 else math.nan, -90, 20), _n(b2[1] if b2 else math.nan, -12, 6),
          _n(c.b2_sinr, 0, 10), float(c.net_inter), float(c.recent_b2)]
    if risk is not None:
        o.append(risk)
    if signal is not None:      # 2단계: 10초 뒤 내 셀 변화, 후보 변화, 10초 뒤 (후보 − 나) 차이
        d_cur, d_cand = signal
        m_now = c.margin if (bv is not None and math.isfinite(c.margin)) else 0.0
        o += [d_cur / 10, d_cand / 10, (m_now + d_cand - d_cur) / 10]
    if tgt is not None:         # 4차 ②: 목표 맞춘 예측 (부정적 HO 확률, 30초 평균 이득/10, 지금 셀 사라질 확률)
        o += [tgt[0], tgt[1] / 10, tgt[2]]
    o = np.array(o, np.float32)
    if DROP_IDX:
        o[DROP_IDX] = 0.0
    if seq:
        _, q = F.decision_features(c.sess, c.i, c.cur, c.b, None, c.sinr_row)
        o = np.concatenate([o, q.ravel()])
    return o


def static_dim(risk, signal, tgt=False):
    return 40 + (len(ACTS) - 4) + 1 + int(risk) + 3 * int(signal) + 3 * int(tgt)     # 4차: 이동수단 KTX(+1), 새 데이터 표시(+1)


# ── 신경망 ───────────────────────────────────────────────────────────────

def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def build_net(n_in, n_out, hidden, seq=False, n_static=None, two_heads=False):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = seq
            d = n_in
            if seq:
                self.ns = n_static
                self.rnn = nn.GRU(F.SEQ_F, 32, batch_first=True)
                d = n_static + 32
            self.body = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.out = nn.Linear(hidden, n_out)
            self.v = nn.Linear(hidden, 1) if two_heads else None

        def forward(self, x):
            if self.seq:
                st, q = x[:, : self.ns], x[:, self.ns:].reshape(len(x), F.SEQ_LEN, F.SEQ_F)
                o, _ = self.rnn(q)
                x = torch.cat([st, o[:, -1]], 1)
            h = self.body(x)
            if self.v is not None:
                return self.out(h), self.v(h).squeeze(1)
            return self.out(h)
    return Net()


class OracleSignal:
    """4차 진단 ① (12/19): 예측값 대신 실제 미래 값(답)을 넣는다 — 예측이 완벽할 때의 상한선.
    반환 형식은 2단계 예측 Bank와 같음: (h초 뒤 지금 셀 변화, h초 뒤 후보 변화) dB. 값이 없으면 0."""

    def __init__(self, h):
        self.h, self.cache = h, {}

    def __call__(self, c):
        key = (c.sess.name, c.i, c.cur, c.b)
        v = self.cache.get(key)
        if v is None:
            if c.b is None:
                v = (0.0, 0.0)
            else:
                d1, d2 = F.future_delta(c.sess, c.i, c.cur, self.h), F.future_delta(c.sess, c.i, c.b, self.h)
                v = (0.0 if not math.isfinite(d1) else float(d1), 0.0 if not math.isfinite(d2) else float(d2))
            self.cache[key] = v
        return v


class InputSpec:
    """정책이 보는 입력: 위험 확률(Bank), 신호 예측(Bank), 시퀀스(E)"""

    def __init__(self, risk_bank=None, signal_bank=None, seq=False, tgt_bank=None):
        self.risk, self.signal, self.seq, self.tgt = risk_bank, signal_bank, seq, tgt_bank

    def __call__(self, c):
        return obs_vector(c, self.risk(c) if self.risk else None, self.signal(c) if self.signal else None, self.seq,
                          self.tgt(c) if self.tgt else None)

    def dim(self):
        d = static_dim(self.risk is not None, self.signal is not None, self.tgt is not None)
        return d + (F.SEQ_LEN * F.SEQ_F if self.seq else 0)

    def n_static(self):
        return static_dim(self.risk is not None, self.signal is not None, self.tgt is not None)


def _masked(logits, mask):
    torch = _torch()
    return logits.masked_fill(~mask, -1e9)


class DQNAgent:
    def __init__(self, spec, n_act, hp, seed):
        torch = _torch()
        torch.manual_seed(seed)
        self.spec, self.n_act, self.hp = spec, n_act, hp
        self.q = build_net(spec.dim(), n_act, hp["hidden"], spec.seq, spec.n_static())
        self.qt = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=hp["lr"])
        self.rng = np.random.default_rng(seed)
        self.eps, self.train = 1.0, True
        self.buf, self.cap = [], 50_000
        self.updates = 0

    def act(self, c):
        torch = _torch()
        o = self.spec(c)
        self.last_obs, self.last_extra = o, None
        valid = np.where(c.mask)[0]
        if self.train and self.rng.random() < self.eps:
            return int(self.rng.choice(valid))
        with torch.no_grad():
            q = self.q(torch.tensor(o[None]))[0].numpy()
        q[~c.mask] = -1e18
        return int(np.argmax(q))

    def observe(self, trans):
        for t in trans:
            self.buf.append(t)
        if len(self.buf) > self.cap:
            self.buf = self.buf[-self.cap:]

    def update(self, lam, n_updates, gamma, batch=128):
        torch = _torch()
        if len(self.buf) < batch:
            return
        n_obs = len(self.buf[0][0])
        for _ in range(n_updates):
            idx = self.rng.integers(0, len(self.buf), batch)
            B = [self.buf[i] for i in idx]
            o = torch.tensor(np.stack([b[0] for b in B]))
            m_ = torch.tensor(np.stack([b[1] for b in B]))
            a = torch.tensor([b[2] for b in B])
            comp = np.stack([b[3] for b in B])
            r = torch.tensor(-(comp[:, 0] + lam[0] * comp[:, 1] + lam[1] * comp[:, 2] + lam[2] * comp[:, 3]), dtype=torch.float32)
            done = torch.tensor([float(b[7]) for b in B])
            disc = torch.tensor([gamma ** b[4] for b in B], dtype=torch.float32)
            o2 = torch.tensor(np.stack([b[5] if b[5] is not None else np.zeros(n_obs, np.float32) for b in B]))
            m2 = torch.tensor(np.stack([b[6] if b[6] is not None else np.ones(self.n_act, bool) for b in B]))
            with torch.no_grad():
                a2 = _masked(self.q(o2), m2).argmax(1)
                y = r + (1 - done) * disc * self.qt(o2).gather(1, a2[:, None]).squeeze(1)
            qsa = self.q(o).gather(1, a[:, None]).squeeze(1)
            loss = torch.nn.functional.huber_loss(qsa, y)
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
            self.opt.step()
            with torch.no_grad():
                for p, pt in zip(self.q.parameters(), self.qt.parameters()):
                    pt.mul_(0.99).add_(0.01 * p)
            self.updates += 1

    def state(self):
        return copy.deepcopy(self.q.state_dict())

    def load(self, st):
        self.q.load_state_dict(st)


class PPOAgent:
    def __init__(self, spec, n_act, hp, seed):
        torch = _torch()
        torch.manual_seed(seed)
        self.spec, self.n_act, self.hp = spec, n_act, hp
        self.net = build_net(spec.dim(), n_act, hp["hidden"], spec.seq, spec.n_static(), two_heads=True)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=hp["lr"])
        self.rng = np.random.default_rng(seed)
        self.train = True
        self.updates = 0
        self.roll = []

    def act(self, c):
        torch = _torch()
        o = self.spec(c)
        with torch.no_grad():
            lg, v = self.net(torch.tensor(o[None]))
        lg = lg[0].numpy().astype(np.float64)
        lg[~c.mask] = -1e9
        p = np.exp(lg - lg.max())
        p /= p.sum()
        a = int(self.rng.choice(len(p), p=p)) if self.train else int(np.argmax(p))
        self.last_obs, self.last_extra = o, (float(np.log(p[a] + 1e-12)), float(v[0]))
        return a

    def observe(self, trans):
        self.roll.append(trans)

    def update(self, lam, gamma, epochs=4, mb=256, clip=0.2, gae=0.95):
        torch = _torch()
        O, M, A, LP, ADV, RET = [], [], [], [], [], []
        for ep in self.roll:
            if not ep:
                continue
            n = len(ep)
            r = np.array([-(t[3][0] + lam[0] * t[3][1] + lam[1] * t[3][2] + lam[2] * t[3][3]) for t in ep])
            v = np.array([t[8][1] for t in ep])
            disc = np.array([gamma ** t[4] for t in ep])
            done = np.array([t[7] for t in ep], float)
            v_next = np.append(v[1:], 0.0)
            delta = r + (1 - done) * disc * v_next - v
            adv = np.zeros(n)
            run = 0.0
            for i in range(n - 1, -1, -1):
                run = delta[i] + (1 - done[i]) * disc[i] * gae * run
                adv[i] = run
            O += [t[0] for t in ep]
            M += [t[1] for t in ep]
            A += [t[2] for t in ep]
            LP += [t[8][0] for t in ep]
            ADV += adv.tolist()
            RET += (adv + v).tolist()
        self.roll = []
        if len(O) < 2:
            return
        O = torch.tensor(np.stack(O))
        M = torch.tensor(np.stack(M))
        A = torch.tensor(A)
        LP = torch.tensor(LP, dtype=torch.float32)
        ADV = torch.tensor(ADV, dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        RET = torch.tensor(RET, dtype=torch.float32)
        n = len(O)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, mb):
                b = perm[s:s + mb]
                lg, v = self.net(O[b])
                lg = _masked(lg, M[b])
                logp_all = torch.log_softmax(lg, 1)
                lp = logp_all.gather(1, A[b][:, None]).squeeze(1)
                ratio = torch.exp(lp - LP[b])
                s1 = ratio * ADV[b]
                s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * ADV[b]
                pa = torch.softmax(lg, 1)
                ent = -(pa * logp_all.clamp(min=-30)).sum(1).mean()
                loss = -torch.min(s1, s2).mean() + 0.5 * ((v - RET[b]) ** 2).mean() - 0.01 * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                self.updates += 1

    def state(self):
        return copy.deepcopy(self.net.state_dict())

    def load(self, st):
        self.net.load_state_dict(st)


class SACAgent:
    """SAC (선택지가 몇 개뿐인 경우용 버전). 행동 확률(정책)과 행동별 점수(Q 두 개)를 함께 배우고,
    지난 경험을 다시 쓴다(DQN처럼). '덜 해 본 선택도 해 보게' 하는 보너스(엔트로피) 크기 α는 자동 조절."""

    def __init__(self, spec, n_act, hp, seed):
        torch = _torch()
        torch.manual_seed(seed)
        self.spec, self.n_act, self.hp = spec, n_act, hp
        mk = lambda: build_net(spec.dim(), n_act, hp["hidden"], spec.seq, spec.n_static())
        self.pi, self.q1, self.q2 = mk(), mk(), mk()
        self.q1t, self.q2t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=hp["lr"])
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=hp["lr"])
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.opt_a = torch.optim.Adam([self.log_alpha], lr=hp["lr"])
        self.rng = np.random.default_rng(seed)
        self.train = True
        self.buf, self.cap = [], 50_000
        self.updates = 0

    def act(self, c):
        torch = _torch()
        o = self.spec(c)
        self.last_obs, self.last_extra = o, None
        with torch.no_grad():
            lg = self.pi(torch.tensor(o[None]))[0].numpy().astype(np.float64)
        lg[~c.mask] = -1e9
        p = np.exp(lg - lg.max())
        p /= p.sum()
        return int(self.rng.choice(len(p), p=p)) if self.train else int(np.argmax(p))

    def observe(self, trans):
        for t in trans:
            self.buf.append(t)
        if len(self.buf) > self.cap:
            self.buf = self.buf[-self.cap:]

    def update(self, lam, n_updates, gamma, batch=128):
        torch = _torch()
        if len(self.buf) < batch:
            return
        n_obs = len(self.buf[0][0])
        for _ in range(n_updates):
            idx = self.rng.integers(0, len(self.buf), batch)
            B = [self.buf[i] for i in idx]
            o = torch.tensor(np.stack([b[0] for b in B]))
            m_ = torch.tensor(np.stack([b[1] for b in B]))
            a = torch.tensor([b[2] for b in B])
            comp = np.stack([b[3] for b in B])
            r = torch.tensor(-(comp[:, 0] + lam[0] * comp[:, 1] + lam[1] * comp[:, 2] + lam[2] * comp[:, 3]), dtype=torch.float32)
            done = torch.tensor([float(b[7]) for b in B])
            disc = torch.tensor([gamma ** b[4] for b in B], dtype=torch.float32)
            o2 = torch.tensor(np.stack([b[5] if b[5] is not None else np.zeros(n_obs, np.float32) for b in B]))
            m2 = torch.tensor(np.stack([b[6] if b[6] is not None else np.ones(self.n_act, bool) for b in B]))
            alpha = self.log_alpha.exp().detach()
            with torch.no_grad():
                lp2 = torch.log_softmax(_masked(self.pi(o2), m2), 1)
                p2 = lp2.exp()
                qn = torch.min(self.q1t(o2), self.q2t(o2))
                v2 = (p2 * (qn - alpha * lp2.clamp(min=-30))).masked_fill(~m2, 0).sum(1)
                y = r + (1 - done) * disc * v2
            q1 = self.q1(o).gather(1, a[:, None]).squeeze(1)
            q2 = self.q2(o).gather(1, a[:, None]).squeeze(1)
            lq = torch.nn.functional.huber_loss(q1, y) + torch.nn.functional.huber_loss(q2, y)
            self.opt_q.zero_grad()
            lq.backward()
            torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 10.0)
            self.opt_q.step()
            lp = torch.log_softmax(_masked(self.pi(o), m_), 1)
            p = lp.exp()
            with torch.no_grad():
                qm = torch.min(self.q1(o), self.q2(o))
            lpi = (p * (alpha * lp.clamp(min=-30) - qm)).masked_fill(~m_, 0).sum(1).mean()
            self.opt_pi.zero_grad()
            lpi.backward()
            torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 10.0)
            self.opt_pi.step()
            n_valid = m_.float().sum(1).clamp(min=1)
            target_ent = (0.6 * torch.log(n_valid)).detach()
            ent = -(p.detach() * lp.detach().clamp(min=-30)).masked_fill(~m_, 0).sum(1)
            la = -(self.log_alpha * (target_ent - ent)).mean()
            self.opt_a.zero_grad()
            la.backward()
            self.opt_a.step()
            with torch.no_grad():
                for q, qt in ((self.q1, self.q1t), (self.q2, self.q2t)):
                    for pp, pt in zip(q.parameters(), qt.parameters()):
                        pt.mul_(0.99).add_(0.01 * pp)
            self.updates += 1

    def state(self):
        return copy.deepcopy(self.pi.state_dict())

    def load(self, st):
        self.pi.load_state_dict(st)


# ── 표 Q-learning (기준선) ─────────────────────────────────────────────────

class TableQAgent:
    """상태: 여유 dB · 머문 시간 · 최근 30초 이동 수 (+ 선택: 핑퐁 위험 3칸). 칸 경계는 학습 데이터 분위수."""

    def __init__(self, n_act, edges: dict, alpha, eps, seed, risk_bank=None):
        self.n_act, self.edges, self.alpha, self.eps0 = n_act, edges, alpha, eps
        self.eps, self.train = eps, True
        self.rng = np.random.default_rng(seed)
        self.risk = risk_bank
        self.Q = {}
        self.updates = 0

    def key(self, c):
        k = (int(np.searchsorted(self.edges["margin"], c.margin)), int(np.searchsorted(self.edges["dwell"], c.dwell)),
             int(np.searchsorted(self.edges["ho30"], c.ho30)), int(c.recent_b))
        if self.risk is not None:
            k += (int(np.searchsorted(self.edges["risk"], self.risk(c))),)
        if self.n_act == 3:
            k += (int(c.mask[1]), int(c.mask[2]), int(c.net_inter))
        return k

    def act(self, c):
        k = self.key(c)
        self.last_obs, self.last_extra = k, None
        q = self.Q.setdefault(k, np.zeros(self.n_act))
        valid = np.where(c.mask)[0]
        if self.train and self.rng.random() < self.eps:
            return int(self.rng.choice(valid))
        qq = q.copy()
        qq[~c.mask] = -1e18
        return int(np.argmax(qq))

    def learn(self, trans, lam, gamma):
        for o, m, a, comp, dt, o2, m2, done, _ in trans:
            r = -(comp[0] + lam[0] * comp[1] + lam[1] * comp[2] + lam[2] * comp[3])
            q = self.Q.setdefault(o, np.zeros(self.n_act))
            nxt = 0.0
            if not done and o2 is not None:
                q2 = self.Q.setdefault(o2, np.zeros(self.n_act)).copy()
                q2[~m2] = -1e18
                nxt = gamma ** dt * float(q2.max())
            q[a] += self.alpha * (r + nxt - q[a])
            self.updates += 1

    def state(self):
        return copy.deepcopy(self.Q)

    def load(self, st):
        self.Q = st


def quantile_edges(values, n_bins):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0 or n_bins <= 1:
        return np.array([])
    return np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]))


# ── 학습·평가 루프 ─────────────────────────────────────────────────────────

class Ctxs:
    """기준 궤적(고정 A3)에서 결정 시점 값을 모아 표 Q 칸 경계를 정한다"""
    def __init__(self, risk=None):
        self.vals = dict(margin=[], dwell=[], ho30=[], risk=[])
        self.risk = risk

    def act(self, c):
        self.vals["margin"].append(c.margin)
        self.vals["dwell"].append(c.dwell)
        self.vals["ho30"].append(c.ho30)
        if self.risk is not None:
            self.vals["risk"].append(self.risk(c))
        return 1 if (c.mask[1] and c.margin >= C.A3_DB) else 0


def evaluate(agent, sessions, cfg, tabs):
    if hasattr(agent, "train"):
        agent.train = False
    rep = E.Replay(cfg)
    out = {s.name: rep.run(s, agent, tabs[s.name])[0] for s in sessions}
    if hasattr(agent, "train"):
        agent.train = True
    return out


def network_totals(sessions, cfg, tabs):
    rep = E.Replay(E.EnvCfg(network=True, space=cfg.space))
    return {s.name: rep.run(s, None, tabs[s.name])[0] for s in sessions}


def _constraints(v, space):
    return dict(weak=v["weak_delta_pp"], rsrp=v["rsrp_loss"] if space == "S1" else 0.0, sinr=v["sinr_loss"])


def lagrange_step(lam, v, space, allow=E.ALLOW, eta=ETA, sinr_pen=False):
    """벌점 크기 자동 조절: 허용선을 넘으면 올리고 지키면 내림(0 아래로는 안 감).
    3차: SINR 벌점은 보조 실험(sinr_pen=True)에서만 켬. S2에서는 RSRP 대신 SINR로 지킨다(2차와 같음)."""
    c = _constraints(v, space)
    lw = max(0.0, lam[0] + eta["weak"] * (c["weak"] - allow["weak"]))
    lr = max(0.0, lam[1] + eta["rsrp"] * (c["rsrp"] - allow["rsrp"])) if space == "S1" else 0.0
    use_s = sinr_pen or space == "S2"
    ls = max(0.0, lam[2] + eta["sinr"] * (c["sinr"] - allow["sinr"])) if use_s else 0.0
    return [lw, lr, ls]


def better(a, b):
    """objective 튜플 비교: (허용, -위반, 효용)"""
    if b is None:
        return True
    return (a[0], a[1], a[2]) > (b[0], b[1], b[2])


def train_policy(kind, spec, cfg, train_ss, val_ss, tabs, hp, seed, epochs=30, table_edges=None, log=None):
    """반환: (최종 에이전트, 기록). 경험 예산 = epochs × 학습 세션 한 바퀴 (모든 정책 같음)"""
    t0 = time.time()
    n_act = cfg.n_actions()
    if kind == "dqn":
        ag = DQNAgent(spec, n_act, hp, seed)
    elif kind == "ppo":
        ag = PPOAgent(spec, n_act, hp, seed)
    elif kind == "sac":
        ag = SACAgent(spec, n_act, hp, seed)
    elif kind == "tableq":
        ag = TableQAgent(n_act, table_edges, hp["alpha"], hp["eps"], seed, spec.risk if spec else None)
    else:
        raise KeyError(kind)
    rep = E.Replay(cfg)
    base_val = network_totals(val_ss, cfg, tabs)
    Bv = E.total(base_val.values())
    lam = [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    hist, best, best_state, n_trans = [], None, None, 0
    order = list(train_ss)
    for ep in range(epochs):
        frac = ep / max(epochs - 1, 1)
        if kind == "dqn":
            ag.eps = max(0.05, 1.0 - frac / 0.7 * 0.95)
        if kind == "tableq":
            ag.eps = max(0.01, hp["eps"] * (1 - frac))
        rng.shuffle(order)
        for s in order:
            T, tr = rep.run(s, ag, tabs[s.name], collect=True)
            n_trans += len(tr)
            if kind in ("dqn", "sac"):
                ag.observe(tr)
                ag.update(lam, len(tr), cfg.gamma)
            elif kind == "ppo":
                ag.observe(tr)
            else:
                ag.learn(tr, lam, cfg.gamma)
        if kind == "ppo":
            ag.update(lam, cfg.gamma)
        Tv = E.total(evaluate(ag, val_ss, cfg, tabs).values())
        obj, v = E.score(Tv, Bv, cfg.space, reward=cfg.reward)
        hist.append(dict(ep=ep, lam=list(lam), obj=list(obj), ho_red=v["ho_red"], pp_red=v["pp_red"],
                         weak=v["weak_delta_pp"], rsrp=v["rsrp_loss"], sinr=v["sinr_loss"]))
        if better(obj, best):
            best, best_state, best_lam = obj, ag.state(), list(lam)
        lam = lagrange_step(lam, v, cfg.space, sinr_pen=cfg.sinr_pen)
        if log:
            log(f"ep{ep} λ={np.round(lam, 3).tolist()} HO{v['ho_red']:+.2f} PP{v['pp_red']:+.2f} weak{v['weak_delta_pp']:+.2f} rsrp{v['rsrp_loss']:+.2f}")
    ag.load(best_state)
    info = dict(history=hist, best_val=list(best), lam_final=lam, lam_at_best=best_lam, transitions=n_trans,
                updates=ag.updates, train_s=round(time.time() - t0, 1), epochs=epochs)
    return ag, info

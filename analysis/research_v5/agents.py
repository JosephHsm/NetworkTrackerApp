"""5차 판단 모델 (Double DQN · PPO · SAC). 학습 규칙은 4차 policy.py와 같고, 작은 신경망이라 torch 대신 numpy로 직접 계산한다(약 5배 빠름).
S1에서는 물어보는 순간마다 늘 '머묾/옮김' 둘 다 고를 수 있어 선택지 가리개(mask)가 필요 없다.
test_v5.py가 torch 결과와 같은지 확인한다.
"""
from __future__ import annotations

import numpy as np

from contexts import I_TRAJ
from common import PP_S


def init_params(n_in, n_out, hidden, seed, two_heads=False):
    """torch 기본 초기값과 같은 분포 (U(−1/√fan_in, 1/√fan_in))"""
    r = np.random.default_rng(seed)
    P = []
    for a, b in ((n_in, hidden), (hidden, hidden), (hidden, n_out)) + (((hidden, 1),) if two_heads else ()):
        k = 1 / np.sqrt(a)
        P += [r.uniform(-k, k, (a, b)).astype(np.float32), r.uniform(-k, k, b).astype(np.float32)]
    return P


class Net:
    """입력 → hidden → hidden → 출력 (ReLU). 가중치는 한 줄 벡터 w에 이어 붙이고 조각(view)으로 쓴다."""

    def __init__(self, P):
        self.shapes = [p.shape for p in P]
        self.w = np.concatenate([p.ravel() for p in P]).astype(np.float32)
        self.g = np.zeros_like(self.w)
        self._views()

    def _views(self):
        self.P, self.G, i = [], [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            self.P.append(self.w[i:i + n].reshape(s))
            self.G.append(self.g[i:i + n].reshape(s))
            i += n

    def copy(self):
        n = Net.__new__(Net)
        n.shapes, n.w, n.g = self.shapes, self.w.copy(), np.zeros_like(self.w)
        n._views()
        return n

    def f(self, x):
        P = self.P
        h = np.maximum(x @ P[0] + P[1], 0)
        h = np.maximum(h @ P[2] + P[3], 0)
        return h @ P[4] + P[5]

    def fwd(self, x):
        P = self.P
        self.x = x
        self.h1 = np.maximum(x @ P[0] + P[1], 0)
        self.h2 = np.maximum(self.h1 @ P[2] + P[3], 0)
        out = self.h2 @ P[4] + P[5]
        if len(P) > 6:
            return out, (self.h2 @ P[6] + P[7])[:, 0]
        return out

    def bwd(self, d, dv=None):
        P, G = self.P, self.G
        G[4][...] = self.h2.T @ d
        G[5][...] = d.sum(0)
        e = d @ P[4].T
        if dv is not None:
            dv = dv[:, None]
            G[6][...] = self.h2.T @ dv
            G[7][...] = dv.sum(0)
            e = e + dv @ P[6].T
        e = e * (self.h2 > 0)
        G[2][...] = self.h1.T @ e
        G[3][...] = e.sum(0)
        e = (e @ P[2].T) * (self.h1 > 0)
        G[0][...] = self.x.T @ e
        G[1][...] = e.sum(0)


class Adam:
    def __init__(self, n, lr):
        self.lr, self.t = lr, 0
        self.m, self.v = np.zeros(n, np.float32), np.zeros(n, np.float32)

    def step(self, w, g):
        self.t += 1
        self.m *= 0.9
        self.m += 0.1 * g
        self.v *= 0.999
        self.v += 0.001 * g * g
        a = self.lr / (1 - 0.9 ** self.t)
        w -= np.float32(a) * self.m / (np.sqrt(self.v) * np.float32(1 / np.sqrt(1 - 0.999 ** self.t)) + np.float32(1e-8))


def clip_(gs, mx):
    n = float(np.sqrt(sum(float(g @ g) for g in gs)))
    if n > mx:
        for g in gs:
            g *= np.float32(mx / (n + 1e-6))


class Inputs:
    """판단 모델 입력: 미리 계산한 기본 입력 + 이동 이력 4칸 + (신호 예측 3칸) + (핑퐁 위험 1칸) + (이동 쓸모 예측 3칸)"""

    def __init__(self, base, sig=None, risk=None, tgt=None):
        self.base, self.sig, self.risk, self.tgt = base, sig, risk, tgt
        self.n0 = base.shape[1]
        self.dim = self.n0 + 3 * (sig is not None) + (risk is not None) + 3 * (tgt is not None)

    def __call__(self, c):
        g = c.gid
        o = np.empty(self.dim, np.float32)
        n = self.n0
        o[:n] = self.base[g]
        o[I_TRAJ] = min(c.dwell, 300.0) / 60
        o[I_TRAJ + 1] = c.ho30 / 5
        o[I_TRAJ + 2] = c.recent_b
        o[I_TRAJ + 3] = c.since / PP_S
        if self.sig is not None:
            a, b = self.sig[g]
            o[n], o[n + 1], o[n + 2] = a / 10, b / 10, (c.margin + b - a) / 10
            n += 3
        if self.risk is not None:
            o[n] = self.risk(c)
            n += 1
        if self.tgt is not None:
            p, q, r = self.tgt[g]
            o[n], o[n + 1], o[n + 2] = p, q / 10, r
        return o


class Buffer:
    def __init__(self, cap, d):
        self.cap, self.n, self.k = cap, 0, 0
        self.O, self.O2 = np.zeros((cap, d), np.float32), np.zeros((cap, d), np.float32)
        self.A, self.C = np.zeros(cap, np.int64), np.zeros((cap, 4))
        self.G, self.D = np.zeros(cap, np.float32), np.zeros(cap, np.float32)

    def add(self, tr, gamma):
        m = len(tr)
        if not m:
            return
        j = (self.k + np.arange(m)) % self.cap
        self.O[j] = np.stack([x[0] for x in tr])
        self.A[j] = [x[1] for x in tr]
        self.C[j] = np.stack([x[2] for x in tr])
        self.D[j] = [0.0 if x[5] else gamma ** x[3] for x in tr]        # 끝이면 0
        self.O2[j] = np.stack([x[4] if x[4] is not None else np.zeros_like(tr[0][0]) for x in tr])
        self.k, self.n = (self.k + m) % self.cap, min(self.n + m, self.cap)


class DQN:
    kind = "dqn"

    def __init__(self, inp, hp, seed):
        self.inp, self.hp = inp, hp
        self.q = Net(init_params(inp.dim, 2, hp["hidden"], seed))
        self.qt = self.q.copy()
        self.opt = Adam(len(self.q.w), hp["lr"])
        self.rng = np.random.default_rng(seed)
        self.eps, self.train, self.last_extra = 1.0, True, None
        self.buf = Buffer(50_000, inp.dim)

    def act(self, c):
        o = self.last_obs = self.inp(c)
        if self.train and self.rng.random() < self.eps:
            return int(self.rng.integers(2))
        q = self.q.f(o)
        return int(q[1] > q[0])

    def step(self, o, a, r, disc, o2, ix):
        q, qt = self.q, self.qt
        a2 = q.f(o2).argmax(1)
        y = r + disc * qt.f(o2)[ix, a2]
        out = q.fwd(o)
        d = np.zeros_like(out)
        d[ix, a] = np.clip(out[ix, a] - y, -1, 1) / len(o)
        q.bwd(d)
        clip_([q.g], 10.0)
        self.opt.step(q.w, q.g)
        qt.w += np.float32(0.01) * (q.w - qt.w)

    def learn(self, tr, lam, gamma, batch=128):
        B = self.buf
        B.add(tr, gamma)
        if B.n < batch or not tr:
            return
        lv = np.array([1.0, lam[0], lam[1], 0.0])
        idx = self.rng.integers(0, B.n, (len(tr), batch))
        ix = np.arange(batch)
        R = (-(B.C[:B.n] @ lv)).astype(np.float32)
        for j in idx:
            self.step(B.O[j], B.A[j], R[j], B.D[j], B.O2[j], ix)

    def state(self):
        return self.q.w.copy()

    def load(self, w):
        self.q.w[:] = w


def lsm(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


class SAC:
    kind = "sac"

    def __init__(self, inp, hp, seed):
        self.inp, self.hp = inp, hp
        d, h = inp.dim, hp["hidden"]
        self.pi, self.q1, self.q2 = (Net(init_params(d, 2, h, [seed, j])) for j in range(3))
        self.q1t, self.q2t = self.q1.copy(), self.q2.copy()
        n = len(self.q1.w)
        self.op, self.o1, self.o2 = Adam(n, hp["lr"]), Adam(n, hp["lr"]), Adam(n, hp["lr"])
        self.la, self.oa = np.zeros(1, np.float32), Adam(1, hp["lr"])
        self.rng = np.random.default_rng(seed)
        self.train, self.last_extra = True, None
        self.buf = Buffer(50_000, d)

    def act(self, c):
        o = self.last_obs = self.inp(c)
        z = self.pi.f(o)
        if not self.train:
            return int(z[1] > z[0])
        return int(self.rng.random() < 1 / (1 + np.exp(np.clip(float(z[0] - z[1]), -50, 50))))

    def step(self, o, a, r, disc, o2, ix):
        n = len(o)
        al = float(np.exp(self.la[0]))
        lp2 = lsm(self.pi.f(o2))
        p2 = np.exp(lp2)
        y = r + disc * (p2 * (np.minimum(self.q1t.f(o2), self.q2t.f(o2)) - al * np.maximum(lp2, -30))).sum(1)
        for q in (self.q1, self.q2):
            out = q.fwd(o)
            d = np.zeros_like(out)
            d[ix, a] = np.clip(out[ix, a] - y, -1, 1) / n
            q.bwd(d)
        clip_([self.q1.g, self.q2.g], 10.0)
        self.o1.step(self.q1.w, self.q1.g)
        self.o2.step(self.q2.w, self.q2.g)
        lp = lsm(self.pi.fwd(o))
        p = np.exp(lp)
        f = al * np.maximum(lp, -30) - np.minimum(self.q1.f(o), self.q2.f(o))
        self.pi.bwd((p * (f - (p * f).sum(1, keepdims=True)) / n).astype(np.float32))
        clip_([self.pi.g], 10.0)
        self.op.step(self.pi.w, self.pi.g)
        ent = -(p * np.maximum(lp, -30)).sum(1)
        self.oa.step(self.la, np.array([-(0.6 * np.log(2.0) - ent).mean()], np.float32))
        self.q1t.w += np.float32(0.01) * (self.q1.w - self.q1t.w)
        self.q2t.w += np.float32(0.01) * (self.q2.w - self.q2t.w)

    learn = DQN.learn

    def state(self):
        return self.pi.w.copy()

    def load(self, w):
        self.pi.w[:] = w


class PPO:
    kind = "ppo"

    def __init__(self, inp, hp, seed):
        self.inp, self.hp = inp, hp
        self.net = Net(init_params(inp.dim, 2, hp["hidden"], seed, two_heads=True))
        self.opt = Adam(len(self.net.w), hp["lr"])
        self.rng = np.random.default_rng(seed)
        self.train, self.roll = True, []

    def act(self, c):
        o = self.last_obs = self.inp(c)
        P = self.net.P
        h = np.maximum(o @ P[0] + P[1], 0)
        h = np.maximum(h @ P[2] + P[3], 0)
        z = h @ P[4] + P[5]
        if not self.train:
            return int(z[1] > z[0])
        p1 = 1 / (1 + np.exp(np.clip(float(z[0] - z[1]), -50, 50)))
        a = int(self.rng.random() < p1)
        self.last_extra = (float(np.log((p1 if a else 1 - p1) + 1e-12)), float((h @ P[6] + P[7])[0]))
        return a

    def learn(self, tr, lam, gamma):
        if tr:
            self.roll.append(tr)

    def grad(self, o, a, lp0, adv, ret, clip=0.2):
        n, ix = len(o), np.arange(len(o))
        z, v = self.net.fwd(o)
        la = lsm(z)
        p = np.exp(la)
        lp = la[ix, a]
        ratio = np.exp(lp - lp0)
        s1, s2 = ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv
        use = (s1 <= s2)                       # min이 s1일 때만 기울기가 흐른다 (s2가 잘린 구간은 0, 안 잘렸으면 s1=s2)
        dlp = -(ratio * adv * use) / n
        onehot = np.zeros_like(p)
        onehot[ix, a] = 1
        dz = dlp[:, None] * (onehot - p)
        lc = np.maximum(la, -30)
        H = -(p * lc).sum(1, keepdims=True)
        dz += 0.01 * p * (lc + H) / n          # −0.01 × 엔트로피
        self.net.bwd(dz.astype(np.float32), ((v - ret) / n).astype(np.float32))      # 0.5 × (v−ret)² 평균

    def update(self, lam, gamma, epochs=4, mb=256, gae=0.95):
        O, A, LP, ADV, RET = [], [], [], [], []
        lv = np.array([1.0, lam[0], lam[1], 0.0])
        for ep in self.roll:
            r = -(np.stack([t[2] for t in ep]) @ lv)
            v = np.array([t[6][1] for t in ep])
            disc = np.array([0.0 if t[5] else gamma ** t[3] for t in ep])
            delta = r + disc * np.append(v[1:], 0.0) - v
            adv, run_ = np.zeros(len(ep)), 0.0
            for i in range(len(ep) - 1, -1, -1):
                run_ = delta[i] + disc[i] * gae * run_
                adv[i] = run_
            O += [t[0] for t in ep]
            A += [t[1] for t in ep]
            LP += [t[6][0] for t in ep]
            ADV.append(adv)
            RET.append(adv + v)
        self.roll = []
        if len(O) < 2:
            return
        O, A, LP = np.stack(O), np.array(A), np.array(LP, np.float32)
        ADV, RET = np.concatenate(ADV), np.concatenate(RET).astype(np.float32)
        ADV = ((ADV - ADV.mean()) / (ADV.std(ddof=1) + 1e-8)).astype(np.float32)
        for _ in range(epochs):
            perm = self.rng.permutation(len(O))
            for s in range(0, len(O), mb):
                b = perm[s:s + mb]
                self.grad(O[b], A[b], LP[b], ADV[b], RET[b])
                clip_([self.net.g], 0.5)
                self.opt.step(self.net.w, self.net.g)

    def state(self):
        return self.net.w.copy()

    def load(self, w):
        self.net.w[:] = w


KINDS = dict(dqn=DQN, ppo=PPO, sac=SAC)

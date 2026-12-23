"""5차 엔진 시험: ① 재생 결과가 4차 env.py와 같은지(망 그대로·A3·무작위) ② numpy 학습 한 걸음이 torch와 같은지 ③ 새 정의 핑퐁 건수가 직접 센 값과 같은지
python -B analysis/research_v5/test_v5.py [env|grad]
"""
import importlib.util, os, sys, json
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np


def test_env():
    import common as C, data as D, env as E, rules
    # 4차 env는 common만 쓰므로 5차 common과 함께 불러도 됨
    sp = importlib.util.spec_from_file_location("env4", HERE.parent / "research_v4" / "env.py")
    e4 = importlib.util.module_from_spec(sp); sys.modules["env4"] = e4; sp.loader.exec_module(e4)
    k, G = 3, D.ctx(3)
    ss = {s.name: s for s in C.load_sessions()}
    names = [v.name for v in G["test"]] + [v.name for v in G["train"]][:6] + [v.name for v in G["train"] if "1206_10" in v.name or "1202_16" in v.name]

    class Rand:                       # 시각으로 정해지는 '무작위' 정책 (두 환경에서 같은 답)
        last_obs = last_extra = None
        def act(self, c): return int((int(c.t * 7) * 2654435761 >> 7) % 3 == 0)

    class A3:
        last_obs = last_extra = None
        def act(self, c): return 1
    worst = 0
    for nm in names:
        V = G["views"][nm]
        for who, a in (("net", None), ("a3", A3()), ("rand", Rand())):
            T5 = E.run(V, a, E.Cfg(network=who == "net"))[0]
            T4 = e4.Replay(e4.EnvCfg(network=who == "net", dec_s=1.0)).run(ss[nm], a, V.tab)[0]
            for q in ("ho", "pp", "neg", "forced", "net", "policy", "decisions", "w", "rsrp_w", "serv_w", "weak_w", "sinr_w", "ws"):
                d = abs(T5[q] - T4[q]); worst = max(worst, d)
                assert d < 1e-3 * max(1, abs(T4[q]) * 1e-3), (nm, who, q, T5[q], T4[q])
    print(f"재생 같음: 세션 {len(names)}개 × 3정책, 가장 큰 차이 {worst:.2e}")
    # 학습 비용도 같은지 (예전 보상 ho, 4차 combo=old)
    for rw5, rw4 in (("ho", "ho"), ("old", "combo"), ("signal", "signal")):
        for nm in names[:3]:
            V = G["views"][nm]; r = Rand(); r.last_obs = np.zeros(1); r.last_extra = None
            a = E.run(V, r, E.Cfg(reward=rw5), collect=True)[1]
            b = e4.Replay(e4.EnvCfg(reward=rw4, dec_s=1.0)).run(ss[nm], r, V.tab, collect=True)[1]
            ca, cb = np.stack([x[2] for x in a])[:, :3], np.stack([x[3] for x in b])[:, :3]
            assert np.allclose(ca, cb, atol=1e-6), (rw5, nm, np.abs(ca - cb).max())
    print("학습 비용 같음 (ho·old·signal)")
    tot = {}
    for kk in range(5):
        tot.update(D.net_totals(kk, D.ctx(kk)["test"]))
    T = E.total(tot.values())
    goal = json.load(open(C.BASE_OUT / "goal.json", encoding="utf-8"))["new"]["cls"]
    print("새 데이터 실제 망: 핸드오버", T["ho"], "불필요(새 정의)", T["un"], "= 핑퐁", T["un_pp"], "+ 약해짐", T["un_weak"], "| 예전 정의", T["neg"],
          "| 직접 센 핑퐁", sum(v["n"] for c, v in goal.items() if c.startswith("1")))


def test_grad():
    import torch, agents as A
    torch.manual_seed(0); r = np.random.default_rng(0)
    def tnet(P, two=False):
        ps = [torch.tensor(p.copy(), requires_grad=True) for p in P]
        def f(x):
            h = torch.relu(x @ ps[0] + ps[1]); h = torch.relu(h @ ps[2] + ps[3]); o = h @ ps[4] + ps[5]
            return (o, (h @ ps[6] + ps[7])[:, 0]) if two else o
        return ps, f
    flat = lambda ps: np.concatenate([p.detach().numpy().ravel() for p in ps])
    d, n = 12, 128
    inp = type("I", (), {"dim": d})()
    B = lambda: (r.normal(size=(n, d)).astype(np.float32), r.integers(0, 2, n), r.normal(size=n).astype(np.float32) * 3, (r.random(n) * (r.random(n) > .1)).astype(np.float32), r.normal(size=(n, d)).astype(np.float32))
    H = lambda a, b: torch.nn.functional.huber_loss(a, b)
    # DQN
    ag = A.DQN(inp, dict(hidden=16, lr=1e-3), 0)
    p, f = tnet(ag.q.P); pt, ft = tnet(ag.qt.P); op = torch.optim.Adam(p, 1e-3)
    for _ in range(30):
        o, a, rw, g, o2 = B(); ag.step(o, a, rw, g, o2, np.arange(n))
        to, ta, tr, tg, to2 = map(torch.tensor, (o, a, rw, g, o2))
        with torch.no_grad():
            y = tr + tg * ft(to2).gather(1, f(to2).argmax(1)[:, None])[:, 0]
        l = H(f(to).gather(1, ta[:, None])[:, 0], y); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(p, 10.); op.step()
        with torch.no_grad():
            for x, z in zip(p, pt): z.mul_(.99).add_(.01 * x)
    e = np.abs(flat(p) - ag.q.w).max(); print("DQN 30걸음 뒤 가중치 차이", e); assert e < 1e-4
    # SAC
    ag = A.SAC(inp, dict(hidden=16, lr=1e-3), 0)
    nets = [tnet(x.P) for x in (ag.pi, ag.q1, ag.q2, ag.q1t, ag.q2t)]
    (pi, fpi), (q1, f1), (q2, f2), (t1, g1), (t2, g2) = nets
    la = torch.zeros(1, requires_grad=True)
    oq, op, oa = torch.optim.Adam(q1 + q2, 1e-3), torch.optim.Adam(pi, 1e-3), torch.optim.Adam([la], 1e-3)
    for _ in range(30):
        o, a, rw, g, o2 = B(); ag.step(o, a, rw, g, o2, np.arange(n))
        to, ta, tr, tg, to2 = map(torch.tensor, (o, a, rw, g, o2)); al = la.exp().detach()
        with torch.no_grad():
            lp2 = torch.log_softmax(fpi(to2), 1); y = tr + tg * (lp2.exp() * (torch.min(g1(to2), g2(to2)) - al * lp2.clamp(min=-30))).sum(1)
        l = H(f1(to).gather(1, ta[:, None])[:, 0], y) + H(f2(to).gather(1, ta[:, None])[:, 0], y)
        oq.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(q1 + q2, 10.); oq.step()
        lp = torch.log_softmax(fpi(to), 1); pp = lp.exp()
        with torch.no_grad(): qm = torch.min(f1(to), f2(to))
        l = (pp * (al * lp.clamp(min=-30) - qm)).sum(1).mean(); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(pi, 10.); op.step()
        ent = -(pp.detach() * lp.detach().clamp(min=-30)).sum(1)
        l = -(la * (0.6 * np.log(2) - ent)).mean(); oa.zero_grad(); l.backward(); oa.step()
        with torch.no_grad():
            for q, qt in ((q1, t1), (q2, t2)):
                for x, z in zip(q, qt): z.mul_(.99).add_(.01 * x)
    e = max(np.abs(flat(pi) - ag.pi.w).max(), np.abs(flat(q1) - ag.q1.w).max(), abs(float(la) - float(ag.la[0]))); print("SAC 30걸음 뒤 차이", e); assert e < 1e-3
    # PPO
    ag = A.PPO(inp, dict(hidden=16, lr=1e-3), 0); p, f = tnet(ag.net.P, True); op = torch.optim.Adam(p, 1e-3)
    for _ in range(30):
        o, a, adv, _, _ = B(); ret = r.normal(size=n).astype(np.float32); lp0 = np.log(r.uniform(.2, .8, n)).astype(np.float32)
        ag.grad(o, a, lp0, adv, ret); A.clip_([ag.net.g], .5); ag.opt.step(ag.net.w, ag.net.g)
        to, ta, tad, tre, tl = map(torch.tensor, (o, a, adv, ret, lp0)); z, v = f(to); la_ = torch.log_softmax(z, 1); lp = la_.gather(1, ta[:, None])[:, 0]
        ra = torch.exp(lp - tl); en = -(la_.exp() * la_.clamp(min=-30)).sum(1).mean()
        l = -torch.min(ra * tad, ra.clamp(.8, 1.2) * tad).mean() + .5 * ((v - tre) ** 2).mean() - .01 * en
        op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(p, .5); op.step()
    e = np.abs(flat(p) - ag.net.w).max(); print("PPO 30걸음 뒤 차이", e); assert e < 1e-3


if __name__ == "__main__":
    w = sys.argv[1:] or ["env", "grad"]
    if "env" in w: test_env()
    if "grad" in w: test_grad()

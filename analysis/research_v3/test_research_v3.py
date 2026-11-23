"""3차 연구 코드 점검.  python -B -m unittest discover -s analysis/research_v3 -p "test_*.py" """
import copy
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common as C
import env as E
import features as F
import rules


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = C.load_sessions()

    def test_network_replay_reproduces_counts(self):
        for s in self.ss:
            T, _ = E.Replay(E.EnvCfg(network=True)).run(s)
            ho = sum(1 for a, b in zip(s.rows, s.rows[1:]) if a.sk != b.sk)
            self.assertEqual(int(T["ho"]), ho, s.name)

    @unittest.skipIf(C.CORR != 0 or C.CORR_INTER != 0, "ho_review는 보정 없는 값 기준 (RV3_CORR=0에서만 비교)")
    def test_a3_matches_ho_review(self):
        import ho_review as hr
        for s in self.ss[:10]:
            a = hr.replay(hr.frames(hr.load(s.path)), hyst=3, ttt=1)
            T, _ = E.Replay(E.EnvCfg(follow_inter=False)).run(s, rules.a3_fixed())
            self.assertEqual((a["ho"], a["pp"], a["forced"]), (int(T["ho"]), int(T["pp"]), int(T["forced"])), s.name)

    def test_features_do_not_use_future_rows(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            s = self.ss[rng.integers(len(self.ss))]
            i = int(rng.integers(1, len(s) - 1))
            r = s.rows[i]
            b = F.best_same_key(r.m, r.sk)
            f1, q1 = F.decision_features(s, i, r.sk, b, (5.0, 0, False, 30.0))
            cut = copy.copy(s)
            cut.rows, cut.t = s.rows[: i + 1], s.t[: i + 1]
            f2, q2 = F.decision_features(cut, i, r.sk, b, (5.0, 0, False, 30.0))
            self.assertTrue(np.allclose(f1, f2, equal_nan=True) and np.allclose(q1, q2))

    def test_hold_all_never_policy_moves(self):
        class Hold:
            def act(self, c):
                return 0
        for s in self.ss[:5]:
            T, _ = E.Replay(E.EnvCfg()).run(s, Hold())
            self.assertEqual(T["policy"], 0)
            self.assertEqual(T["ho"], T["forced"] + T["net"])

    def test_transitions_cover_all_decisions(self):
        class Alt:
            n = 0
            last_obs = np.zeros(1, np.float32)
            last_extra = None

            def act(self, c):
                self.n += 1
                return self.n % 2
        s = max(self.ss, key=len)
        T, tr = E.Replay(E.EnvCfg()).run(s, Alt(), collect=True)
        self.assertEqual(len(tr), int(T["decisions"]))
        self.assertTrue(tr[-1][7])
        self.assertTrue(all(t[4] >= 0 for t in tr))

    def test_folds_group_same_day(self):
        fold = C.make_folds(self.ss)
        by_date = {}
        for s in self.ss:
            by_date.setdefault(s.date, set()).add(fold[s.name])
        self.assertTrue(all(len(v) == 1 for v in by_date.values()))
        self.assertEqual(set(fold.values()), set(range(C.N_FOLDS)))

    def test_versus_network_is_zero(self):
        s = self.ss[3]
        T, _ = E.Replay(E.EnvCfg(network=True)).run(s)
        v = E.versus(T, T)
        self.assertAlmostEqual(v["rsrp_loss"], 0.0)
        self.assertAlmostEqual(v["weak_delta_pp"], 0.0)


    def test_correction_only_on_neighbors(self):
        import json
        import pandas as pd
        s = self.ss[5]
        d = pd.read_csv(s.path, low_memory=False).sort_values("timestamp", kind="stable").reset_index(drop=True)
        n_chk = 0
        for r, row in zip(d.itertuples(index=False), s.rows):
            sk = (int(r.serving_freq_arfcn), int(r.serving_pci))
            self.assertEqual(row.m[sk][0], float(r.rsrp_dbm))          # 서빙 값은 그대로
            raw = C.parse_neighbors(r.neighbors_json)
            for k, v in raw.items():
                if k == sk:
                    continue
                add = C.CORR if k[0] == sk[0] else C.CORR_INTER
                self.assertAlmostEqual(row.m[k][0], v[0] + add)      # 이웃 값만 보정
                n_chk += 1
        self.assertGreater(n_chk, 100)

    def test_stage2_samples_are_candidate_moments(self):
        s = max(self.ss, key=len)
        S = F.stage2_samples(s)
        self.assertTrue(len(S) > 0)
        for x in S[:200]:
            r = s.rows[x["i"]]
            best = max(v[0] for k, v in r.m.items() if k != r.sk and k[0] == r.sk[0])
            self.assertGreaterEqual(best - r.m[r.sk][0], C.A3_DB)
            self.assertLess(x["rank"], F.N_CAND)
            self.assertEqual(x["ho10"], F.ho_within(s, x["i"]))


if __name__ == "__main__":
    unittest.main()

"""1단계(핑퐁 예측·분류)와 2단계(10초 뒤 신호 예측·회귀) 모델 (3차 구조도 9·10·11-2절).

1단계: rule(간단 규칙) · logistic · xgb · lgbm · gru → 핑퐁 확률 (Platt 보정)
2단계: persist(지금 값 그대로) · lgbm · gru · lstm (방법 1: 한꺼번에)
       lgbm_split · gru_split · lstm_split (방법 2: 경우 A·B 따로 학습 + 10초 안 핸드오버 확률로 섞기)
       → 10초 뒤 [내 셀 변화, 후보 셀 변화] (dB) 두 값

fit(tab, seq, y, groups, hp, seed): 학습 세션 안에서 날짜 묶음 약 20%를 떼어 조기 종료·확률 보정에 쓴다.
모든 모델은 같은 정보(4절)를 본다. 표 모델은 tab, 시퀀스 모델은 seq + tab(정적 값).
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np

import features as F

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")

STAGE1 = ("rule", "logistic", "xgb", "lgbm", "gru")
STAGE2 = ("persist", "lgbm", "gru", "lstm", "lgbm_split", "gru_split", "lstm_split")
BASELINES = {"rule", "persist"}
HP_P = dict(num_leaves=15, min_child_samples=20, learning_rate=0.03)   # 방법 2의 핸드오버 확률 모델(LightGBM) 설정
HUBER_REG = 3.0
TAB2 = np.array(F.IDX_NOTRAJ)          # 2단계는 이동 이력(정책 경로에 따라 달라짐)을 쓰지 않는다
I = {n: i for i, n in enumerate(F.NAMES)}


def candidates(stage: int, name: str) -> list[dict]:
    """모델당 최대 8개 (6절 설정 탐색 예산)"""
    if name in ("rule", "persist", "trend"):
        return [{}]
    if name.endswith("_split"):
        return candidates(stage, name[: -len("_split")])
    if name == "logistic":
        return [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)]
    if name == "xgb":
        return [dict(max_depth=d, learning_rate=lr, min_child_weight=w)
                for d, lr, w in itertools.product((3, 5), (0.03, 0.1), (5, 20))]
    if name == "lgbm":
        return [dict(num_leaves=nl, min_child_samples=mc, learning_rate=lr)
                for nl, mc, lr in itertools.product((15, 31), (20, 50), (0.03, 0.1))]
    if name in ("gru", "lstm"):
        return [dict(hidden=h, lr=lr) for h, lr in itertools.product((32, 64), (1e-3, 3e-3))]
    raise KeyError(name)


def holdout_mask(groups, frac=0.2, seed=0, y=None):
    """날짜(세션 이름 3번째 토막) 묶음 단위로 약 frac 만큼 떼어 둔다"""
    dates = np.array([g.split("_")[2] if "_" in g else g for g in groups])
    uniq = sorted(set(dates))
    rng = np.random.default_rng(seed)
    for _ in range(50):
        rng.shuffle(uniq)
        pick, n = set(), 0
        for d in uniq:
            if n >= frac * len(dates):
                break
            pick.add(d)
            n += int((dates == d).sum())
        m = np.isin(dates, list(pick))
        if 0 < m.sum() < len(m) and (y is None or (y[m].sum() > 0 and y[~m].sum() > 0)):
            return m
    m = np.zeros(len(dates), bool)
    m[rng.choice(len(dates), max(1, int(frac * len(dates))), replace=False)] = True
    return m


class Imputer:
    def fit(self, X):
        self.mu = np.nanmean(X, 0)
        self.mu = np.where(np.isnan(self.mu), 0.0, self.mu)
        Z = np.where(np.isnan(X), self.mu, X)
        sd = Z.std(0)
        self.sd = np.where(sd < 1e-3, 1.0, sd)     # 학습 데이터에서 일정하거나 비어 있던 열은 나누지 않음 (값 폭발 방지)
        return self

    def __call__(self, X):
        Z = np.where(np.isnan(X), self.mu, X)
        return np.clip((Z - self.mu) / self.sd, -10, 10).astype(np.float32)


class Platt:
    def fit(self, s, y):
        from sklearn.linear_model import LogisticRegression
        s = np.asarray(s, float).reshape(-1, 1)
        if len(set(y)) < 2:
            self.m = None
            self.p = float(np.mean(y))
            return self
        self.m = LogisticRegression(C=1e4).fit(s, y)
        return self

    def __call__(self, s):
        s = np.asarray(s, float).reshape(-1, 1)
        if self.m is None:
            return np.full(len(s), self.p)
        return self.m.predict_proba(s)[:, 1]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ── 시퀀스 신경망 ─────────────────────────────────────────────────────────

def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


import os as _os
if _os.environ.get("RV5_NO_TORCH"):        # 판단 모델 실행기는 트리 모델만 씀 → torch를 안 읽어 메모리 아낌
    from types import SimpleNamespace as _NS
    _T = _NS(nn=_NS(Module=object))
else:
    import torch as _T


class _SeqNetModule(_T.nn.Module):
    def __init__(self, kind, n_static, hidden):
        super().__init__()
        rnn = _T.nn.GRU if kind == "gru" else _T.nn.LSTM
        self.rnn = rnn(F.SEQ_F, hidden, batch_first=True)
        self.head = _T.nn.Sequential(_T.nn.Linear(hidden + n_static, hidden), _T.nn.ReLU(), _T.nn.Dropout(0.2),
                                     _T.nn.Linear(hidden, 1))

    def forward(self, seq, st):
        o, _ = self.rnn(seq)
        return self.head(_T.cat([o[:, -1], st], 1)).squeeze(1)


class SeqModel:
    def __init__(self, kind, task, hp, seed=0, tab_idx=None):
        self.kind, self.task, self.hp, self.seed = kind, task, hp, seed
        self.tab_idx = tab_idx

    def fit(self, tab, seq, y, groups):
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        tab = tab[:, self.tab_idx] if self.tab_idx is not None else tab
        ho = holdout_mask(groups, seed=self.seed, y=y if self.task == "cls" else None)
        self.imp = Imputer().fit(tab[~ho])
        S = torch.tensor(seq)
        X = torch.tensor(self.imp(tab))
        Y = torch.tensor(y.astype(np.float32))
        self.m = _SeqNetModule(self.kind, X.shape[1], self.hp["hidden"])
        opt = torch.optim.AdamW(self.m.parameters(), lr=self.hp["lr"], weight_decay=1e-4)
        if self.task == "cls":
            pw = float((1 - y[~ho]).sum() / max(y[~ho].sum(), 1))
            lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
        else:
            lossf = torch.nn.HuberLoss(delta=HUBER_REG)
        tr = np.where(~ho)[0]
        va = np.where(ho)[0]
        best, best_state, bad = 1e18, None, 0
        g = np.random.default_rng(self.seed)
        for ep in range(80):
            self.m.train()
            g.shuffle(tr)
            for s in range(0, len(tr), 256):
                b = tr[s:s + 256]
                opt.zero_grad()
                loss = lossf(self.m(S[b], X[b]), Y[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.m.parameters(), 5.0)
                opt.step()
            self.m.eval()
            with torch.no_grad():
                vl = float(lossf(self.m(S[va], X[va]), Y[va]))
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.m.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        self.m.load_state_dict(best_state)
        self.epochs = ep + 1
        if self.task == "cls":
            self.cal = Platt().fit(self._raw(seq[va], tab[va], sliced=True), y[va])
        return self

    def _raw(self, seq, tab, sliced=False):
        torch = _torch()
        if not sliced and self.tab_idx is not None:
            tab = tab[:, self.tab_idx]
        self.m.eval()
        with torch.no_grad():
            return self.m(torch.tensor(seq), torch.tensor(self.imp(tab))).numpy()

    def predict(self, tab, seq):
        r = self._raw(seq, tab)
        return self.cal(r) if self.task == "cls" else r


# ── 표 모델 ───────────────────────────────────────────────────────────────

class TabModel:
    def __init__(self, kind, task, hp, seed=0, tab_idx=None):
        self.kind, self.task, self.hp, self.seed, self.tab_idx = kind, task, hp, seed, tab_idx

    def fit(self, tab, seq, y, groups):
        X = tab[:, self.tab_idx] if self.tab_idx is not None else tab
        ho = holdout_mask(groups, seed=self.seed, y=y if self.task == "cls" else None)
        spw = float((1 - y[~ho]).sum() / max(y[~ho].sum(), 1)) if self.task == "cls" else None
        if self.kind == "logistic":
            from sklearn.linear_model import LogisticRegression
            self.imp = Imputer().fit(X[~ho])
            self.m = LogisticRegression(C=self.hp["C"], class_weight="balanced", max_iter=2000)
            self.m.fit(self.imp(X[~ho]), y[~ho])
        elif self.kind == "xgb":
            import xgboost as xgb
            kw = dict(n_estimators=2000, max_depth=self.hp["max_depth"], learning_rate=self.hp["learning_rate"],
                      min_child_weight=self.hp["min_child_weight"], subsample=0.8, colsample_bytree=0.8,
                      random_state=self.seed, n_jobs=1, early_stopping_rounds=50, verbosity=0)
            if self.task == "cls":
                self.m = xgb.XGBClassifier(objective="binary:logistic", scale_pos_weight=spw, eval_metric="logloss", **kw)
            else:
                self.m = xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=HUBER_REG, **kw)
            self.m.fit(X[~ho], y[~ho], eval_set=[(X[ho], y[ho])], verbose=False)
        elif self.kind == "lgbm":
            import lightgbm as lgb
            kw = dict(n_estimators=2000, num_leaves=self.hp["num_leaves"], min_child_samples=self.hp["min_child_samples"],
                      learning_rate=self.hp["learning_rate"], colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                      random_state=self.seed, n_jobs=1, verbose=-1)
            if self.task == "cls":
                self.m = lgb.LGBMClassifier(objective="binary", scale_pos_weight=spw, **kw)
            else:
                self.m = lgb.LGBMRegressor(objective="huber", alpha=HUBER_REG, **kw)
            self.m.fit(X[~ho], y[~ho], eval_set=[(X[ho], y[ho])], callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            raise KeyError(self.kind)
        if self.task == "cls":
            self.cal = Platt().fit(_logit(self._raw(X[ho])), y[ho])
        return self

    def _raw(self, X):
        if self.kind == "logistic":
            return self.m.predict_proba(self.imp(X))[:, 1]
        if self.task == "cls":
            return self.m.predict_proba(X)[:, 1]
        return self.m.predict(X)

    def predict(self, tab, seq):
        X = tab[:, self.tab_idx] if self.tab_idx is not None else tab
        r = self._raw(X)
        return self.cal(_logit(r)) if self.task == "cls" else r


# ── 학습 없는 / 자동 탐색 기준선 (5-1절) ─────────────────────────────────────

def _ap(y, p):
    from sklearn.metrics import average_precision_score
    return average_precision_score(y, p) if 0 < y.sum() < len(y) else 0.0


class RiskRule:
    """자동 위험 규칙: 점수 = w1·[최근 떠난 셀] + w2·[여유 < th_m] + w3·[머문 시간 < th_d] + w4·[최근 30초 이동 ≥ k]
    문턱·가중을 Optuna가 학습 데이터 PR-AUC로 찾고, 떼어 둔 데이터로 확률 보정한다."""

    def __init__(self, task="cls", hp=None, seed=0, trials=200, tab_idx=None):
        self.seed, self.trials = seed, trials

    @staticmethod
    def _score(tab, p):
        recent = np.nan_to_num(tab[:, I["recent_b"]])
        margin = np.nan_to_num(tab[:, I["margin"]], nan=0.0)
        dwell = np.nan_to_num(tab[:, I["dwell"]], nan=300.0)
        ho30 = np.nan_to_num(tab[:, I["ho30"]])
        return (p["w1"] * recent + p["w2"] * (margin < p["th_m"]) + p["w3"] * (dwell < p["th_d"])
                + p["w4"] * (ho30 >= p["k"]))

    def fit(self, tab, seq, y, groups):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        ho = holdout_mask(groups, seed=self.seed, y=y)

        def obj(tr):
            p = dict(w1=tr.suggest_float("w1", 0, 1), w2=tr.suggest_float("w2", 0, 1), w3=tr.suggest_float("w3", 0, 1),
                     w4=tr.suggest_float("w4", 0, 1), th_m=tr.suggest_float("th_m", -15, 15),
                     th_d=tr.suggest_float("th_d", 0, 120), k=tr.suggest_int("k", 1, 5))
            return _ap(y[~ho], self._score(tab[~ho], p))
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed))
        st.optimize(obj, n_trials=self.trials)
        self.p = st.best_params
        self.cal = Platt().fit(self._score(tab[ho], self.p), y[ho])
        self.history = [t.value for t in st.trials]
        return self

    def predict(self, tab, seq):
        return self.cal(self._score(tab, self.p))


class Persist:
    """현재값 유지: 변화 0으로 예측 (0점)"""
    def __init__(self, *a, **k):
        pass

    def fit(self, tab, seq, y, groups):
        return self

    def predict(self, tab, seq):
        return np.zeros(len(tab))


def seq_slope(seq, w):
    """시퀀스에서 최근 w초 동안 지금 셀 RSRP 기울기 (dB/초). seq[:, :, 0]=(rsrp+90)/20, [:, :, 8]=경과/60"""
    rs = seq[:, :, 0] * 20 - 90
    age = seq[:, :, 8] * 60
    ok = (seq[:, :, 5] == 0) & (seq[:, :, 7] == 1) & (age <= w) & (np.abs(seq).sum(2) > 0)
    m = ok.astype(float)
    n = m.sum(1)
    sx, sy = (m * age).sum(1), (m * rs).sum(1)
    sxx, sxy = (m * age * age).sum(1), (m * age * rs).sum(1)
    den = n * sxx - sx * sx
    good = (n >= 2) & (den > 1e-6)
    out = np.zeros(len(seq))
    out[good] = -(n * sxy - sx * sy)[good] / den[good]       # 경과 시간이 클수록 과거 → 부호 반전
    return out


class Trend:
    """자동 감쇠 추세: 예측 = k × (최근 w초 기울기) × h. 이동수단별 (w, k)를 Optuna가 학습 데이터 MAE로 찾는다.
    k=0이면 현재값 유지, k=1이면 기울기를 그대로 연장."""

    def __init__(self, task="reg", hp=None, seed=0, trials=200, tab_idx=None, horizon=10.0):
        self.seed, self.trials, self.h = seed, trials, horizon

    def _acts(self, tab):
        return np.array([next((a for a in F.ACTS if r[I[f"act_{a}"]] == 1), "car") for r in tab])

    def fit(self, tab, seq, y, groups):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        acts = self._acts(tab)
        ws = list(range(5, 61, 5))
        slopes = {w: seq_slope(seq, w) for w in ws}
        self.p = {}
        for a in F.ACTS:
            m = acts == a
            if m.sum() < 30:
                self.p[a] = dict(w=20, k=0.0)
                continue

            def obj(tr):
                w = tr.suggest_categorical("w", ws)
                k = tr.suggest_float("k", 0.0, 1.0)
                return float(np.mean(np.abs(y[m] - k * slopes[w][m] * self.h)))
            st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=self.seed))
            st.optimize(obj, n_trials=self.trials)
            self.p[a] = st.best_params
        return self

    def predict(self, tab, seq):
        acts = self._acts(tab)
        out = np.zeros(len(tab))
        for a in F.ACTS:
            m = acts == a
            if m.any():
                p = self.p.get(a, dict(w=20, k=0.0))
                out[m] = p["k"] * seq_slope(seq[m], p["w"]) * self.h
        return out


class Pair:
    """2단계: 출력 2개(내 셀 변화, 후보 변화)를 모델 하나씩 학습.
    split=False(방법 1): 전체로 학습. split=True(방법 2): 경우 A(10초 안 핸드오버 없음)·B(있음)를 따로 학습하고
    p = 10초 안 핸드오버 확률(LightGBM 분류)로 섞는다: (1−p)·A 예측 + p·B 예측."""

    def __init__(self, base, hp, seed=0, split=False):
        self.base, self.hp, self.seed, self.split = base, hp, seed, split

    def _one(self, task, tab, seq, y, groups, hp=None):
        hp = hp or self.hp
        if self.base in ("gru", "lstm") and task == "reg":
            return SeqModel(self.base, task, hp, self.seed, TAB2).fit(tab, seq, y, groups)
        kind = self.base if task == "reg" else "lgbm"
        return TabModel(kind, task, hp, self.seed, TAB2).fit(tab, seq, y, groups)

    def _fit2(self, tab, seq, Y, groups, mask):
        ms = []
        for j in range(2):
            ok = mask & ~np.isnan(Y[:, j])
            ms.append(self._one("reg", tab[ok], seq[ok], Y[ok, j], groups[ok]))
        return ms

    def fit(self, tab, seq, Y, groups, ho10):
        allm = np.ones(len(Y), bool)
        if not self.split:
            self.m = self._fit2(tab, seq, Y, groups, allm)
            return self
        self.mA = self._fit2(tab, seq, Y, groups, ~ho10)
        self.mB = self._fit2(tab, seq, Y, groups, ho10)
        self.pm = TabModel("lgbm", "cls", HP_P, self.seed, TAB2).fit(tab, seq, ho10.astype(float), groups)
        return self

    def predict(self, tab, seq):
        if not self.split:
            return np.stack([m.predict(tab, seq) for m in self.m], 1)
        p = self.pm.predict(tab, seq)[:, None]
        A = np.stack([m.predict(tab, seq) for m in self.mA], 1)
        B = np.stack([m.predict(tab, seq) for m in self.mB], 1)
        return (1 - p) * A + p * B

    def predict_p(self, tab, seq):
        return self.pm.predict(tab, seq) if self.split else None


class Persist2:
    """지금 값 그대로: 내 셀·후보 모두 변화 0"""
    def fit(self, *a, **k):
        return self

    def predict(self, tab, seq):
        return np.zeros((len(tab), 2))


def make(stage: int, name: str, hp: dict, seed: int = 0, trials: int = 200):
    if stage == 2:
        if name == "persist":
            return Persist2()
        split = name.endswith("_split")
        return Pair(name[: -len("_split")] if split else name, hp, seed, split)
    if name == "rule":
        return RiskRule(seed=seed, trials=trials)
    if name == "gru":
        return SeqModel(name, "cls", hp, seed, None)
    return TabModel(name, "cls", hp, seed, None)


# ── 평가 지표 ─────────────────────────────────────────────────────────────

def cls_metrics(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    out = dict(n=len(y), pos=int(y.sum()))
    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, p))
        out["roc_auc"] = float(roc_auc_score(y, p))
        thr = np.sort(p[y == 1])[::-1][max(int(math.ceil(0.8 * y.sum())) - 1, 0)]
        out["fpr_at_80_recall"] = float(np.mean(p[y == 0] >= thr))
    out["brier"] = float(np.mean((p - y) ** 2))
    bins = np.clip((p * 10).astype(int), 0, 9)
    out["calibration"] = [dict(bin=b, n=int((bins == b).sum()), pred=float(p[bins == b].mean()),
                               obs=float(y[bins == b].mean())) for b in range(10) if (bins == b).sum()]
    return out


def reg_metrics(y, p, acts=None):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    e = p - y
    out = dict(n=len(y), mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))),
               mae_persist=float(np.mean(np.abs(y))))
    out["improve_vs_persist"] = 1 - out["mae"] / max(out["mae_persist"], 1e-9)
    drop = y <= -3
    out["drop3_recall"] = float(np.mean(p[drop] <= -3)) if drop.any() else math.nan
    out["drop3_precision"] = float(np.mean(y[p <= -3] <= -3)) if (p <= -3).any() else math.nan
    vol = np.abs(y) >= 6
    out["mae_volatile"] = float(np.mean(np.abs(e[vol]))) if vol.any() else math.nan
    if acts is not None:
        acts = np.asarray(acts)
        out["mae_by_act"] = {a: float(np.mean(np.abs(e[acts == a]))) for a in sorted(set(acts))}
    return out


def reg2_metrics(Y, P_, margin, ho10, acts=None):
    """2단계 평가 (구조도 10절): 내 셀·후보 각각 평균 오차, 지금 값 그대로 대비,
    10초 뒤 누가 더 셀지 맞힌 비율, 내 셀 3 dB 이상 하락 미리 맞힌 비율. 경우 A/B·이동수단별로도."""
    Y = np.asarray(Y, float); P_ = np.asarray(P_, float); margin = np.asarray(margin, float); ho10 = np.asarray(ho10, bool)

    def one(m):
        if m.sum() == 0:
            return None
        out = dict(n=int(m.sum()))
        for j, nm in enumerate(("cur", "cand")):
            ok = m & ~np.isnan(Y[:, j])
            e = P_[ok, j] - Y[ok, j]
            out[f"mae_{nm}"] = float(np.mean(np.abs(e))) if ok.any() else math.nan
            out[f"mae_{nm}_persist"] = float(np.mean(np.abs(Y[ok, j]))) if ok.any() else math.nan
        both = m & ~np.isnan(Y).any(1)
        fut = margin[both] + Y[both, 1] - Y[both, 0]
        pred = margin[both] + P_[both, 1] - P_[both, 0]
        out["n_both"] = int(both.sum())
        out["who_acc"] = float(np.mean((fut > 0) == (pred > 0))) if both.any() else math.nan
        out["who_acc_persist"] = float(np.mean((fut > 0) == (margin[both] > 0))) if both.any() else math.nan
        okc = m & ~np.isnan(Y[:, 0])
        drop = okc & (Y[:, 0] <= -3)
        out["drop3_recall"] = float(np.mean(P_[drop, 0] <= -3)) if drop.any() else math.nan
        out["mae_mean"] = float(np.nanmean([out["mae_cur"], out["mae_cand"]]))
        return out
    allm = np.ones(len(Y), bool)
    res = dict(all=one(allm), A=one(~ho10), B=one(ho10))
    if acts is not None:
        acts = np.asarray(acts)
        res["by_act"] = {a: one(acts == a) for a in sorted(set(acts))}
    return res

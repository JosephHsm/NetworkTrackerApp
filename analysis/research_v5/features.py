"""3차 공통 입력 (구조도 11-1절). 모든 값은 판단 시점(행 i)과 그 이전 행에서만 만든다.

decision_features(sess, i, cur, b, traj, sinr_row) → (표 특징 벡터, 시퀀스 배열)
- 표 형태(Logistic·XGBoost·LightGBM): 현재값 + 과거 60초 요약(평균·최솟값·변동폭·기울기·변화) + 이동 이력
- 시퀀스 형태(GRU·LSTM): 최근 60초 관측을 시간순으로, 비어 있음 마스크와 경과 시간을 함께
- 넣지 않는 것: 미래 값, 핸드오버 직후 값, is_5g_actual, probe_dl_mbps, 위치 좌표
"""
from __future__ import annotations

import math

import numpy as np

from common import ACTS, BANDS, PP_S, band_of

SEQ_LEN = 24
SEQ_F = 10
SEQ_STEP = 2.5        # 4차: 시퀀스는 행 순서가 아니라 2.5초 간격 시간 격자 (24칸 = 60초). 새 데이터 0.5초 행에서도 같은 60초를 봄
S2_MIN_GAP = 2.0      # 4차: 2단계 표본은 2초에 한 번만 (새 데이터는 셀 값이 약 2초마다 새로 들어옴)
NAN = math.nan

BASE = ["c_rsrp", "c_rsrq", "c_rssi", "c_is_serv", "c_sinr", "c_sinr_meas", "b_rsrp", "b_rsrq", "margin", "margin2",
        "n_same", "band1", "band5", "band7"]
for _b in BANDS:
    BASE += [f"o{_b}_has", f"o{_b}_rsrp", f"o{_b}_rsrq", f"o{_b}_sinr"]
BASE += ["age_s", "dt_prev", "speed", "speed_nan"] + [f"act_{a}" for a in ACTS]
HIST = []
for _s in ("c", "b", "mg"):
    HIST += [f"{_s}_mean", f"{_s}_min", f"{_s}_range", f"{_s}_slope", f"{_s}_chg"]
HIST += ["c_obs", "b_obs", "n_win", "t_since_fresh"]
TRAJ = ["dwell", "ho30", "recent_b", "since_b_left"]
NAMES = BASE + HIST + TRAJ
IDX_NOTRAJ = [i for i, n in enumerate(NAMES) if n not in TRAJ]


def cell_val(r, key):
    if key is None:
        return None
    return r.m.get(key)          # 서빙이면 서빙 측정값(Row.m에 덮어씀), 이웃이면 이웃 측정값


def _stats(t, x):
    ok = ~np.isnan(x)
    if ok.sum() == 0:
        return [NAN] * 5
    tt, xx = t[ok], x[ok]
    if len(xx) >= 2 and tt.max() - tt.min() > 0.5:
        slope = float(np.polyfit(tt - tt[-1], xx, 1)[0])
    else:
        slope = 0.0
    return [float(xx.mean()), float(xx.min()), float(xx.max() - xx.min()), slope, float(xx[-1] - xx[0])]


def _nz(x, fill=0.0):
    return fill if x is None or (isinstance(x, float) and math.isnan(x)) else x


def decision_features(sess, i, cur, b, traj=None, sinr_row=None, want_seq=True):
    R = sess.rows
    r = R[i]
    sinr_row = sinr_row or {}
    cv = cell_val(r, cur)
    bv = cell_val(r, b)
    same = sorted((v[0] for k, v in r.m.items() if k[0] == cur[0] and k != cur), reverse=True)
    c_rsrp = cv[0] if cv else NAN
    if cur == r.sk and not math.isnan(r.sinr):
        c_sinr, meas = r.sinr, 1.0
    else:
        c_sinr, meas = sinr_row.get(cur, NAN), 0.0
    cb = band_of(cur[0])
    f = [c_rsrp, cv[1] if cv else NAN, cv[2] if cv else NAN, float(cur == r.sk), c_sinr, meas,
         bv[0] if bv else NAN, bv[1] if bv else NAN,
         (bv[0] - c_rsrp) if bv else NAN, (same[1] - c_rsrp) if len(same) > 1 else NAN,
         float(len(same)), float(cb == 1), float(cb == 5), float(cb == 7)]
    for band in BANDS:
        ks = [k for k in r.m if band_of(k[0]) == band and k[0] != cur[0]]
        if ks:
            k = max(ks, key=lambda k: r.m[k][0])
            f += [1.0, r.m[k][0], r.m[k][1], sinr_row.get(k, NAN)]
        else:
            f += [0.0, NAN, NAN, NAN]
    dt_prev = r.t - R[i - 1].t if i > 0 else NAN
    f += [r.age, dt_prev, _nz(r.speed, NAN), float(math.isnan(r.speed))] + [float(sess.act == a) for a in ACTS]

    # 과거 60초 (실제 시간 기준)
    win = list(sess.window(i, 60.0))
    t = np.array([R[j].t for j in win])
    cv_w = [cell_val(R[j], cur) for j in win]
    bv_w = [cell_val(R[j], b) for j in win]
    cx = np.array([v[0] if v else NAN for v in cv_w], float)
    bx = np.array([v[0] if v else NAN for v in bv_w], float)
    fresh = np.array([R[j].fresh for j in win])
    cx = np.where(fresh, cx, NAN)
    bx = np.where(fresh, bx, NAN)
    f += _stats(t, cx) + _stats(t, bx) + _stats(t, bx - cx)
    last_fresh = max((R[j].t for j in win if R[j].fresh), default=None)
    f += [float(np.mean(~np.isnan(cx))), float(np.mean(~np.isnan(bx))), float(len(win)),
          (r.t - last_fresh) if last_fresh is not None else 60.0]

    if traj is None:
        f += [NAN] * len(TRAJ)
    else:
        dwell, ho30, recent_b, since_b = traj
        f += [min(dwell, 300.0), float(ho30), float(recent_b), min(since_b, PP_S)]

    if not want_seq:          # 5차: 표 모델만 쓸 때 (판단 순간 미리 계산)
        return np.array(f, np.float32), None
    # 시퀀스
    seq = np.zeros((SEQ_LEN, SEQ_F), np.float32)
    lo = win[0]
    grid = r.t - SEQ_STEP * np.arange(SEQ_LEN - 1, -1, -1)
    js_all = np.searchsorted(sess.t, grid, side="right") - 1        # 각 격자 시각 이전의 마지막 행
    for n, j in enumerate(js_all):
        j = int(j)
        if j < lo or j > i:
            continue
        rj = R[j]
        c_ = cell_val(rj, cur)
        b_ = cell_val(rj, b)
        ns = sum(1 for k in rj.m if k[0] == cur[0] and k != cur)
        gap = rj.t - R[j - 1].t if j > 0 else 0.0
        seq[n] = [
            ((c_[0] + 90) / 20) if c_ else 0.0,
            ((_nz(c_[1], -12.0) + 12) / 6) if c_ else 0.0,
            ((b_[0] + 90) / 20) if b_ else 0.0,
            ((b_[0] - c_[0]) / 10) if (b_ and c_) else 0.0,
            ns / 10, float(c_ is None), float(b_ is None), float(rj.fresh),
            (r.t - rj.t) / 60, min(gap, 10.0) / 10]
    return np.array(f, np.float32), seq


def traj_from_ctx(c):
    since = min((c.t - ts for k, ts in c.left if k == c.b), default=PP_S)
    return (c.dwell, c.ho30, c.recent_b, since)


# ── 학습 표본 ─────────────────────────────────────────────────────────────

def stage1_samples(sess, sinr_tab=None):
    """실제 망이 옮긴 순간마다: 직전 행에서 본 정보 → 30초 안에 원래 셀로 돌아왔나(핑퐁)"""
    R = sess.rows
    out = []
    last_change, left, moves = R[0].t if R else 0.0, [], []
    for i in range(1, len(R)):
        a, r = R[i - 1], R[i]
        if r.sk == a.sk:
            continue
        c, b = a.sk, r.sk
        tq = a.t
        since_b = min((tq - ts for k, ts in left if k == b and tq - ts < PP_S), default=PP_S)
        traj = (tq - last_change, sum(1 for tm in moves if tq - tm < PP_S),
                any(k == b and tq - ts < PP_S for k, ts in left), since_b)
        ret = None
        for j in range(i + 1, len(R)):
            if R[j].t - r.t >= PP_S:
                ret = False
                break
            if R[j].sk == c:
                ret = True
                break
        if ret is None:
            ret = False if R[-1].t - r.t >= PP_S else None   # 세션 끝에서 잘린 경우는 뺀다
        tab, seq = decision_features(sess, i - 1, c, b, traj, sinr_tab[i - 1] if sinr_tab else None)
        best = None
        bv = -1e9
        for k, v in a.m.items():
            if k != c and k[0] == c[0] and v[0] > bv:
                best, bv = k, v[0]
        is_cand = best == b and b in a.m and a.m[b][0] - a.m[c][0] >= 3.0
        if ret is not None:
            out.append(dict(sess=sess.name, i=i - 1, tab=tab, seq=seq, y=float(ret), act=sess.act,
                            inter=c[0] != b[0], is_cand=is_cand))
        left = [(c, r.t)] + [(k, ts) for k, ts in left if r.t - ts < PP_S]
        moves.append(r.t)
        last_change = r.t
    return out


def future_delta(sess, i, key, h=10.0, tol=2.6):
    """h초 뒤 같은 셀(key)의 RSRP 변화. 핸드오버가 끼어도 이웃 목록에서 같은 셀을 찾아 만든다."""
    R = sess.rows
    v0 = cell_val(R[i], key)
    if v0 is None:
        return NAN
    target = R[i].t + h
    j = int(np.searchsorted(sess.t, target - tol, side="left"))
    best, bd = None, tol + 1
    while j < len(R) and R[j].t <= target + tol:
        if j > i and R[j].fresh:
            v = cell_val(R[j], key)
            if v is not None and abs(R[j].t - target) < bd:
                best, bd = v[0], abs(R[j].t - target)
        j += 1
    return NAN if best is None else best - v0[0]


def best_same_key(m, cur):
    best, bv = None, -1e9
    for k, v in m.items():
        if k != cur and k[0] == cur[0] and v[0] > bv:
            best, bv = k, v[0]
    return best


N_CAND = 3        # 2단계: 같은 주파수 후보를 센 순서로 최대 3개


def ho_within(sess, i, h=10.0):
    """행 i 이후 h초 안에 실제 망이 서빙 셀을 바꿨나 (경우 B)"""
    R = sess.rows
    cur = R[i].sk
    for j in range(i + 1, len(R)):
        if R[j].t - R[i].t > h:
            break
        if R[j].sk != cur:
            return True
    return False


def stage2_samples(sess, sinr_tab=None, h=10.0, a3_db=3.0):
    """3차 2단계 표본: "옮길래?" 순간(같은 주파수 최강 이웃이 서빙보다 a3_db 이상 셈, 보정 후)마다
    같은 주파수 후보 최대 N_CAND개 각각에 대해 (내 셀, 후보) 쌍 하나.
    정답: h초 뒤 내 셀 RSRP 변화 y_cur, 후보 RSRP 변화 y_cand (둘 다 보정값). 경우 B = h초 안에 실제 망이 옮김."""
    R = sess.rows
    out = []
    last_t = -1e9
    for i, r in enumerate(R):
        if not r.fresh or r.t - last_t < S2_MIN_GAP:
            continue
        cur = r.sk
        cands = sorted((k for k in r.m if k != cur and k[0] == cur[0]), key=lambda k: -r.m[k][0])[:N_CAND]
        if not cands or r.m[cands[0]][0] - r.m[cur][0] < a3_db:
            continue
        last_t = r.t
        hb = ho_within(sess, i, h)
        y_cur = future_delta(sess, i, cur, h)
        for rank, b in enumerate(cands):
            tab, seq = decision_features(sess, i, cur, b, None, sinr_tab[i] if sinr_tab else None)
            out.append(dict(sess=sess.name, i=i, tab=tab, seq=seq, act=sess.act, rank=rank,
                            y_cur=y_cur, y_cand=future_delta(sess, i, b, h), ho10=hb))
    return out

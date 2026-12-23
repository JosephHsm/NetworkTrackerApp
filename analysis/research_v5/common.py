"""5차 연구 공용 모듈 (12/22~, 4차 코드에서 복사, 결과 폴더만 research_v5): 데이터 로드(이웃 값 보정 포함), 세션 분할, 저장 도우미.

3차와 다른 점 (viz_build/research_v4.html 5번 항목):
- 기존 5초 데이터(12/02 전, "old")와 새 데이터(12/02부터, 앱 v1.5~1.6, "new")를 함께 읽는다.
- 분할: 새 데이터만 날짜 단위 5묶음으로 나눠 평가·검증에 쓰고, 기존 데이터는 언제나 학습에만 쓴다 (묶음 번호 -1).
- 이동수단에 KTX 추가. 12/05 차량+도보 혼합 세션은 모델 입력에서는 차량으로 둔다.
- LOCK_AFTER: 12/19 뒤에 새로 측정하는 세션은 최종 검증용으로 잠가 둔다.

설계(3차): viz_build/research_v3_architecture.html
- 이웃 목록에서 읽은 값에 보정값을 더한다: 같은 주파수 CORR(기본 +3 dB), 다른 주파수 CORR_INTER.
  환경변수 RV3_CORR / RV3_CORR_INTER로 바꾼다. 결과 폴더도 보정값별로 나뉜다(research_v3/c3 등).
- 셀 구분 키는 (EARFCN, PCI). 이웃 cell_id는 쓸 수 없다.
- 모든 시간 계산은 실제 시간(초) 기준이다. 행 수로 시간을 대신하지 않는다.
- LOCK_AFTER 이후 날짜의 측정 세션은 최종 검증(--final) 전까지 열지 않는다.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import pickle
from pathlib import Path

import sys

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):      # Windows 콘솔(cp949)에서 한글·기호 출력 오류 방지
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "trackingcsv" / "new"
def _envf(name, default):
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


CORR = _envf("RV3_CORR", 3.0)              # 같은 주파수 이웃 값 보정 (dB)
CORR_INTER = _envf("RV3_CORR_INTER", 0.0)  # 다른 주파수 이웃 값 보정 (dB) — 0단계 점검 후 정함
TAG = f"c{CORR:g}" + (f"_i{CORR_INTER:g}" if CORR_INTER else "")
BASE_OUT = ROOT / "analysis_output" / "research_v5"
OUT = BASE_OUT / TAG

H = _envf("RV4_H", 10.0)   # 4차: 2단계 예측 범위(초). 환경변수 RV4_H=10/20/30. 예측 결과 폴더도 나뉨(pred_h10 등)
LOCK_AFTER = "20261219"   # 4차: 이 날짜보다 뒤에 측정한 세션은 잠가 둔다
NEW_FROM = "20261202"     # 이 날짜부터 새 데이터(앱 v1.5~, 1초 이하 행)
STALE_MS = 8000           # allCellInfo가 이보다 오래되면 동결 값 (ho_review와 같다)
PP_S = 30.0               # 핑퐁 판정 창 (초)
WEAK = -105.0             # 약전계 기준 (dBm)
DT_CAP = 10.0             # 한 행이 대표하는 시간 상한 (수집 공백이 길 때 과대 가중 방지)
A3_DB = 3.0               # 이동 후보 기준: 같은 주파수 이웃이 서빙보다 3 dB 이상
ACTS = ("car", "subway", "walking", "home", "ktx")
BANDS = (1, 5, 7)         # LG U+ LTE 대역 (B1 2.1G, B5 850M, B7 2.6G)
N_FOLDS = 5


def band_of(earfcn: int) -> int:
    e = int(earfcn)
    if 0 <= e < 600:
        return 1
    if 1200 <= e < 1950:
        return 3
    if 2400 <= e < 2650:
        return 5
    if 2750 <= e < 3450:
        return 7
    return 0


# 12/19 사용자 확인: 파일 이름의 이동수단 라벨이 틀린 세션 (원본 파일 이름은 그대로 둔다)
ACT_OVERRIDE = {
    "network_log_20261203_062847_other.csv": "ktx",
    "network_log_20261206_113409_subway.csv": "ktx",
    "network_log_20261202_190315_unknown.csv": "subway",
    "network_log_20261205_134050_unknown.csv": "car",     # 차량 + 도보 혼합 → 모델 입력에서는 차량
}


def activity(path: str) -> str:
    name = os.path.basename(path)
    if name in ACT_OVERRIDE:
        return ACT_OVERRIDE[name]
    for a in ACTS:
        if path.endswith(f"_{a}.csv"):
            return a
    return "car"   # 8월 _unknown 두 건은 차량 (build_viz.py 근거)


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


class Row:
    """측정 한 행. m: {(earfcn, pci): (rsrp, rsrq, rssi)} — 서빙 셀은 서빙 측정값으로 덮어쓴다."""
    __slots__ = ("t", "dt", "sk", "fresh", "age", "m", "sinr", "speed", "ho_flag", "pp_flag")

    def __init__(self, t, sk, fresh, age, m, sinr, speed, ho_flag, pp_flag):
        self.t, self.sk, self.fresh, self.age, self.m = t, sk, fresh, age, m
        self.sinr, self.speed, self.ho_flag, self.pp_flag = sinr, speed, ho_flag, pp_flag
        self.dt = 0.0


def parse_neighbors(js) -> dict:
    """이웃 JSON → {(earfcn, pci): (rsrp, rsrq, rssi)} — LTE, RSRP·PCI·EARFCN 있는 것만. 순서 보존."""
    try:
        a = json.loads(js)
    except Exception:
        return {}
    out = {}
    for x in a:
        if not isinstance(x, dict) or x.get("type") != "LTE":
            continue
        if x.get("rsrp") is None or x.get("pci") is None or x.get("earfcn") is None:
            continue
        out[(int(x["earfcn"]), int(x["pci"]))] = (float(x["rsrp"]), _f(x.get("rsrq")), _f(x.get("rssi")))
    return out


class Session:
    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)
        self.act = activity(path)
        self.date = self.name.split("_")[2]
        self.era = "new" if self.date >= NEW_FROM else "old"
        d = pd.read_csv(path, low_memory=False).sort_values("timestamp", kind="stable").reset_index(drop=True)
        rows = []
        self.skipped = 0
        for r in d.itertuples(index=False):
            if not (_f(r.serving_freq_arfcn) == _f(r.serving_freq_arfcn) and _f(r.serving_pci) == _f(r.serving_pci)
                    and _f(r.rsrp_dbm) == _f(r.rsrp_dbm)):
                self.skipped += 1          # 4차: 서빙 LTE 셀 정보가 없는 행 (새 데이터에 일부) — 건너뜀
                continue
            m = parse_neighbors(r.neighbors_json)
            sk = (int(r.serving_freq_arfcn), int(r.serving_pci))
            if CORR or CORR_INTER:          # 이웃으로 찍힌 값만 보정 (서빙 값은 아래에서 덮어씀)
                m = {k: ((v[0] + (CORR if k[0] == sk[0] else CORR_INTER)),) + v[1:] for k, v in m.items()}
            m[sk] = (float(r.rsrp_dbm), _f(r.rsrq_db), _f(r.rssi_dbm))   # ho_review.frames와 같은 순서 규칙
            age = _f(r.cell_info_age_ms)
            rows.append(Row(
                t=r.timestamp / 1000.0, sk=sk, fresh=not (age > STALE_MS), age=0.0 if math.isnan(age) else age / 1000.0,
                m=m, sinr=_f(r.sinr_snr_db), speed=_f(r.gps_speed_ms),
                ho_flag=str(r.handover_detected).lower() == "true",
                pp_flag=str(r.ping_pong_detected).lower() == "true"))
        for a, b in zip(rows, rows[1:]):
            a.dt = min(max(b.t - a.t, 0.0), DT_CAP)
        self.rows = rows
        self.t = np.array([r.t for r in rows])

    def __len__(self):
        return len(self.rows)

    def window(self, i: int, sec: float = 60.0) -> range:
        """행 i 시점 기준 최근 sec초 안의 행 (i 포함, i 이후는 절대 포함하지 않음)"""
        lo = int(np.searchsorted(self.t, self.t[i] - sec, side="right"))
        return range(lo, i + 1)


def session_files(final: bool = False) -> list[str]:
    files = sorted(glob.glob(str(DATA / "*.csv")))
    if final:
        return files
    return [f for f in files if os.path.basename(f).split("_")[2] <= LOCK_AFTER]


def locked_files() -> list[str]:
    files = sorted(glob.glob(str(DATA / "*.csv")))
    return [f for f in files if os.path.basename(f).split("_")[2] > LOCK_AFTER]


def load_sessions(final: bool = False, use_cache: bool = True) -> list[Session]:
    files = session_files(final)
    if final:
        files = locked_files()
    key = hashlib.sha1(("|".join(f"{f}:{os.path.getmtime(f)}:{os.path.getsize(f)}" for f in files) + TAG).encode()).hexdigest()[:12]
    cache = OUT / "cache" / f"sessions_{'final' if final else 'dev'}_{key}.pkl"
    if use_cache and cache.exists():
        with open(cache, "rb") as fp:
            return pickle.load(fp)
    ss = [Session(f) for f in files]
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as fp:
            pickle.dump(ss, fp)
    return ss


def data_hash(sessions) -> str:
    h = hashlib.sha1(TAG.encode())
    for s in sessions:
        h.update(s.name.encode())
        h.update(str(len(s)).encode())
    return h.hexdigest()[:12]


# ── 세션 분할 (8절) ─────────────────────────────────────────────────────────

# 4차: 새 데이터 날짜 → 묶음. 같은 날 세션은 같은 묶음. 12/04·12/13은 작아서 한 묶음.
NEW_FOLDS = {"20261202": 0, "20261203": 1, "20261204": 2, "20261213": 2, "20261205": 3, "20261206": 4}


def make_folds(sessions, k: int = N_FOLDS) -> dict[str, int]:
    """새 데이터는 날짜별 묶음(NEW_FOLDS), 기존 데이터는 -1(언제나 학습)."""
    fold = {}
    for s in sessions:
        if s.era == "old":
            fold[s.name] = -1
        else:
            if s.date not in NEW_FOLDS:
                raise KeyError(f"새 데이터 날짜 {s.date}의 묶음이 정해지지 않음 (common.NEW_FOLDS)")
            fold[s.name] = NEW_FOLDS[s.date]
    return fold


def split(fold: dict[str, int], k_outer: int):
    """바깥 묶음 k_outer = 평가. 나머지 4묶음 + 기존 데이터(-1) = 학습 영역. 그중 (k_outer+1)%5 = 정책 검증 묶음."""
    train_folds = [-1] + [j for j in range(N_FOLDS) if j != k_outer]
    val_fold = (k_outer + 1) % N_FOLDS
    return train_folds, val_fold


def names_in(fold: dict[str, int], folds) -> list[str]:
    fs = set(folds) if not isinstance(folds, int) else {folds}
    return sorted(n for n, j in fold.items() if j in fs)


# ── 저장 ────────────────────────────────────────────────────────────────

def _default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, tuple):
        return list(x)
    return str(x)


def dump(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_default), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(obj, ensure_ascii=False, default=_default) + "\n")


def read_jsonl(path: Path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out

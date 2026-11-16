# 2차 연구 코드 (2026-11-16~)

설계: `viz_build/research_architecture.html` (3판). 1차 코드(`analysis/research_v1/`)는 쓰지 않는다.
모든 명령은 저장소 루트에서 실행한다. 결과는 `analysis_output/research_v2/`.

## 실행 순서

```bash
python -B analysis/research_v2/run_stage0.py                         # 0단계 점검 ①~⑦ (수 초)
python -B analysis/research_v2/run_predictors.py --workers 20        # 1·2단계 단독 비교 + 정책용 예측 모델
python -B analysis/research_v2/run_policies.py --mode baselines      # 실제 망·고정 A3·자동 최적 규칙·표 Q
python -B analysis/research_v2/run_policies.py --mode hp             # A 구성에서 정책 설정 고르기
python -B analysis/research_v2/run_policies.py --mode grid           # 전체 조합 72구성 × 5분할 × 시드 2 (7-1절)
python -B analysis/research_v2/run_policies.py --mode main           # 주 실험 A·B·C·D × 정책 2 × 시드 5 (7절)
python -B analysis/research_v2/run_policies.py --mode aux            # 보조 실험
python -B analysis/research_v2/run_policies.py --mode s2             # 확장 S2 (탐색적)
python -B analysis/research_v2/summarize.py                          # 표·지표 집계 → summary.json / summary.md
python -B -m unittest discover -s analysis/research_v2 -p "test_*.py"
```

`run_policies.py`는 작업마다 결과를 한 줄씩 `policy/{mode}.jsonl`에 쓴다. 중간에 멈춰도 다시 돌리면 끝난 작업은 건너뛴다.
`--limit N`으로 앞의 N개만 돌려 시간을 잴 수 있다. `--dry`는 작업 목록만 센다.

## 파일

| 파일 | 내용 |
|---|---|
| `common.py` | CSV → 세션(행마다 셀 측정 사전), 날짜 묶음 5분할, 잠금 세션(`LOCK_AFTER` 이후 날짜) |
| `env.py` | 재생 환경: 이동 후보, 보류 가정 G1·G2·G3, S1·S2, 초 단위 지표, 할인된 보상 성분, 공통 선택 기준 `score` |
| `sinr.py` | 이웃 셀 SINR 추정기 (선형 Huber · LightGBM Huber δ=2) |
| `features.py` | 4절 공통 입력 (표 특징 + 60초 시퀀스), 1·2단계 학습 표본 |
| `prep.py` | 바깥 묶음별 캐시: SINR 표, 표본 |
| `predictors.py` | 1단계 rule·logistic·xgb·lgbm·gru, 2단계 persist·trend·lgbm·gru·lstm |
| `rules.py` | 고정 A3, 자동 최적 규칙(Optuna 탐색 공간) |
| `policy.py` | 표 Q · Double DQN · PPO · 직접 읽기(E), 라그랑주 자동 조정, 예측값 공급기(Bank) |
| `run_*.py`, `summarize.py` | 실행기·집계 |

## 지켜지는 규칙 (코드 위치)

- 평가 묶음은 고르는 데 쓰지 않는다: 설정 선택은 학습 4묶음 중 검증 묶음 `(k+1)%5`로만 (`common.split`).
- 정책 학습 세션에 들어가는 예측값은 그 세션 묶음을 빼고 학습한 모델이 낸다 (`policy.Bank`).
- SINR 추정기도 바깥 묶음 k의 학습 세션으로만 학습한다 (`prep.sinr_model`).
- 행 i의 특징은 행 i 이후를 잘라내도 같아야 한다 (`test_features_do_not_use_future_rows`).

## 아직 없는 것

- 잠근 새 세션 최종 검증(R10): 설정을 모두 고정한 뒤 31세션 전체로 다시 학습해 잠금 세션에 1회 적용하는 실행기.
- 결과 페이지(HTML): 결과가 나온 뒤 `summary.json`을 읽어 따로 만든다.

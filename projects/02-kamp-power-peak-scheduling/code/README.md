# DIEM — 최대수요전력 예측·요금연동 생산 스케줄링·당일 경보

제6회 K-인공지능 제조데이터 분석 경진대회 ⑤ 자원 최적화 — 소스코드 제출본

전날 예측(A) → 요금연동 생산 재배치(A 최적화) → 당일 1시간 선행 경보(B) → 경보 시 남은 계획 재최적화(A+B 폐루프).
모든 파일명은 영문(Windows 압축 호환).

## 제출물 대응
| 요구 항목 | 위치 |
|---|---|
| 소스코드 + requirements.txt | `code/`, `prediction/`, `notebooks/`, `requirements.txt` |
| 학습용 데이터 | `data/okm_augumented_2021.csv` (대회 원본), `code/okm_clean_2021.xlsx` (전처리본) |
| README | 이 파일 |
| 테스트데이터 예측결과 | `predictions/test_predictions.csv` (테스트 기간 2021-08-30 ~ 09-14, 384시간) |

## 폴더 구성
```
data/           대회 원본 데이터 (okm_augumented_2021.csv)
code/           전처리·최적화·경보·통합 실행 코드 (이 폴더에서 실행)
prediction/     A·B 예측 모델 노트북 + 동결 설정·최종 확인 결과(final_frozen/)
predictions/    테스트 기간 예측결과 파일
results/
  A_methods/    스케줄링 기법 5종 비교(선택 기간), 기존안(하루 최대 최소화) 테스트 기간 결과
  A_tariff/     요금연동 A: T=215/210/205/200 × δ=0/10/20/30 일별 결과와 보고서 표
  B_alarm/      B 경보 테스트 기간 1회 검증 결과
  B_tariff/     B 요금층(T 초과·R 갱신 위험) 결과, δ_B 민감도(선택 기간)
  AB_closed_loop/select|final   A+B 폐루프(T=210) 결과 + 05_tariff_metrics.csv
figures/        보고서 그림
notebooks/      B 경보 설명 노트북
```

## 기간 구분
| 구분 | 기간 | 용도 |
|---|---|---|
| 학습 | 2021-01-01 ~ 07-04 | 피크 기준(P90 180kW·P95 185kW) 산정, 초기 학습 |
| 선택(Selection) | 2021-07-05 ~ 08-29 | 피처·모델·경보 규칙·T·δ 선택 |
| 테스트(FINAL) | 2021-08-30 ~ 09-14 | 동결 후 1회 평가 (383시간 + 계측 결측 1시간) |

모든 평가는 주 단위 롤링: 매주 평가 시작 전 자료만으로 다시 학습함.

## 동결 설정
| 구성 | 설정 |
|---|---|
| A 예측 | LightGBM 분위수(α=0.65) 3시드(42·7·2024) 앙상블, 16피처 (`code/frozen_config.json`) |
| B 예측 | LGB_PeakW_Q65 3시드 앙상블, 16피처, 180kW 이상 가중치 2·185kW 이상 3 (`code/B_frozen_config.json`) |
| A 최적화 | Beam Search(폭 20, 깊이 8), ±2시간 이동, 이동예산 20%, 시간별 상한 = 과거 P95, 신규가동 ≤2·중단 ≤2시간, 하루 총생산량 보존 |
| 요금연동 목적함수 | J = 50·max(0, 예측최대+δ_A−T) + 예측최대 + 0.05·이동% + 0.05·인건비할증% |
| 관리상한 | 대표 T = 210kW (215/205/200은 민감도), δ_A = 20kW, 예측최대+δ_A > T인 날만 재배치 |
| B 경보 | Rule1: pred ≥ 177.5 / Rule2: pred<177.5 & 8시간 평균 ≥178 & 16~19시 / 매우 위험: pred ≥ 185 |
| B 요금층 | T 초과위험: pred+δ_B > T, R 갱신위험: pred+δ_B > R(=222kW), δ_B = 0 |
| A+B 재최적화 | 트리거 R위험 > T위험 > 매우 위험, 하루 1회 시도, 현재 시각 이후만 변경, 안전게이트 3개(잔여 피크 감소·180kW 시간 비증가·B 예측 비악화) |

## 실행 환경
- Python 3.11, 패키지 버전은 `requirements.txt`에 고정 (이 버전으로 깨끗한 가상환경에서 노트북·B 경보·A+B 폐루프 재실행 시 제출 결과와 일치함을 확인)
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cd code
```
- 노트북 실행에는 Jupyter가 추가로 필요함: `pip install notebook`

## 실행 순서 (code/ 폴더에서)
| 순서 | 명령 | 출력 | 소요(참고) |
|---|---|---|---|
| 1 | `python preprocess.py ../data/okm_augumented_2021.csv okm_clean_2021.xlsx` | 전처리본 (포함된 파일과 셀 단위로 동일) | 수 초 |
| 2 | `prediction/` 폴더에서 `power_peak_prediction.ipynb`를 위에서 아래로 실행 | 피처 조합 선택·테스트 1회 결과·배포 모델 (`prediction/rerun_output/`, 제출 시 결과는 `prediction/final_frozen/`와 동일함을 확인) | 약 3분 |
| 3 | `python run_compare.py select` | 스케줄링 기법 5종 비교 (선택 기간) | 수십 분 |
| 4 | `python run_ladder.py 215,210,205,200 0,10,20,30 ../results/A_tariff/ladder_daily.csv` | 요금연동 A 일별 결과 | T 1개당 10분 이상 |
| 5 | `python ladder_tables.py` | 보고서 표 (복사본 날 7/30 제외) | 수 초 |
| 6 | `python build_R_actual_daily.py okm_clean_2021.xlsx ../results/A_tariff/ladder_daily.csv R_actual_daily.csv` | 일별 요금 기준선 R | 수 초 |
| 7 | `python b_stage7_final_once.py --input okm_clean_2021.xlsx --confirm FINAL_FROZEN --outdir ../results/B_alarm_rerun` | B 경보 테스트 1회 검증 | 수 분 |
| 8 | `python b_tariff_final.py --predictions ../results/B_alarm/01_final_pred_alarm_detail.csv --r-daily R_actual_daily.csv --T 210 --outdir ../results/B_tariff/final_rerun` | B 요금층 | 수 초 |
| 9 | `python ab_integrated_final.py --start 2021-07-05 --end 2021-08-29 --out ../results/AB_closed_loop/select` | A+B 폐루프 (선택) | 수십 분 |
| 10 | `python ab_integrated_final.py --start 2021-08-30 --end 2021-09-14 --out ../results/AB_closed_loop/final` | A+B 폐루프 (테스트) | 10분 내외 |
| 11 | `python ab_tariff_metrics.py ../results/AB_closed_loop/select ../results/AB_closed_loop/final` | 요금·운영 지표 | 수 초 |
| 12 | `python make_test_predictions.py` | `predictions/test_predictions.csv` | 수 초 |
| 13 | `python figs_ladder.py; python figs_ab.py` | 보고서 그림 | 수 초 |

- 7번은 테스트 기간 재튜닝 방지를 위해 같은 출력 폴더에서 두 번 실행되지 않도록 잠금 파일을 남김. 다시 돌릴 때는 새 `--outdir`을 지정.
- 3번 다음 `python run_final_opt.py`(기존안 테스트 기간 재배치, `opt_results/`)와 `python run_scen.py`(시나리오 비교)는 보조 결과용.
- 예측 모델 비교·기여도·경보 비교 그림(`figures/report_v3/`): `python an_v3.py` → `python an_alarm3.py` → `python an_err_v3.py` → `python figs_v3.py` (3번·`run_final_opt.py` 결과 필요).
- 기존 결과는 `results/`에 이미 들어 있으므로 5·6·8·11·12번은 바로 실행해 결과를 확인할 수 있음.

## 테스트데이터 예측결과 (`predictions/test_predictions.csv`)
| 컬럼 | 의미 |
|---|---|
| 시각, 날짜, 시간 | 2021-08-30 00시 ~ 09-14 23시 (384행, 9/8 12시는 계측 결측) |
| 실측_최대15분_kW | 실제 시간 내 15분 최대수요 |
| A_전날예측_kW | A: 전날 23시에 낸 다음 날 예측 (동결 모델) |
| B_1시간전예측_kW | B: 1시간 전 예측, 경보 판정에 쓴 값 (노트북 값과 동일) |
| B_경보, B_경보단계 | 최종 경보 여부와 단계 (정상/주의/위험/매우 위험) |
| 원래_생산계획, A재배치_생산계획_T210, AB폐루프_최종_생산계획_T210 | 시간별 생산량 계획 |
| A재배치_실측보정_kW, AB폐루프_실측보정_kW | 계획 변경 후 추정 전력 = 실측 + (변경 후 예측 − 원래 예측) |
| 실제피크_180이상 | 실측 ≥ 180kW 여부 |

테스트 기간 성능 (383시간, 피크 56시간)
| 항목 | 값 |
|---|---|
| A 전날예측 | MAE 7.885 kW, 피크 MAE 6.832 kW |
| B 1시간전예측 | MAE 6.229 kW, 피크 MAE 5.101 kW (노트북·경보 스크립트 값이 정확히 일치) |
| B 경보 | 피크 56시간 중 53시간 포착(Recall 94.6%), 정밀도 58.2%, 185kW 이상 33시간 전부 포착 |

환경 주의: LightGBM은 4.6.0에 고정함. 4.7.0에서는 B(피크 가중) 모델의 분할이 달라져 B 예측·경보·A+B 결과가 소폭 달라짐(A 모델은 두 버전에서 동일).

## 핵심 결과 (실측 보정 = 모델 기반 추정)
- 요금연동 A (선택 기간, T=210, δ=20): T 초과 9일·43.0kW → 3일·14.5kW. 기존안(하루 최대 최소화) 3일·20.4kW보다 초과량 29% 적음.
- A+B 폐루프 (선택 기간, T=210): 3일·14.1kW. 재최적화 28회 시도·10회 적용, B 연계 추가 효과는 작음.
- 테스트 기간: 실측 최대 204kW라 T=210 초과 없음 → 요금 효과 검증 불가. 운영 지표(실측 보정 180kW 이상 시간) 56 → A 40 → A+B 37.
- 요금적용전력: 실제 기준선 R = 222kW(1/29·7/19 기록)로 분석 기간 절감 0kW. 7/19는 전날 예측 184kW로 놓친 날.

## 주의
- 7/30은 복사본 날(다른 날 전력값의 복제)이라 요금 지표에서 제외함.
- A·A+B 감축량은 실제 개입 후 계측값이 아니라 모델 기반 반사실 시뮬레이션임.
- 계약전력·단가 미확인으로 기본요금 금액은 산정하지 않음. R 산정에서 계약전력 30% 하한도 반영하지 않음.
- 기상 실측값을 예보 대용으로 사용한 오프라인 평가임.
- 선택 기간 B 예측(`results/B_tariff/select/B_select_predictions.csv`)은 B 경보 선택 단계에서 생성된 파일을 그대로 사용함.

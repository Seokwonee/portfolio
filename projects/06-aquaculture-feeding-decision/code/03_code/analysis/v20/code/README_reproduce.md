# v20 코드 묶음 재현 안내

폴더 구조(압축 해제 위치 기준)
- `v15/data/clean_30min.csv` : 입력(품질점검 후 30분 평균, 구간 끝 시각)
- `v15/code/qc.py` : 위 파일을 만든 품질점검 코드(원본 1분 자료 필요, 재현 필수 아님)
- `v20/code/` : 스크립트
- `v20/ref_v17/` : v17 비교용 최소 자료(v17 예측의 h=1..4 q90/q10 추출본, v17 환수 결과 2개, v17 코드 2개)
- `v20/results/` : 결과 CSV 46개 (npz는 용량 때문에 제외, 실행 시 재생성)
- `v20/figures/` : 그림 1~5
- `v20/v20_*.md` : 본문·표·주장표·변경기록

실행 (Windows·macOS·Linux 공통): `cd v20/code` → `python run_all.py` (약 11분)
- 필요: Python 3.9+, numpy, pandas, matplotlib (문서 표 생성에만 tabulate)
- 한글 폰트 자동 탐색, 없으면 환경변수 V19_FONT=폰트파일경로
- 끝나면 산출물 51개가 이번 실행에서 새로 생성됐는지 검사(빠지면 실패)
- 원본과 비교: `python check_repro.py <원본 results> <재실행 results>` (셀 값 비교)

| 스크립트 | 역할 |
|---|---|
| f2_forecasts.py | 점예측 P/S24/LR(수온), P/LR(DO), h=1~48, 주별 확장창 재적합 |
| calib.py [α] [rank] | 표본 밖 한계분위수 + 과거 14일 경험적 경로 잔차 보정 |
| c0_check_v17.py | v17 지적 확인 (ref_v17 사용) |
| c1_coverage.py | 경로 포함률 전체·주별 |
| c2_accuracy.py | 점예측 MAE |
| sim2.py | 급이·환수 시뮬레이터(정책 공통) |
| run2.py | 주 정책 P0/P1/P2/P1F/P3/Oracle |
| sens2.py stab/feed/p3/alpha/lohwo | 민감도·LOHWO |
| diag_p3.py | P3 계획-실행 정렬(일일계획 고정) |
| stats2.py | 환수 차이 재표집, v17 비교, 전력 시나리오, 경로위반 결정·사건 |
| t_invariants.py, t_leak.py | 모형 타당성, 미래정보 누설 시험(파이프라인 재생성) |
| figs2.py, make_tables.py | 그림, 문서 표 |
| tfm_run_all.py 결과.csv [모델] [이름] | TimesFM 연결·정확도·포함률·정책 비교 한 번에 (tfm_hook.py 호출) |
| run_all.py, check_repro.py | 전체 실행·산출물 검사, 재현 비교 |

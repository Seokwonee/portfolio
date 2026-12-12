# 정석원 | 데이터와 시뮬레이션으로 생산·재고 운영을 개선하는 산업공학도

동국대학교 산업시스템공학과 (2028.02 졸업 예정) · 평점 4.15 / 전공 4.30 (4.5 만점)

> 수요가 흔들려도 부족과 과잉 사이에서 가장 싼 결정을 찾는 일에 관심이 많음.
> 예측 → 시뮬레이션 → 최적화로 이어지는 의사결정 파이프라인을 직접 만들고, 바꾸기 전에 데이터로 먼저 검증함.

## 대표 프로젝트

| | 프로젝트 | 한 줄 성과 |
|---|---|---|
| 🏆 | [가상 공장 생산·재고 운영 대회 (IOG)](projects/01-iog-production-inventory/README.md) | 생산·발주 결정 프로그램 개발 → **71팀 중 최종 1위** |
| ⚙️ | [공장 운영 시뮬레이터 자동 실험](projects/02-factory-simulator-dispatching/README.md) | 작업 배정 규칙 설계, 65개 조건 자동 실험 → 5개 규칙 중 최고 점수 |
| 📦 | [바이오가스 시설 위치·물량 배분 최적화](projects/04-biogas-facility-milp/README.md) | MILP 수리모형 담당 → 학회 경진대회 우수상 (팀) |

## 기술 스택
- **분석·최적화:** Python (pandas, numba, scikit-learn, LightGBM), R, SQL, 수리최적화(MILP), Tabu Search
- **시뮬레이션:** Arena, Python 재현 시뮬레이터, 몬테카를로 시나리오 생성
- **기타:** Excel 자동화(openpyxl), Django · SQLite, HTML · JavaScript

## 전체 프로젝트

| # | 프로젝트 | 분야 | 사용 기술 | 핵심 결과 |
|---|---|---|---|---|
| 1 | [가상 공장 생산·재고 운영 대회 (IOG)](projects/01-iog-production-inventory/README.md) | 생산·재고 | Python · numba · 확률적 최적화 · 재현 시뮬레이터 | 공식 순위 13위(11.11) → 1위(11.17) → 최종 1위 / 71팀 |
| 2 | [공장 운영 시뮬레이터 자동 실험](projects/02-factory-simulator-dispatching/README.md) | 생산·시뮬레이션 | HTML · JavaScript | 제안 규칙 평균 3,177점, 비교한 5개 규칙 중 최고 |
| 3 | [엘리베이터 혼잡 개선 시뮬레이션](projects/03-elevator-simulation/README.md) | 시뮬레이션 | Arena | 평균 대기시간 50.3초 → 39.5초 (21% 감소) |
| 4 | [바이오가스 시설 위치·물량 배분 최적화](projects/04-biogas-facility-milp/README.md) | 공급망·최적화 | Python · 수리최적화(MILP) · 공공데이터 | 1,500억 원 투자 시 바이오가스 생산량 지역별 48~260% 증가 (경기 +48% · 충남 +156% · 경북 +260%) |
| 5 | [작물 시뮬레이션 결과 자동 정리 프로그램](projects/05-simulation-result-automation/README.md) | 데이터 자동화 | Python · openpyxl · Excel | 자동화 프로그램 8종, 2개 작물·4개 지역에 적용 |
| 6 | [작물 수확량 예측 웹사이트 데이터 갱신](projects/06-farmpredict-data-update/README.md) | 데이터 자동화 | Python · Django · SQLite | 일별 55,115건 날씨 데이터 반영 (약 160개 지역) |
| 7 | [수확량 예측 프로그램 경량화](projects/07-model-distillation/README.md) | 예측 모델 | Python · scikit-learn · 지식증류 | 예측 속도 약 1,900배, 메모리 12.5배 개선 |
| 8 | [태양광 발전량 예측 대회 (POSTECH OIBC)](projects/08-solar-forecast-oibc/README.md) | 예측 모델 | Python · LightGBM | 기준 모델 대비 정산금 약 5,014만 원 증가 |
| 9 | [야구 경기 선수 기용 자동 결정 프로그램](projects/09-baseball-lineup-tabu/README.md) | 의사결정·탐색 | Python · Tabu Search | 이상 상황 180가지를 넣어 시험 → 오류 0건 |
| 10 | [수확 전 수확량 조기예측 모델](projects/10-early-yield-prediction/README.md) | 예측 모델 | Python · 회귀분석 · 교차검증 | 양파 수확 7개월 전, 배추 1개월 전부터 예측 가능 (R² 0.80 이상 기준) |
| 11 | [배추 수확량 예측 머신러닝 모듈](projects/11-cabbage-yield-ml/README.md) | 예측 모델 | Python · 회귀분석 · 머신러닝 4종(LR·RF·SVR·DT) | 의사결정나무 모델이 가장 정확 (R² 0.83) |
| 12 | [세대 간 상담 자동 매칭 시스템 설계](projects/12-matching-system-design/README.md) | 시스템 설계 | Use Case · 데이터 흐름도(DFD) · ERD | 영문 설계 보고서 31쪽 |

## 학력 · 자격 · 수상
- 동국대학교 산업시스템공학과 (2022.03 입학, 2028.02 졸업 예정) — 학기우등생 3회, 25-2학기 수석·전액장학
- 데이터분석 준전문가 ADsP · SQL 개발자 SQLD (사전점수 합격, 최종 발표 대기) · TOEIC Speaking IM3
- 한국산업경영시스템학회 대학생 프로젝트 경진대회 우수상 (팀)
- 동국대학교 공과대학 어드벤처디자인 경진대회 장려상
- 대한민국 해군 병장 만기전역 · 해군 소장 표창 (정보작전참모부장 수행운전병)

## 활동
- Simulation-Based Optimization Lab 학부연구생 (2026.01 ~ 2026.08)
- 산업시스템공학과 R언어 스터디장 (2026.10 ~ 2026.11)
- 동국대학교 동아리연합회 사회분과장

## 연락
- Email: koreaseokwonee@gmail.com


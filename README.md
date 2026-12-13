# 정석원 | 데이터와 시뮬레이션으로 생산·재고 운영을 결정하는 산업공학도

동국대학교 산업시스템공학과 (2028.02 졸업 예정) · 평점 4.15 / 전공 4.30 (4.5 만점)

> 수요가 흔들려도 **부족과 과잉 사이에서 가장 싼 결정**을 찾는 일을 함.
> 예측 → 시뮬레이션 → 최적화로 이어지는 의사결정 파이프라인을 직접 만들고, **바꾸기 전에 데이터로 먼저 검증**함.

## 핵심 역량

| 역량 | 근거 프로젝트 |
|---|---|
| **생산·재고 의사결정 최적화** — 확률적 계획(SAA), 로트사이징(Wagner–Whitin), 스케줄링(NEH·IG·Tabu), MILP | [IOG 71팀 중 1위](projects/01-iog-production-inventory/README.md) · [KAMP 생산 재배치](projects/02-kamp-power-peak-scheduling/README.md) · [바이오가스 MILP 우수상](projects/04-biogas-facility-milp/README.md) |
| **시뮬레이션 기반 운영 분석** — 이산사건(Arena), 공장 시뮬레이터 자동 실험, 리플레이 백테스트 | [FJSP 디스패칭·AMR](projects/03-fjsp-dispatching-amr/README.md) · [엘리베이터 Arena](projects/05-elevator-simulation/README.md) |
| **제조 데이터 예측·검증** — 분위수 회귀, 시계열, 이상탐지(SPC×AI), 공정한 검증 설계 | [KAMP 전력피크](projects/02-kamp-power-peak-scheduling/README.md) · [관리도 vs AI](projects/07-ai-spc-anomaly-detection/README.md) · [OIBC 태양광](projects/08-solar-forecast-oibc/README.md) |

## 대표 프로젝트

| | 프로젝트 | 한 줄 성과 |
|---|---|---|
| 🏆 | [**01. 가상 공장 생산·재고 통합 최적화 (IOG)**](projects/01-iog-production-inventory/README.md) | 수요 시나리오 2,000개 위에서 생산·발주·작업순서를 매일 결정하는 모듈 개발·운영 → **71팀 중 1위, 최종 이익 4억 3,323만 원** |
| ⚡ | [**02. 제조현장 전력피크 예측 + 생산 재배치 (KAMP)**](projects/02-kamp-power-peak-scheduling/README.md) | 정답 누수 변수 발견, 공용 채점기 설계 → 피크 재현율 62.5→94.6%, 고부하 시간 −32.1% |
| ⚙️ | [**03. FJSP 공장 시뮬레이터 자동 실험**](projects/03-fjsp-dispatching-amr/README.md) | 수동 시뮬레이터를 자동 실험 구조로 개조, 65개 조건 비교 → 병목 보정 디스패칭 + AMR 10대 |
| 📦 | [**04. 바이오가스 시설 입지·배분 MILP**](projects/04-biogas-facility-milp/README.md) | 후보지 185곳 입지·규모·배분 동시 결정, 설치비 중복 오류 발견 → **학회 경진대회 우수상** |

## 전체 프로젝트

> 대부분의 프로젝트 폴더에 실제 코드(`code/`)가 함께 들어 있음. 대회·기관 제공 원본 데이터는 사용 조건상 제외함.

### 생산·운영 최적화 / 시뮬레이션
| # | 프로젝트 | 구분 | 기간 | 핵심 기법 | 결과 |
|---|---|---|---|---|---|
| 01 | [가상 공장 생산·재고 통합 최적화 (IOG)](projects/01-iog-production-inventory/README.md) | 대회 · 6인 | 2026.09~12 | SAA, 확률적 Wagner–Whitin, NEH+IG, 리플레이 백테스트 | **1위 / 71팀** |
| 02 | [전력피크 예측 + 폐루프 생산 재배치 (KAMP)](projects/02-kamp-power-peak-scheduling/README.md) | 대회 · 3인 | 2026.09~10 | LightGBM 분위수 회귀, Beam Search, 폐루프 | 고부하 −32.1% (본선 미진출) |
| 03 | [FJSP 디스패칭 규칙·AMR 대수](projects/03-fjsp-dispatching-amr/README.md) | 수업 · 개인 | 2026.04~05 | 디스패칭 규칙, 병목 관리, 민감도 분석 | 5개 규칙 중 최고 |
| 04 | [바이오가스 시설 입지·배분 MILP](projects/04-biogas-facility-milp/README.md) | 학회 대회 · 5인 | 2026.03~05 | MILP, 시설입지(CFLP) | **우수상** |
| 05 | [엘리베이터 혼잡 Arena 시뮬레이션](projects/05-elevator-simulation/README.md) | 수업 · 5인 | 2026.03~06 | 이산사건 시뮬레이션, 대기행렬 | 대기 −21.4% |
| 06 | [광어 양식장 급이·환수 의사결정](projects/06-aquaculture-feeding-decision/README.md) | 학회 대회 · 4인 | 2026.09~11 | 라그랑주 완화, ε-제약, TimesFM | 사료 96% 유지·노출 −15.3% |
| 10 | [생산및운영관리 과제 (분업·뉴스벤더·스케줄링)](projects/10-production-assignments/README.md) | 수업 · 개인 | 2026.04~05 | Little's Law, 임계비율, 전수탐색 | 이론=시뮬레이션 일치 |
| 11 | [야구 라인업 롤링 호라이즌 Tabu Search](projects/11-baseball-lineup-tabu/README.md) | 수업 · 개인 | 2026.09~10 | Tabu Search, MPC, 마르코프 체인 | 오류 0건·1.13초 |

### 데이터·예측·품질
| # | 프로젝트 | 구분 | 기간 | 핵심 기법 | 결과 |
|---|---|---|---|---|---|
| 07 | [관리도 vs AI 이상패턴 인식 (반도체 CVD)](projects/07-ai-spc-anomaly-detection/README.md) | 수업 · 개인 | 2026.12 | SPC, ARL, LSTM·1D-CNN, 오토인코더 | 작은 변화 25% 빠른 감지 |
| 08 | [태양광 발전량 예측 (POSTECH OIBC)](projects/08-solar-forecast-oibc/README.md) | 대회 · 2인 | 2026.10~11 | LightGBM 앙상블, 자체 채점기 | 정산금 +5,014만 원 |
| 09 | [SBO Lab 학부연구생 — 자동화·예측·경량화](projects/09-sbo-lab-crop-yield/README.md) | 연구실 · 8개월 | 2026.01~08 | 자동화, 회귀, Group K-Fold, 지식증류 | 1,963배 가속 · 학회 포스터 |
| 12 | [고차원 9클래스 분류 (Adversarial Validation)](projects/12-ml-9class-classification/README.md) | 수업 · 개인 | 2026.06 | Stacking, 동적 블렌딩 | Acc 0.8242 |

### 시스템·데이터 설계
| # | 프로젝트 | 구분 | 기간 | 핵심 기법 | 결과 |
|---|---|---|---|---|---|
| 13 | [상품·판매·배송 데이터베이스 구축](projects/13-database-design/README.md) | 수업 · 5인 | 2026.05~06 | ERD, MySQL, Python ETL | 13 테이블·16 FK |
| 14 | [세대 간 상담 자동 매칭 시스템 설계](projects/14-matching-system-design/README.md) | 수업 · 5인 | 2025.10~12 | Use Case, DFD, ERD, Function Point | 영문 보고서 30쪽 |
| 15 | [건설현장 사고 리스크 안내 모듈](projects/15-construction-risk-module/README.md) | 수업 · 5인 | 2025.11~12 | EDA, 가중치 유사도 | TOP3 사례 추천 |

## 일하는 방식 (프로젝트에서 반복된 원칙)
1. **바꾸기 전에 돈(또는 점수)으로 검증함** — 장부를 원 단위까지 재현하는 시뮬레이터(IOG), 대회 채점식을 복제한 채점기(KAMP·OIBC).
2. **결과가 너무 좋으면 계산부터 의심함** — 정답 누수 변수(KAMP), 설치비 중복 계산(바이오가스), 숨은 46% 오차(SBO).
3. **한 번 맞은 규칙으로 일반화하지 않음** — 이번 주에 이득이던 규칙이 과거 20개 구간에서 모두 손해였던 경험(IOG).
4. **한계는 숨기지 않고 보고함** — 요금 절감 0kW(KAMP), AI 단독 우위 없음(SECOM), 예측 우위 미확인(양식장).

## 기술 스택
- **최적화:** MILP(SciPy, OR-Tools CP-SAT), SAA, 동적계획법, 메타휴리스틱(Tabu·IG·Beam·GA·SA), 라그랑주 완화
- **시뮬레이션:** Arena, Python 이산사건·몬테카를로, 리플레이 백테스트
- **데이터·ML:** Python(pandas, numpy, numba, scikit-learn, LightGBM, XGBoost, PyTorch), R, SQL(MySQL)
- **기타:** Django·SQLite, HTML·JavaScript, Excel 자동화(openpyxl), pytest, Git

## 학력 · 자격 · 수상
- 동국대학교 산업시스템공학과 (2022.03 입학, 2028.02 졸업 예정) — 학기우등생 3회, 25-2학기 수석·전액장학
- 데이터분석 준전문가 **ADsP** · SQL 개발자 **SQLD** (2026.12 최종 합격) · TOEIC Speaking IM3
- **IOG 산업 최적화 경진대회 R2602C 1위** (71팀, 2026.12)
- **한국산업경영시스템학회 대학생 프로젝트 경진대회 우수상** (팀, 2026.05)
- 한국산업경영시스템학회 2026 춘계학술대회 포스터 공동저자
- 동국대학교 공과대학 어드벤처디자인 경진대회 장려상 (2022)
- 대한민국 해군 병장 만기전역 · 해군본부 정보작전참모부장 표창 (수행운전병, 2025.03)

## 활동 · 교육
- **Simulation-Based Optimization Lab 학부연구생** (2026.01 ~ 08)
- 자동차 이공계 부트캠프 — 현대·기아 완성차·PT 생산기술 과정 수료 (2026.08)
- 기아 AutoLand 광명 전기차 생산라인 견학 (2026.11)
- DB김준기문화재단 대학생 기업경영 체험스쿨 — 경영 시뮬레이션 COO 역할 (2025.09)
- KMAC 경영혁신 공모전 — 매출채권 토큰화를 통한 산업별 DSO 단축 효과 분석 (2025.10, 미입상)
- 산업시스템공학과 R언어 스터디장 (2026.10 ~ 11) · 동국대 동아리연합회 제42대 사회분과장 (2026.03 ~ 12)

## 연락
- Email: koreaseokwonee@gmail.com

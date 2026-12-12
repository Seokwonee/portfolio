# KSH IOG — R2602C 운영 순서 (2026-10-27 개선판)

> 처음 받았거나 AI에게 맡긴다면 **`OPERATOR_GUIDE.md`** 부터. 교대는 `python run.py handoff`.

| 언제 | 명령 | 하는 일 |
|---|---|---|
| 라운드 전(한 번) | `python run.py new-round R2602C` | state.json 새로 (초기 자재 보유) |
| 토요일 16시 후 | `python run.py forecast --template` → 팀원이 value 칸 채움 → `python run.py forecast --load inbox/forecast_<날짜>.csv` | 팀원 예측 등록 (P1 주식 담당, P2 코인 담당) |
| 매일 16시 후 | 장부 화면 전체 복사 → `inbox/ledger.txt` 저장 → `python run.py sync --ledger-text inbox/ledger.txt` | 재고·수요 갱신, 발주 기록 검사 |
| 매일 16시 후 | `python run.py today` | 오늘 자재 발주 (+ 토요일이면 다음 주 수요예측·생산·작업순서) |
| 입력 후 | `python run.py record` | 입력한 값 기록 |
| 매주 | `python run.py accuracy` | 팀원 예측 vs naive 정확도, 반영 비율 자동 조정 |

**10/31(토)** 이 첫 입력일: 주간계획 + **선발주(M1·M2)** 를 같이 넣는다. 게임이 더 일찍 발주를 받아주면
`ksh/config.py`의 `PREROUND_ORDER_DAYS`를 늘리고 그날부터 `today`를 돌린다 (백테스트상 +2,190만).
결과 근거: `docs/BACKTEST.md`.

---

# KSH_IOG — 26_DGU_KSH 통합 운영 엔진

IOG(K-Bottle) 게임의 **수요 시나리오 → 주간 생산 → 작업순서 → 자재 발주 → 할인**을 한 번에 계획하는 패키지입니다.
영훈 님의 `iog-optimizer`(장부 재현, NEH·IG, DP)를 출발점으로, 확률적 최적화로 다시 짰습니다.

> 게임에 아무것도 자동 제출하지 않습니다. 비밀번호를 다루지 않습니다. **입력할 값만 만들고, 입력은 사람이 합니다.**

## 결과 한눈에

| 항목 | 기존 방식 | KSH_IOG |
|---|---|---|
| 라운드 리플레이 (34일, 과거 수요 16구간) | 평균 3억 2,290만 | **평균 3억 9,320만 (+7,030만, 15/16 구간 승)** |
| 판정용 구간 (8월 이후 5구간) | | **+7,280만, 5/5 승** |
| 장부 재현 (9/27~10/2, 71줄) | | **원 단위 전부 일치, 순이익 +18,345,750** |
| 작업순서 (하한 대비 갭, 10초) | 0.50% | **0.45%** |

자세한 근거: [`docs/STRATEGY.md`](docs/STRATEGY.md) (안전재고·모듈 설계), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) (수치)

## 설치 (처음 한 번)

```bash
cd "KSH_IOG"
pip3 install -r requirements.txt
python3 -m pytest          # 12개 통과하면 정상
```

## 매일 쓰는 법 (16:00 ~ 19:30)

```bash
python3 run.py sync --fetch                 # 1) 어제 운영 결과로 재고·수요 이력 갱신 (공개 페이지 읽기만)
python3 run.py today --demand P2=86123      # 2) 16시에 뜬 오늘 수요를 넣고 오늘 입력안 만들기
#    → outputs/today_날짜.md 를 보고 게임에 입력 (자재 4칸, 토요일이면 수요예측·생산·작업순서까지)
python3 run.py record                       # 3) 입력을 마친 뒤 state.json 에 기록
```

- **입고 예정 발주 목록은 로그인해야 보입니다.** 로그인한 브라우저에서 Material 화면을 "페이지 저장"해서 `inbox/` 폴더에 넣고 `python3 run.py sync --html-dir inbox` 하면 발주 목록까지 읽습니다. 아니면 `data/state.json` 의 `pipeline` 을 직접 고치세요.
- 토요일에는 `today` 가 **다음 주 수요예측·생산계획·작업순서(IG)**까지 만듭니다. 작업순서는 날짜·제품마다 20초 × CPU 코어 수로 돕니다.
- 주간계획은 이번 주 일~토 19:30 전에 몇 번이고 덮어쓸 수 있습니다 [공지]. **수요일쯤 `today --week` 로 초안을 먼저 넣어두고, 토요일 16시 이후에 다시 돌려 덮어쓰면** 깜빡해도 0으로 운영되는 사고가 없습니다.

## 폴더

```
KSH_IOG/
├── run.py              # 명령 도구 (sync / today / record / replay / bench)
├── ksh/
│   ├── config.py       # 게임 규칙·비용 (근거 표시: LEDGER / CONFIGS / NOTICE / ASSUMED)
│   ├── calendar.py     # 수요일·생산일·주·라운드
│   ├── data.py         # 처리시간표, 수요 이력, state.json
│   ├── simulator.py    # 게임 엔진 (장부 재현 검증)
│   ├── costs.py        # 생산비 식, 요일별 비용곡선
│   ├── schedule.py     # 작업순서: NEH, IG-pLS, 병렬 멀티스타트
│   ├── forecast.py     # naive 예측 + 수익률 부트스트랩 시나리오
│   ├── production.py   # 주간 생산: DP 후보 → SAA 국소탐색 (자재 제약 포함)
│   ├── materials.py    # 자재 발주: 확률적 Wagner–Whitin (사후대응 반영, 라운드 끝 폐기)
│   ├── sales.py        # 할인 판단 (기본 0)
│   ├── planner.py      # 위 모듈 통합 (주간·일간)
│   ├── policies.py     # 리플레이용 정책: 기존 방식 vs KSH
│   ├── replay.py       # 라운드 리플레이 하네스
│   └── sync.py         # 대시보드 → state.json
├── data/               # 처리시간표 zip, 비용곡선, 수요 이력, state.json
├── tests/              # pytest 12개 (장부 재현, 스케줄러, 자재 규칙, 계획·리플레이, 파싱)
├── docs/               # 전략·벤치마크 문서
└── outputs/            # 매일 만들어지는 입력안
```

## state.json

`as_of` 날짜 20시 운영이 **끝난 뒤** 상태입니다.

| 키 | 뜻 | 어디서 |
|---|---|---|
| `material`, `fg` | 운영 후 자재·완제품 재고 | 장부 마지막 날 INVENTORY 줄 (`sync`가 자동) |
| `pipeline` | 아직 안 들어온 발주 | 로그인 Material 화면 'Material plans'에서 Delivered date가 None인 줄 |
| `plans` | 게임에 입력된 생산 job 수 | Production 화면 Planned 행 (`sync`가 자동) |

## 알아둘 가정 (`config.py` 의 [ASSUMED])

- 공용 자재(M2)가 모자라면 P1이 먼저 가져간다고 가정 (아직 M2가 모자란 날이 없어 미확인)
- 할인 탄력성 1.0 (할인 r → 수요 ×(1+r)). 미검증이라 할인은 라운드 마지막 날, 이득이 확실할 때만 제안

# KSH_IOG 운영 가이드 (사람·AI 공용)

> **AI에게:** 이 폴더를 받았다면 이 문서를 먼저 끝까지 읽고, 아래 절차를 그대로 따르세요.
> 코드(`ksh/`, `run.py`)는 고치지 마세요. 값이 이상해 보이면 고치지 말고 사람에게 알리세요.
> 게임 사이트에 직접 로그인·입력하지 마세요. 계산 결과를 사람에게 보여주는 것까지가 AI의 일입니다.

## 0. 이 대회가 뭔지 (30초 요약)
- IOG: 동국대 '의사결정시스템' 팀 대항 생산·재고 시뮬레이션. 본선 R2602C = 2026-11-01(일) ~ 12-04(금).
- 수요: P1 = 삼성전자 종가(평일만), P2 = BTC 가격(매일). 그날 수요는 **16:00** 게임 Demand 화면에 공개.
- 게임은 매일 **20:00 경** 그날을 운영(입고 → 생산 → 판매 → 보관비). **입력은 19:30까지.**
- 생산계획은 **토요일**에 다음 주(일~토) 치를 입력하고 그 주엔 못 바꿈. 자재 발주·할인은 **매일** 입력.
- 모든 화면 **Auto OFF**. 켜져 있으면 우리 입력이 무시됨.

## 1. 준비 (처음 한 번)
```
pip install -r requirements.txt      # numba 꼭 설치 (없으면 작업순서 계산이 수십 배 느림)
python -m pytest -q                  # 전부 passed 여야 함
```
- 실행 환경: 로컬 PC의 파이썬, 또는 폴더를 직접 다루는 AI(예: Claude 데스크톱/Claude Code).
  웹 채팅형 AI의 코드 실행은 시간 제한 때문에 토요일 작업순서 계산(P1 하루 90초)이 끊길 수 있음 →
  끊기면 `--ig-seconds-p1 20` 으로 줄여서 돌리고 사람에게 알릴 것.

## 1-1. 게임 사이트 주소와 값 읽는 법
- 메인 (라운드 선택): http://play.ioground.kr:5005/R2602C
- 우리 팀 화면 (로그인 없이 보기 가능, 입력은 로그인 필요):

| 화면 | 주소 | 여기서 할 일 |
|---|---|---|
| Demand | http://play.ioground.kr:5005/plans_demand/board/DGU/26_DGU_KSH/R2602C | 오늘 수요 = 그래프의 **Actual(P1)·Actual(P2)** 오늘 날짜 값 (점에 마우스를 올리면 숫자). 16:00 이후 갱신, 직후 값은 나중에 조금 바뀔 수 있음 |
| Ledger | http://play.ioground.kr:5005/plans_ledger/board/DGU/26_DGU_KSH/R2602C | 페이지 전체 선택(Cmd/Ctrl+A) → 복사 → `inbox/ledger.txt` 에 붙여넣고 저장. 날짜로 시작하는 줄만 읽으니 나머지가 섞여도 됨 |
| Material | http://play.ioground.kr:5005/plans_material/board/DGU/26_DGU_KSH/R2602C | 발주 입력: 로그인 → "Create material plans" (Auto OFF) → 저장 후 목록에 보이는지 확인 |
| Production | http://play.ioground.kr:5005/plans_production/board/DGU/26_DGU_KSH/R2602C | 토요일 생산 job 수·작업순서 입력 (Auto OFF) |
| Sales | http://play.ioground.kr:5005/plans_sales/board/DGU/26_DGU_KSH/R2602C | 할인 입력 (다음 날 판매분). 평소엔 0 |
| Configs | http://play.ioground.kr:5005/show_configs | 게임 규칙 숫자 (초기 재고, 단가, 리드타임) |
| 순위 | http://play.ioground.kr:5005/iog_rank/total_profit | Start/End 날짜 고르고 Filter |

- **AI가 브라우저를 쓸 수 있다면** Demand 화면에서 아래 코드를 실행하면 최근 실제값을 바로 읽을 수 있음 (입력은 하지 말 것):
```js
[...document.querySelectorAll('.js-plotly-plot')].flatMap(g => (g.data||[]).filter(tr => /Actual/.test(tr.name||''))
  .map(tr => tr.name + ' ' + JSON.stringify(tr.x.map((d,i)=>[d,tr.y[i]]).sort().slice(-5))))
```
- 숫자는 항상 **게임 화면 값**을 쓴다 (뉴스 시세와 다를 수 있음, 채점 기준이 게임 값).

## 2. 매일 (16:00 ~ 19:30)
1. 게임 **Ledger** 화면 전체를 복사해 `inbox/ledger.txt`로 저장 (어제까지 운영 결과).
2. `python run.py sync --ledger-text inbox/ledger.txt`
   - 마지막 줄이 `✓ 장부의 입고·생산·할인이 기록과 모두 일치` 인지 확인.
   - `⚠️` 가 나오면 **멈추고** 사람에게 그대로 보여줄 것 (Auto 켜짐, 입력 누락 가능성).
3. 게임 **Demand** 화면에서 오늘 실제값(Actual)을 읽어서:
   `python run.py today --demand P1=<삼성 값> P2=<BTC 값>`   (주말·휴장일은 P1 생략)
   - `⚠️⚠️ 오늘 수요가 없음` 이 나오면 3번을 다시.
4. `outputs/today_<날짜>.md` 의 **"오늘 자재 발주"** 표 값을 사람이 게임 Material 화면에 입력 → 저장 → 목록 확인.
   - 표가 전부 0이면 입력할 것 없음 (그래도 1~3은 매일 한다).
5. 입력이 끝나면 `python run.py record`  (할인을 넣은 날은 `--discount P1=0.02` 처럼)

## 3. 토요일 (16:00 ~ 19:30) — 주간계획
1. 팀원 예측 받기 (18:00까지): 민서 = 삼성 다음 주 월~금 5개, 승훈 = BTC 다음 주 일~토 7개.
   - `python run.py forecast --template` → `inbox/forecast_<날짜>.csv` 의 value 칸 채우기 →
     `python run.py forecast --load inbox/forecast_<날짜>.csv`
   - 예측이 안 오면 이 단계 생략 (마지막 종가 그대로 쓰임).
2. 매일 절차 1~3 (`today` 가 토요일이면 자동으로 다음 주 계획까지 만듦, 5~10분 걸림).
3. `today_<날짜>.md` 를 보고 사람이 게임에 입력:
   - Demand forecasting: 1번 표 / Production: 2번 표(jobs) + 3번 작업순서(코드블록 그대로 붙여넣기) / Material: 4번 표
4. `python run.py record`  (토요일엔 생산계획까지 기록됨)
5. 주 1회 `python run.py accuracy` → 팀원 예측 정확도 표를 팀에 공유.
6. [11/8~] 금요일 P2가 평일의 약 3배(수요 7만대면 약 200 jobs, 7.5만이면 220~240)로 크게 나오는 건 정상: 다음 주 일요일분까지 금요일에 미리 만드는 계획임 (일요일 생산이 가장 비쌈). 그 주 일요일 P2는 0~작은 값.

## 4. 교대 (토요일 입력·record 끝난 뒤)
- 넘기는 사람: `python run.py handoff` → 상위 폴더에 `KSH_IOG_<YYYYMMDD>.zip` 생성 (예: `KSH_IOG_20261101.zip`, 풀면 같은 이름 폴더) → 다음 담당자에게 전달.
  (영어가 아닌 파일·폴더 이름이 있으면 압축을 거부함 — 아래 5-1 참고)
  이후 자기 폴더는 **절대 다시 쓰지 않음**.
- 받는 사람: 압축 풀기 → `HANDOFF.md` 읽기 → 다음 날 매일 절차 2번에서 `✓ 모두 일치` 확인.

## 4-1. 할인 (라운드 마지막에만, 석원과 같이)
- 지난 라운드(R2602B) 10/15에 P1 5% 할인을 입력했지만 장부는 전부 `dc 0.00` → 실제로 적용된 적 없음 (Auto 켜짐 또는 저장 안 됨 추정).
- 쓴다면 **12/3(목)** 에 **12/4 판매분**으로 입력 (할인은 다음 날 판매에 적용).
- 입력 전 Sales 화면 Auto OFF → 저장 후 목록에 날짜·할인율 확인 → `python run.py record --discount P1=0.0x`
  → 다음 날 `sync` 에서 dc 가 다르면 경고가 뜸.
- 담당자 혼자 결정하지 말고 석원과 같이 판단.

## 5. 하지 말 것
- Auto 켜기 / 두 명이 동시에 입력·record / 옛 폴더로 계산 / 코드 수정 후 바로 운영
- 게임 Auto 자재(재주문점) 사용: 백테스트에서 라운드당 −12억
- 예측을 이동평균으로 넣기: 마지막 종가보다 나쁨
- 근거 없이 예측값 크게 바꾸기

## 5-1. 파일·폴더 이름은 영어로만
- 맥에서 만든 한글 이름은 윈도우 등 다른 컴퓨터에서 압축을 풀면 글자가 깨지는 경우가 많음.
- `KSH_IOG` 안에 새로 만드는 파일·폴더(장부 복사본, 예측 파일, 메모 등)는 **영어·숫자·_ 만** 사용. 예: `inbox/ledger.txt`, `inbox/forecast_2026-11-07.csv`
- `run.py handoff` 는 영어가 아닌 이름이 있으면 압축하지 않고 목록을 보여줌 → 이름을 바꾼 뒤 다시 실행.
- 파일 **내용**은 한글이어도 괜찮음 (이름만 영어).

## 6. 숫자가 이상할 때 확인할 것
| 증상 | 확인 |
|---|---|
| sync 에서 생산 ≠ 계획 | 게임 Production 화면 Auto, 그 주 입력이 저장됐는지 |
| sync 에서 입고 ≠ 발주 | 게임 Material 목록 (발주 날짜·수량) |
| sync 에서 할인 dc ≠ 기록 | Sales 화면에 넣은 날짜 (할인은 다음 날 판매분) |
| today 결과가 평소와 크게 다름 | `--demand` 값 오타, state.json as_of 날짜 |

## 7. 더 알고 싶으면
- `README.md`: 명령 목록 / `docs/BACKTEST.md`: 왜 이렇게 만들었는지(실험 기록) / `docs/STRATEGY.md`: 알고리즘 설명

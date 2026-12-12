# 준비코드 11/10 — 규정(11/4 FAQ §7) 안의 외부 기상 피처

**원칙**: 대회 데이터 원본은 이 코드를 석원 PC에서만 돌린다. Claude에게는 점수·열 이름·행 수·집계(아래 "보낼 것")만 보여준다(§9).
이 폴더의 코드는 합성 자료로만 시험했다(`selftest_common_ext.py` 13개 항목 통과). 실제 데이터에서는 아직 안 돌려 봤다.

## 0. 들어 있는 것
| 파일 | 역할 |
|---|---|
| `common_ext.py` | 격자 → 고정 균등 구역 요약 / 격자 주성분 / 9구역 파일 / 위경도 열. **모든 열이 시각만의 함수(모든 발전소 같은 값)**. 규정 점검 함수 포함 |
| `prep_cache.py`, `exp.py` | 기존 하네스(11/9 `step2g`)에 위 모듈을 끼운 것. 환경변수를 안 주면 11/9 D와 같은 동작 |
| `selftest_common_ext.py` | 합성 자료 시험 |
| `fx.py`, `fx_submit.py`, `post.py` | 11/9 `step2g` 그대로 |

**없는 것**: 발전소 좌표로 격자·GEFS를 고르는 코드(`gg_`, `ge_`, `ec_`). 캐시에 그런 열이 생기면 점검이 실패한다.

## 1. 폴더 준비 (한 번만)
맥북의 OIBC 경진대회 폴더에 이 `prep_1110/` 폴더를 넣고, 터미널에서:
```
pip install pandas numpy pyarrow lightgbm holidays
cd "<OIBC 경진대회 폴더>"
bash prep_1110/setup_mac.sh
```
`oibc/data`(→ `handover 2/01_participant_dataset` 연결), `oibc/step0/(val, val2023)`, `oibc/step2g_ext/`(이 코드)를 만든다.
val2023 정답 파일이 맥북에 없어서 대회 데이터로 다시 만든다(1~2분). 마지막에 합성 자료 시험 13개가 모두 true 로 나와야 한다.

## 2. 기준선 재현 (영역 평균 GFS만) — 약 1~2시간
```
export OIBC_GFS=<경로>/gfs_features.parquet   # 민서 영역 평균 파일(+ _report.json 같은 폴더)
export OIBC_GFS_X=1
python prep_cache.py train && python prep_cache.py val && python prep_cache.py test
python exp.py best_gx csi_gx csi_l63_gx
```
클라우드 기준 점수(y1 / y2, 시드 묶음 평균): `best_gx 19.10/20.08`, `csi_gx 20.29/22.51`, `csi_l63_gx 20.32/23.15`.
PC 환경(라이브러리 버전·시드)에 따라 ±0.3 정도 다를 수 있다. 크게 다르면 먼저 원인부터.

## 3-0. 민서 파일이 오면 (한 줄 실행)
```
cd "<OIBC 경진대회 폴더>/oibc/step2g_ext"
export OIBC_GFS="<OIBC 경진대회 폴더>/gfs_features.parquet"
export OIBC_GRID="<민서 파일 경로>/gfs_grid_features.parquet"      # 같은 폴더에 _report.json 도
# export OIBC_ZONE="<민서 9구역 파일 경로>"                          # 있으면
bash run_all.sh        # 캐시 → 규정 점검 → 실험 9~12개(약 20~35분) → 비교표
```
끝에 나오는 "규정 점검" 출력과 "비교표"만 Claude 에게 붙여 준다. 규정 점검이 실패하면 거기서 멈춘다.

## 3. 새 피처 (민서 파일이 오면)
```
export OIBC_GRID=<경로>/gfs_grid_features.parquet    # 민서 격자 289점 (+ _report.json)
export OIBC_ZONES=3x3,4x4        # 격자에서 직접 만드는 균등 구역 (상자만으로 경계 결정)
export OIBC_PCA=6                # 주성분 개수
export OIBC_PCA_FIT_END=2023-06-01   # 가장 이른 검증 시작 이전 자료로만 주성분을 맞춤
# export OIBC_ZONE=<경로>/<민서 9구역>.parquet       # 민서 9구역 파일이 있으면
# export OIBC_SITELOC=1          # 제공된 위경도를 입력 열로 추가
python prep_cache.py train && python prep_cache.py val && python prep_cache.py test
python common_ext.py check cache     # ★ 통과해야 다음 단계. 시각마다 모든 발전소 같은 값인지, 금지 열이 없는지
python exp.py best_gz best_gp best_gzp csi_gz csi_gp csi_gzp csi_l63_gzp
```
- `gz` = 균등 구역, `gp` = 격자 주성분, `gzp` = 둘 다, `gm` = 민서 9구역, `*_gzl`/`*_gpl` = + 위경도.
- 채택 기준(기존과 동일): 두 검증 연도 모두 기준(`*_gx`) 대비 +0.3 이상이고 평균 +0.5 이상. 시드 묶음 2개가 모두 같은 방향이어야 함.
- 리더보드 점수를 보고 가중치·배율·그룹을 고치지 않는다(§2). 선택은 검증 점수로만.

## 4. Claude에게 보낼 것 (원본 행·파일은 보내지 않는다)
- `cache/exp_results.csv` (점수 표)
- `cache/ext_info.json` (주성분 설명 비율, 격자점 수, 파일 sha)
- `python common_ext.py check cache` 출력(통과 여부)
- 각 파일의 열 이름·행 수·결측률

## 5. 코드 제출 대비(상위 7팀)
- 외부 소스별로 적어 둘 것: 받는 주소, 절차, 공개 시각 근거(공지 §5·§6). 민서에게 요청 중.
- GFS 상자(위도 34.5~38.5, 경도 126~130)를 **발전소 위치를 보지 않고** 정했다는 근거.
- `common_ext.check_asof(<gfs_features.parquet>)` 로 실행시각+지연 ≤ 대상일 전날 17:00 KST 확인(`gfs_run_utc` 열이 있을 때).
- 공지 §6: 저장소에 나중에 올라온 과거분(민서 리포트의 2021년 18Z 530개 등)은 입력으로 쓰면 안 된다 → 해당 시각은 결측으로 처리(별도 작업).

## 6. 아직 안 만든 것
- 최종 앙상블·배정·제출 파일 스크립트(`final_*`)는 새 피처의 검증 결과가 나온 뒤에 쓴다.

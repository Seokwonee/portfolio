#!/bin/bash
# 민서 파일이 오면 실행 (oibc/step2g_ext 폴더 안에서).
#   export OIBC_GRID="<경로>/gfs_grid_features.parquet"      # 필수 (민서 격자 289점, _report.json 같은 폴더)
#   export OIBC_ZONE="<경로>/<민서 9구역>.parquet"            # 있으면 (없으면 이 줄 생략)
#   bash run_all.sh
# 하는 일: ① 캐시 다시 만들기 ② 규정 점검(통과 못 하면 중단) ③ 새 피처 실험 ④ 기준선 대비 비교표 출력
# Claude 에게는 맨 끝 비교표와 점검 출력만 붙이면 됨(원본 행·파일 금지, §9).
set -e
export OIBC_GFS_X=1
: "${OIBC_GFS:?OIBC_GFS 가 비어 있음: gfs_features.parquet 경로를 export 하세요}"
: "${OIBC_GRID:?OIBC_GRID 가 비어 있음: 민서 격자 파일 경로를 export 하세요}"
[ -f "$OIBC_GRID" ] || { echo "파일 없음: $OIBC_GRID"; exit 1; }
[ -f "${OIBC_GRID%.parquet}_report.json" ] || { echo "보고서 없음: ${OIBC_GRID%.parquet}_report.json"; exit 1; }
export OIBC_ZONES="${OIBC_ZONES:-3x3,4x4}" OIBC_PCA="${OIBC_PCA:-6}" OIBC_PCA_FIT_END="${OIBC_PCA_FIT_END:-2023-06-01}"
PRESETS="best_gz csi_gz csi_l63_gz best_gp csi_gp csi_l63_gp best_gzp csi_gzp csi_l63_gzp"
[ -n "$OIBC_ZONE" ] && PRESETS="$PRESETS best_gm csi_gm csi_l63_gm"
echo "== 1/4 캐시 만들기 (약 3분)"
if ! caffeinate -dimsu sh -c "python prep_cache.py train && python prep_cache.py val && python prep_cache.py test" > log_prep_all.txt 2>&1; then
  echo "!! 캐시 만들기 실패. 마지막 15줄:"; tail -15 log_prep_all.txt; exit 1; fi
grep -E "train_all|val_y|test \(|GFS|격자|구역" log_prep_all.txt | cut -c1-160 || true
echo "== 2/4 규정 점검"
python common_ext.py check cache || { echo "!! 규정 점검 실패: 여기서 멈춤. 위 출력을 Claude 에게 보여 주세요."; exit 1; }
python -c "
import common_ext as C, os, json
g = os.environ.get('OIBC_GFS'); print('as-of 점검(GFS 상자):', json.dumps(C.check_asof(g)))"
echo "== 3/4 실험: $PRESETS (약 20~35분)"
if ! caffeinate -dimsu python exp.py $PRESETS > log_exp_all.txt 2>&1; then
  echo "!! 실험 실패. 마지막 15줄:"; tail -15 log_exp_all.txt; exit 1; fi
grep "==" log_exp_all.txt
echo "== 4/4 비교표 (기준선 *_gx 대비)"
python - <<'EOF'
import pandas as pd
r = pd.read_csv("cache/exp_results.csv").drop_duplicates("name", keep="last").set_index("name")
base = {k: r.loc[f"{k}_gx"] for k in ("best", "csi", "csi_l63") if f"{k}_gx" in r.index}
rows = []
for n, x in r.iterrows():
    k, _, tag = n.rpartition("_")
    if tag in ("gx",) or k not in base: continue
    d1, d2 = x.y1 - base[k].y1, x.y2 - base[k].y2
    ok = d1 >= 0.3 and d2 >= 0.3 and (d1 + d2) / 2 >= 0.5
    rows.append((n, round(x.y1, 2), round(x.y2, 2), round(d1, 2), round(d2, 2), "채택후보" if ok else ""))
print(pd.DataFrame(rows, columns=["모델", "y1", "y2", "Δy1", "Δy2", "판정"]).to_string(index=False))
print("\n※ 기준(영역 평균 GFS, *_gx):", {k: (round(v.y1, 2), round(v.y2, 2)) for k, v in base.items()})
print("※ 채택 기준: 두 해 모두 +0.3 이상이고 평균 +0.5 이상. 시드 잡음 ±0.8 이므로 후보라도 시드 묶음 2개가 같은 방향인지 확인.")
EOF
echo "끝. 위 '규정 점검' 출력과 '비교표'만 Claude 에게 붙여 주세요."

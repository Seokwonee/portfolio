#!/bin/bash
# 맥북 폴더 정리 + 검증셋 준비. OIBC 경진대회 폴더에서 실행:  cd "<OIBC 경진대회 폴더>" && bash prep_1110/setup_mac.sh
# - 대회 데이터는 복사하지 않고 연결(symlink)만 함. Claude 에는 아무것도 올리지 않음.
# - iCloud 에서 아직 내려받지 않은 파일은 읽을 때 자동으로 내려받아짐(조금 걸릴 수 있음)
set -e
ROOT="$(pwd)"; W="$ROOT/oibc"
D="$ROOT/handover 2/01_participant_dataset"
need() { [ -e "$1" ] || { echo "없음: $1"; exit 1; }; }
need "$D/sites.csv"; need "$D/smp.csv"; need "$D/baseline.py"; need "$D/train/generation.parquet"; need "$D/test/forecast_wa.parquet"
need "OIBC_team_pack/step0/val/val_truth.parquet"; need "OIBC_team_pack/step0/val/baseline_score.json"
need "R9_1105/step0/baseline_val.py"; need "R9_1105/step0/scoring_val.py"; need "R9_1105/step0/make_val2.py"
need "R9_1105/step0/val2023/baseline_score.json"; need "prep_1110/code_1110/exp.py"
mkdir -p "$W/step0"
ln -sfn "$D" "$W/data"
for f in baseline_val.py scoring_val.py make_val2.py; do cat "R9_1105/step0/$f" > "$W/step0/$f"; done
cat "OIBC_team_pack/step0/make_val.py" > "$W/step0/make_val.py"
rm -rf "$W/step0/val" "$W/step0/val2023"
cp -R "OIBC_team_pack/step0/val" "$W/step0/val"
cp -R "R9_1105/step0/val2023" "$W/step0/val2023"
if [ ! -s "$W/step0/val2023/val_truth.parquet" ]; then
  echo "val2023 정답 파일 만드는 중 (대회 데이터에서 생성, 1~2분)"
  (cd "$W/step0" && OIBC_DATA=../data OIBC_VAL=val2023 VAL_START="2023-06-01 01:00" VAL_END="2024-06-01 00:00" python3 make_val2.py > /dev/null)
fi
[ -s "$W/step0/val2023/val_truth.parquet" ] && echo "OK val2023 정답 준비됨"
rm -rf "$W/step2g_ext"; cp -R "prep_1110/code_1110" "$W/step2g_ext"
(cd "$W/step2g_ext" && python3 selftest_common_ext.py | tail -16)
echo
echo "다음: cd \"$W/step2g_ext\" 에서 README_석원PC.md 2번(기준선 재현)을 실행"

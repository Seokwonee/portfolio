"""
build_R_actual_daily.py — 일별 요금적용전력 기준선 R 산출 (약관 제68조① 반영)

사용법 (code/ 폴더에서, run_ladder.py 실행 후):
    python build_R_actual_daily.py okm_clean_2021.xlsx ../results/A_tariff/ladder_daily.csv R_actual_daily.csv

기준선 R(d) 정의
  - d일 이전에 계측된 '최대15분' 중, 직전 12개월 이내이면서
    (12·1·2·7·8·9월) 또는 (d일이 속한 당월)에 해당하는 시간의 최댓값
  - 데이터가 2021년만 있으므로 직전 해 12월 등은 반영 불가 → 2021-01-29·07-19의 222kW가 기준선
  - 계약전력 30% 하한은 계약전력 미확인으로 반영하지 않음
출력 컬럼
  날짜, 기준선R, 예측최대(A 전날 예측 하루 최대, 재배치 전),
  R갱신위험_예측(예측최대 + δ_A(20) > R), 실측최대, R갱신_실측(실측최대 > R),
  운영피크_180이상_R미만(180 ≤ 실측최대 ≤ R: 요금 기준선은 못 바꾸지만 운영상 피크인 날)
"""
import sys
import pandas as pd

TARIFF_MONTHS = {12, 1, 2, 7, 8, 9}
PEAK_KW = 180.0
DELTA_A = 20.0          # A 안전여유 (frozen_config와 동일)


def load_hourly(xlsx):
    df = pd.read_excel(xlsx, sheet_name="데이터")
    df["ts"] = pd.to_datetime(df["날짜"].astype(str), format="%Y%m%d") + pd.to_timedelta(df["시간"], unit="h")
    return df.loc[df["최대15분"].notna(), ["ts", "최대15분"]].reset_index(drop=True)


def baseline_R(hourly, day):
    day = pd.Timestamp(day).normalize()
    h = hourly[(hourly["ts"] < day) & (hourly["ts"] >= day - pd.DateOffset(months=12))]
    m = h["ts"].dt.month
    same_month = (h["ts"].dt.year == day.year) & (m == day.month)
    eligible = h[m.isin(TARIFF_MONTHS) | same_month]
    return float(eligible["최대15분"].max()) if len(eligible) else float("nan")


def main(xlsx, ladder_csv, out_csv):
    hourly = load_hourly(xlsx)
    lad = pd.read_csv(ladder_csv, encoding="utf-8-sig")
    pred = lad.groupby("날짜")["예측전"].first().round(1)          # T·δ와 무관한 재배치 전 예측
    act = lad.groupby("날짜")["실측최대"].first()
    rows = []
    for d in sorted(pred.index):
        R = baseline_R(hourly, d)
        p, a = float(pred[d]), float(act[d])
        rows.append({"날짜": d, "기준선R": R, "예측최대": p, "R갱신위험_예측": p + DELTA_A > R,
                     "실측최대": a, "R갱신_실측": a > R, "운영피크_180이상_R미만": PEAK_KW <= a <= R})
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(out[["기준선R"]].describe().T)
    print("saved:", out_csv, len(out), "days")


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 3
    main(a[0] or "okm_clean_2021.xlsx",
         a[1] or "../results/A_tariff/ladder_daily.csv",
         a[2] or "R_actual_daily.csv")

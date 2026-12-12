# -*- coding: utf-8 -*-
"""ab_tariff_metrics.py — A+B 폐루프 결과를 요금 기준 지표로 재집계
입력: ab_integrated_final.py 출력 폴더(02_daily_summary.csv, 01_hourly_log.csv, 03_reopt_attempts.csv)
지표(모두 실측 보정 = 실측 + (계획 변경 후 예측 − 원래 예측)):
  - T 초과일 수·초과량 합(일 최대 기준), R 갱신일 수, 요금적용전력 = max(R, 기간 최대)
  - 운영 지표: 실측 보정 180kW 이상 시간 수
  - 복사본 날(7/30)은 실측이 아니므로 제외
사용: python ab_tariff_metrics.py <결과폴더> [<결과폴더> ...]  → 각 폴더에 05_tariff_metrics.csv
"""
import sys
from pathlib import Path
import pandas as pd

T = 210.0


def metrics(folder):
    f = Path(folder)
    S = pd.read_csv(f / "02_daily_summary.csv")
    H = pd.read_csv(f / "01_hourly_log.csv")
    A = pd.read_csv(f / "03_reopt_attempts.csv") if (f / "03_reopt_attempts.csv").stat().st_size > 5 else pd.DataFrame()
    copy = set(H.loc[H["copy_day"], "date"])          # 복사본 날(전력값이 다른 날 복제) — 실측이 아니므로 평가 제외
    S = S[~S["date"].isin(copy)]; H = H[~H["date"].isin(copy)]
    R = float(S["R"].max())
    rows = []
    for name, col, hcol in [("원래 계획", "actual_observed_peak", "actual_observed"),
                            ("A 단독", "A_counterfactual_peak", "A_counterfactual_actual"),
                            ("A+B", "AB_counterfactual_peak", "AB_counterfactual_actual")]:
        x = S[col]
        rows.append({"구분": name, "일수": len(S),
                     "T초과일": int((x > T).sum()), "T초과량합_kW": round(float((x - T).clip(lower=0).sum()), 1),
                     "R갱신일": int((x > R).sum()), "기간최대_kW": round(float(x.max()), 1),
                     "요금적용전력_kW": round(max(R, float(x.max())), 1),
                     "180이상시간": int((H[hcol] >= 180).sum())})
    M = pd.DataFrame(rows)
    M["T"] = T; M["R"] = R; M["제외_복사본날"] = ",".join(sorted(copy))
    M["A발동일"] = int(S["A_prevention_trigger"].sum())
    M["재최적화_시도"] = int(S["reopt_attempts"].sum()); M["재최적화_적용"] = int(S["reopt_accepted"].sum())
    if len(A):
        M["시도_사유"] = "; ".join(f"{k}:{v}" for k, v in A["trigger_reason"].value_counts().items())
    M["평균이동비율_A발동일_%"] = round(float(S.loc[S["A_prevention_trigger"], "total_moved_pct"].mean()), 1)
    M.to_csv(f / "05_tariff_metrics.csv", index=False, encoding="utf-8-sig")
    return M


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(d); print(metrics(d).to_string(index=False))

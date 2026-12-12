# -*- coding: utf-8 -*-
"""run_final_opt.py — ★ 최적화 설정 동결(단톡 공지) 후 최종 주(8/30~9/14)에 1번만 실행 ★
선택 주 비교로 정한 기법·설정 (재호 A 모델 Q65+peak_rate 기준): Beam Search, W=±2시간, 이동예산 20%, 멈춤 시간 ≤2, 상한 P95
출력: opt_results/final_week_summary.csv, final_week_plan.csv
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sched_core as sc
import sched_methods as sm

FROZEN = sc.Config(W=2, budget=0.20, cap_q=0.95, max_new_active=2, max_off=2, lam_move=0.05, lam_labor=0.05)

if __name__ == "__main__":
    if input(f"동결 설정 [{FROZEN}] 공지했나요? 최종 주는 1번만 (yes): ").strip().lower() != "yes":
        raise SystemExit("취소")
    out = Path("opt_results"); out.mkdir(exist_ok=True)
    rows, plans = [], []
    for day in pd.date_range("2021-08-30", "2021-09-14"):
        try:
            P = sc.DayProblem(day, FROZEN)
        except (ValueError, AssertionError):
            continue
        if P.base_pred.max() >= 180:
            t = time.time(); Y = sm.beam(P); secs = time.time() - t
        else:
            Y, secs = P.Y0.copy(), 0.0          # 예측 180 미만인 날은 계획 유지
        rows.append(P.summary(Y, "Beam Search", secs))
        q = P.q_of(Y); p = P.predict_q(q[None])[0]
        plans.append(pd.DataFrame({"날짜": day.date(), "시간": range(24), "원래생산량": P.q0, "최적생산량": q,
                                   "원래예측": P.base_pred, "최적예측": p, "실제": P.actual,
                                   "실측보정": P.actual + (p - P.base_pred)}))
    S = pd.DataFrame(rows); S.to_csv(out / "final_week_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(plans).to_csv(out / "final_week_plan.csv", index=False, encoding="utf-8-sig")
    print(S[["날짜", "이전피크", "이후피크", "감소_kW", "이동비율_%", "인건비할증_%", "시드강건_감소_kW"]].round(2).to_string())
    print("기간 최대 예측:", round(S["이전피크"].max(), 2), "→", round(S["이후피크"].max(), 2))

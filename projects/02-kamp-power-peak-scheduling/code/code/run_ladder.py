# -*- coding: utf-8 -*-
"""run_ladder.py — 관리상한 T 단계(215/210/205/200)별 요금연동 A 최적화 (선택 주+최종 주 재생)
목적함수 J = BIG*max(0, 예측피크+δ−T) + 예측피크 + λ이동 + λ인건비   (BIG: 신규 요금피크 방지 1순위)
"""
import sys, time
import numpy as np, pandas as pd
import sched_core as sc, sched_methods as sm

BIG = 50.0
class TP(sc.DayProblem):
    T = 1e9; delta = 0.0
    def objective(self, peak, Y):
        base = super().objective(peak, Y)
        return base + BIG * max(0.0, peak + self.delta - self.T)

CFG = sc.Config(W=2, budget=0.20, cap_q=0.95, max_new_active=2, max_off=2, lam_move=0.05, lam_labor=0.05)
Ts = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [215, 210, 205, 200]
Ds = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.0, 10.0]
days = list(pd.date_range("2021-07-05", "2021-09-14"))
rows = []
for day in days:
    try:
        P0 = TP(day, CFG)
    except (ValueError, AssertionError):
        continue
    for T in Ts:
        for d in Ds:
            P0.T, P0.delta = T, d
            trig = P0.base_pred.max() + d > T
            if trig:
                t0 = time.time(); Y = sm.beam(P0); secs = time.time() - t0
            else:
                Y, secs = P0.Y0.copy(), 0.0
            q = P0.q_of(Y); p = P0.predict_q(q[None])[0]
            cf = P0.actual + (p - P0.base_pred)
            rows.append(dict(날짜=day.date(), T=T, delta=d, 발동=int(trig), 실측최대=np.nanmax(P0.actual), 실측보정최대=np.nanmax(cf),
                             예측전=P0.base_pred.max(), 예측후=p.max(), 이동_pct=100*P0.moved(Y)/max(P0.total,1),
                             인건비할증_pct=100*P0.labor_premium(Y)/max(P0.total,1), 초_s=secs))
    print(day.date(), flush=True)
    pd.DataFrame(rows).to_csv((sys.argv[3] if len(sys.argv)>3 else "ladder_raw.csv"), index=False, encoding="utf-8-sig")

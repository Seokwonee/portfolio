import sys, time, pandas as pd, numpy as np
import sched_core as sc, sched_methods as sm
period = sys.argv[1] if len(sys.argv) > 1 else "select"
start, end = ("2021-07-05", "2021-08-29") if period == "select" else ("2021-08-30", "2021-09-14")
cfg = sc.Config()
rows = []
for day in pd.date_range(start, end):
    try:
        P0 = sc.DayProblem(day, cfg)
    except (ValueError, AssertionError):
        continue
    if P0.base_pred.max() < 180:      # 예측 피크 180 미만인 날은 조정 안 함 (헌조 v1과 같은 대상)
        continue
    for name, f in sm.METHODS.items():
        P = sc.DayProblem(day, cfg)
        t = time.time(); Y = f(P); r = P.summary(Y, name, time.time() - t)
        rows.append(r)
    print(day.date(), {r["기법"][:6]: round(r["감소_kW"], 1) for r in rows[-5:]}, flush=True)
    pd.DataFrame(rows).to_csv(f"compare_{period}.csv", index=False, encoding="utf-8-sig")

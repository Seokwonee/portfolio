"""v18-2d 점예측 정확도(MAE, 30분 단위) — 7/1~10/5 원점, 모든 모형 공통 유효표본. (α=0.025 포함률은 v19부터 c1_coverage.py)"""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
c=pd.read_csv("../../v15/data/clean_30min.csv",parse_dates=["ts_end"],index_col="ts_end")
Z=np.load("../results/F2_points.npz",allow_pickle=True); O=pd.to_datetime([str(o) for o in Z["origins"]]); H=48
sel=O>=pd.Timestamp("2026-07-01")
rows=[]
for var,col,models in [("T","temp_C",["P","S24","LR"]),("DO","do_mg_L",["P","LR"])]:
    Y=np.stack([c[col].reindex(O+pd.Timedelta(minutes=30*h)).values for h in range(1,H+1)],1)
    ok=sel[:,None]&~np.isnan(Y)
    for m in models: ok&=~np.isnan(Z[f"{var}_{m}"])
    for m in models:
        E=np.abs(Z[f"{var}_{m}"]-Y)
        r=dict(var=var,model=m)
        for h in [1,2,4,6,12,24,48]: r[f"MAE_h{h}({h/2:g}h)"]=np.nanmean(np.where(ok[:,h-1],E[:,h-1],np.nan))
        r["n_h6"]=int(ok[:,5].sum()); rows.append(r)
A=pd.DataFrame(rows); A.to_csv("../results/C2_accuracy.csv",index=False,float_format="%.3f")
pd.set_option("display.width",220); print(A.round(3).to_string(index=False))

"""v18-2a 점예측 재생성 (h=1..48, 30분 간격, 24시간).
수온: P(지속), S24(전일 동시각), LR(시차 선형회귀). DO: P, LR.
LR 특성(h별): 최근 3시간 값 6개, 목표시각 24시간 전·48시간 전 값, 목표시각 sin/cos(24h,12h), 상수.
평가 주(월요일 시작)마다, 목표값이 그 주 시작 24시간 전까지 확정된 자료로만 재적합(확장창).
분위수는 여기서 만들지 않음 → calib.py가 '이미 저장된 과거 표본 밖 예측의 오차'로 보정."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd
c=pd.read_csv(_os.environ.get("V19_DATA","../../v15/data/clean_30min.csv"),parse_dates=["ts_end"],index_col="ts_end")
idx=pd.date_range("2026-04-16 00:30","2026-10-06 00:00",freq="30min"); n=len(idx); H=48
Y={"T":c.temp_C.reindex(idx).values,"DO":c.do_mg_L.reindex(idx).values}
origins=np.array([i for i,t in enumerate(idx) if pd.Timestamp("2026-05-18")<=t<=pd.Timestamp("2026-10-05 11:30")])
wk=np.array([idx[i].to_period("W-SUN").start_time for i in origins])
hrs=np.array([t.hour+t.minute/60 for t in idx])
def X_for(y,ii,h):
    ii=np.asarray(ii); ok=(ii>=96)&(ii+h<n)
    tgt=np.minimum(ii+h,n-1); hr=hrs[tgt]
    cols=[y[ii-k] for k in range(6)]+[y[ii+h-48],y[ii+h-96],np.sin(2*np.pi*hr/24),np.cos(2*np.pi*hr/24),np.sin(2*np.pi*hr/12),np.cos(2*np.pi*hr/12),np.ones(len(ii))]
    X=np.stack(cols,1); X[~ok]=np.nan; return X
out={}
for var,models in [("T",["P","S24","LR"]),("DO",["P","LR"])]:
    y=Y[var]
    for m in models: out[f"{var}_{m}"]=np.full((len(origins),H),np.nan)
    for w in sorted(set(wk)):
        mine=np.where(wk==w)[0]; oi=origins[mine]
        tr=np.array([i for i in range(96,n-H) if idx[i]+pd.Timedelta(hours=24)<=w])
        for h in range(1,H+1):
            out[f"{var}_P"][mine,h-1]=y[oi]
            if "S24" in models: out[f"{var}_S24"][mine,h-1]=y[oi+h-48]
            X=X_for(y,tr,h); yt=y[tr+h]; ok=~np.isnan(X).any(1)&~np.isnan(yt)
            A=X[ok]; b=yt[ok]; beta=np.linalg.solve(A.T@A+1e-3*np.eye(A.shape[1]),A.T@b)
            out[f"{var}_LR"][mine,h-1]=X_for(y,oi,h)@beta
np.savez_compressed(_os.environ.get("V19_RES","../results/")+"F2_points.npz",origins=np.array([str(idx[i]) for i in origins]),**out)
print({k:np.isnan(v).mean().round(3) for k,v in out.items()})

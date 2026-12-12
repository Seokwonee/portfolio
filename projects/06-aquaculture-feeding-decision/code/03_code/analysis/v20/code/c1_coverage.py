"""v19 경로 보정 포함률: 전체와 주별(7/1~10/5, 6/8~10/5).
v19 명칭: '과거 14일 경험적 경로 잔차 보정' (v18의 '경로 conformal' 표현 철회).
v17 비교 행은 묶음 안 ref_v17/v17_path_bounds.npz(v17 F_forecasts에서 필요한 부분만 추출)로 계산."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd
c=pd.read_csv("../../v15/data/clean_30min.csv",parse_dates=["ts_end"],index_col="ts_end")
Z=np.load("../results/F2_points.npz",allow_pickle=True); O=pd.to_datetime([str(o) for o in Z["origins"]])
K={tag:np.load(f"../results/F2_calibrated{suf}.npz",allow_pickle=True) for tag,suf in [("a05",""),("a025","_a0.025"),("a05rank","_rank")]}
QS=[round(float(q),2) for q in K["a05"]["QS"]]; i10,i90=QS.index(0.1),QS.index(0.9)
V=np.load("../ref_v17/v17_path_bounds.npz",allow_pickle=True); assert (pd.to_datetime([str(o) for o in V["origins"]])==O).all()
YT=np.stack([c.temp_C.reindex(O+pd.Timedelta(minutes=30*k)).values for k in range(1,5)],1)
YD=np.stack([c.do_mg_L.reindex(O+pd.Timedelta(minutes=30*k)).values for k in range(1,5)],1)
cands={"v17 같은 적합자료 잔차 q90/q10":(V["T_LR_q90"],V["DO_P_q10"]),
       "v18 표본 밖 한계 q90/q10":(K["a05"]["Q_T_LR"][:,:4,i90],K["a05"]["Q_DO_P"][:,:4,i10]),
       "경험적 경로 잔차 보정 α=0.05 (기본)":(Z["T_LR"][:,:4]+K["a05"]["C_T_LR"][:,None],Z["DO_P"][:,:4]-K["a05"]["C_DO_P"][:,None]),
       "경험적 경로 잔차 보정 α=0.05 유한표본 순위 (민감도)":(Z["T_LR"][:,:4]+K["a05rank"]["C_T_LR"][:,None],Z["DO_P"][:,:4]-K["a05rank"]["C_DO_P"][:,None]),
       "경험적 경로 잔차 보정 α=0.025 (보수 민감도)":(Z["T_LR"][:,:4]+K["a025"]["C_T_LR"][:,None],Z["DO_P"][:,:4]-K["a025"]["C_DO_P"][:,None])}
rows=[];wrows=[]
for lab,start in [("7/1~10/5",pd.Timestamp("2026-07-01")),("6/8~10/5",pd.Timestamp("2026-06-08"))]:
    sel=O>=start
    for name,(UT,LD) in cands.items():
        ok=sel&~np.isnan(YT).any(1)&~np.isnan(YD).any(1)&~np.isnan(UT).any(1)&~np.isnan(LD).any(1)
        aT=(YT[ok]<=UT[ok]); aD=(YD[ok]>=LD[ok]); both=aT.all(1)&aD.all(1)
        wk=pd.Series(O[ok]).dt.to_period("W-SUN").dt.start_time.values
        W=pd.DataFrame(dict(w=wk,T=aT.all(1),D=aD.all(1),B=both)).groupby("w").agg(n=("B","size"),T경로=("T","mean"),DO경로=("D","mean"),동시경로=("B","mean"))
        for w,r in W.iterrows(): wrows.append(dict(기간=lab,방법=name,주=str(pd.Timestamp(w).date()),**r.to_dict()))
        rows.append(dict(기간=lab,방법=name,n=int(ok.sum()),T_30분=aT[:,0].mean(),T_2시간=aT[:,3].mean(),DO_30분=aD[:,0].mean(),DO_2시간=aD[:,3].mean(),
                         T경로=aT.all(1).mean(),DO경로=aD.all(1).mean(),동시경로=both.mean(),
                         주수=len(W),주별_최저=W.동시경로.min(),주별_중앙값=W.동시경로.median(),주_090미만=int((W.동시경로<0.9).sum()),최저주=str(pd.Timestamp(W.동시경로.idxmin()).date()),
                         T상한_평균여유=np.mean(UT[ok]-Z["T_LR"][ok,:4]),DO하한_평균여유=np.mean(Z["DO_P"][ok,:4]-LD[ok])))
R=pd.DataFrame(rows); R.to_csv("../results/C1_coverage.csv",index=False,float_format="%.3f")
pd.DataFrame(wrows).to_csv("../results/C1_coverage_weekly.csv",index=False,float_format="%.3f")
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(R[["기간","방법","n","T경로","DO경로","동시경로","주수","주별_최저","주별_중앙값","주_090미만","최저주"]].round(3).to_string(index=False))

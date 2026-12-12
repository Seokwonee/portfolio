"""v18-2b 표본 밖 보정. (v19 명칭: 과거 14일 경험적 경로 잔차 보정 — 경로가 서로 겹치고 일반 경험분위수를 쓰므로 split conformal의 유한표본 보장은 주장하지 않음)
평가 주 w마다, 그 이전 14일 동안 '이미 만들어 저장한' 예측(각자 자기 주 이전 자료로 학습 = 표본 밖)과
w 시작 전에 확정된 실측값의 오차만 사용.
(1) 한계 분위수: h별 오차의 경험 분위수 → 점예측 + 분위수.
(2) 2시간 경험적 경로 잔차 보정(v18 명칭 "경로 conformal" 철회): 수온 s_T = max_{k=1..4}(y−ŷ), DO s_D = max_{k=1..4}(ŷ−y) 의 (1−α) 분위수 c_T, c_D.
    본포니 α=0.05씩 → 수온·DO 두 조건 동시 경로 포함 목표 ≥ 90%.
오차 표본이 7일 미만이면 보정값 없음(NaN) → 정책에서 '예측 없음'으로 처리(fail-safe)."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd
import sys
QS=[0.05,0.1,0.3,0.5,0.7,0.9,0.95]; ALPHA=float(sys.argv[1]) if len(sys.argv)>1 else 0.05; L=4
RANK=len(sys.argv)>2 and sys.argv[2]=="rank"  # 민감도: 유한표본 순위 ceil((n+1)(1-α))번째 값
SUF=("" if ALPHA==0.05 else f"_a{ALPHA}")+("_rank" if RANK else "")  # 예: python3 calib.py 0.025 → F2_calibrated_a0.025.npz
RES=_os.environ.get("V19_RES","../results/")
c=pd.read_csv(_os.environ.get("V19_DATA","../../v15/data/clean_30min.csv"),parse_dates=["ts_end"],index_col="ts_end")
Z=np.load(RES+"F2_points.npz",allow_pickle=True); O=pd.to_datetime([str(o) for o in Z["origins"]]); H=48
Y={"T":c.temp_C,"DO":c.do_mg_L}
def ymat(var): return np.stack([Y[var].reindex(O+pd.Timedelta(minutes=30*h)).values for h in range(1,H+1)],1)
YM={"T":ymat("T"),"DO":ymat("DO")}
TGT=np.stack([(O+pd.Timedelta(minutes=30*h)).values for h in range(1,H+1)],1)
wk=O.to_period("W-SUN").start_time
weeks=sorted(set(wk)); out={}; info=[]
keys=[k for k in Z.files if k!="origins"]
for key in keys:
    var=key.split("_")[0]; P=Z[key]; E=YM[var]-P
    Q=np.full((len(O),H,len(QS)),np.nan)
    if key in ("T_LR","DO_LR","T_P","DO_P","T_S24"): CP=np.full(len(O),np.nan)
    for w in weeks:
        mine=np.where(wk==w)[0]
        win=np.where((O>=w-pd.Timedelta(days=14))&(O<w))[0]
        span=(O[win].max()-O[win].min()).days if len(win) else 0
        if len(win)==0 or span<7: info.append((key,str(w.date()),0)); continue
        for h in range(1,H+1):
            e=E[win,h-1]; known=TGT[win,h-1]<=np.datetime64(w); e=e[known&~np.isnan(e)]
            if len(e)<200: continue
            Q[mine,h-1,:]=P[mine,h-1][:,None]+np.quantile(e,QS)[None,:]
        ew=E[win,:L]; known=(TGT[win,L-1]<=np.datetime64(w)); ew=ew[known&~np.isnan(ew).any(1)]
        s=ew.max(1) if var=="T" else (-ew).max(1)
        if len(s)<200: CP[mine]=np.nan
        elif RANK: CP[mine]=np.sort(s)[min(len(s)-1,int(np.ceil((len(s)+1)*(1-ALPHA)))-1)]
        else: CP[mine]=np.quantile(s,1-ALPHA)
        info.append((key,str(w.date()),len(s)))
    out[f"Q_{key}"]=Q; out[f"C_{key}"]=CP
np.savez_compressed(f"{RES}F2_calibrated{SUF}.npz",origins=Z["origins"],QS=np.array(QS),**out)
pd.DataFrame(info,columns=["series","week","n_path_scores"]).to_csv(f"{RES}F2_calib_weeks{SUF}.csv",index=False)
print(pd.DataFrame(info,columns=["series","week","n"]).query("series=='T_LR'").head(6).to_string(index=False))

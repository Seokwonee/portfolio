"""v18-1 독립검증 지적 확인: v17 결과·코드로 직접 계산."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, sys
REF="../ref_v17"
c=pd.read_csv("../../v15/data/clean_30min.csv",parse_dates=["ts_end"],index_col="ts_end")
Z=np.load(f"{REF}/v17_path_bounds.npz",allow_pickle=True); O=pd.to_datetime([str(o) for o in Z["origins"]])  # v17 F_forecasts에서 h=1..4 q90(수온 LR)·q10(DO P)만 추출
T=c.temp_C; D=c.do_mg_L; FT=Z["T_LR_q90"]; FD=Z["DO_P_q10"]
sel=O>=pd.Timestamp("2026-07-01")
out=[]
for k in range(1,5):
    yT=T.reindex(O+pd.Timedelta(minutes=30*k)).values; yD=D.reindex(O+pd.Timedelta(minutes=30*k)).values
    okT=sel&~np.isnan(yT)&~np.isnan(FT[:,k-1]); okD=sel&~np.isnan(yD)&~np.isnan(FD[:,k-1])
    out.append(dict(h_min=30*k,T_le_q90=np.mean(yT[okT]<=FT[okT,k-1]),DO_ge_q10=np.mean(yD[okD]>=FD[okD,k-1])))
print(pd.DataFrame(out).round(3).to_string(index=False))
YT=np.stack([T.reindex(O+pd.Timedelta(minutes=30*k)).values for k in range(1,5)],1)
YD=np.stack([D.reindex(O+pd.Timedelta(minutes=30*k)).values for k in range(1,5)],1)
ok=sel&~np.isnan(YT).any(1)&~np.isnan(YD).any(1)&~np.isnan(FT).any(1)&~np.isnan(FD).any(1)
aT=(YT[ok]<=FT[ok]).all(1); aD=(YD[ok]>=FD[ok]).all(1)
print("path(2h) T all<=q90 %.3f | DO all>=q10 %.3f | both %.3f | n=%d"%(aT.mean(),aD.mean(),(aT&aD).mean(),ok.sum()))
# 계획변경 집계 기간: run_sim.feed_run이 DAYS(5/18~10/4) 전체를 누적하는지
src=open(f"{REF}/run_sim.py",encoding="utf-8").read()
print("DAYS def:",[l for l in src.splitlines() if l.startswith("DAYS")][0])
print("hot summary uses total chg:", "feed_summary(M,chg,True)" in src)
# T_meal 정의
s=open(f"{REF}/sim.py",encoding="utf-8").read()
print("T_meal=tv[0] with w starting s+30min:", "w=[s+k*H30 for k in range(1,7)]" in s and "T_meal=tv[0]" in s)
# v19 정정: v18의 이 검사는 문자열 "delta"가 "pd.Timedelta"에도 걸려 True를 잘못 출력했다. 파라미터 참조 형태로 검사한다.
body=s.split("def eligible_count")[1].split("\ndef ")[0]
used=[x for x in ['fDO(','P["delta"]','P["max_run_min"]','P["rest_min"]','P["rapid_T"]','q_DO'] if x in body]
print("eligible_count가 참조하는 환수조건(DO·δ·연속·휴지·급변):", used if used else "없음 → 수온·급이보호만 사용")
# 급변 1시간 전 결측 시 통과 여부
print("rapid check only when all past finite (no fail-safe):", "if all(np.isfinite(x.get(tp,np.nan)) for x in (T,S,DO)):" in s)

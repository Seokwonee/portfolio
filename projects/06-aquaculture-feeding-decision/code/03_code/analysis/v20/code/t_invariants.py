"""v18 모형 타당성 확인(성과지표 아님): 연속감량 ≤ max_run, 감량 묶음 사이 정상환수 ≥ rest, 급이 간격·창·이동폭."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); R="../results/"
rows=[]
for n in ["P2","P1F","P3","OracleJ"]:
    a=pd.read_csv(R+f"R_flow_{n}.csv").allow.values.astype(int)
    runs=[];rests=[];cur=a[0];L=0
    for x in a:
        if x==cur: L+=1
        else: (runs if cur==1 else rests).append(L); cur=x; L=1
    (runs if cur==1 else rests).append(L)
    rows.append(dict(check=f"{n} 최대 연속감량(분)",value=30*max(runs),limit="≤60"))
    rows.append(dict(check=f"{n} 감량 묶음 사이 최소 정상환수(분)",value=30*min(rests[1:-1]) if len(rests)>2 else np.nan,limit="≥60"))
for n in ["P1","P3","OracleF"]:
    M=pd.read_csv(R+f"R_meals_{n}.csv",parse_dates=["day","t"])
    g=M.groupby("day").t.apply(lambda s:(s.sort_values().diff().dropna().min()).total_seconds()/3600)
    hh=M.t.dt.hour+M.t.dt.minute/60
    rows+= [dict(check=f"{n} 최소 급이간격(h)",value=g.min(),limit="≥3"),dict(check=f"{n} 급이시각 범위",value=f"{hh.min():.1f}~{hh.max():.1f}",limit="6~19"),
            dict(check=f"{n} 최대 이동폭(h)",value=M.shift_h.abs().max(),limit="≤2")]
T=pd.DataFrame(rows); T.to_csv(R+"T_invariants.csv",index=False); print(T.to_string(index=False))

"""v18-6 보조 통계: (1) 환수 허용시간 차이의 주 블록 부트스트랩, (2) v17↔v18 같은 기간 비교, (3) 상대전력 시나리오표, (4) 개발/확인 기간 환수."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); R="../results/"
fl={n:pd.read_csv(R+f"R_flow_{n}.csv",parse_dates=["t"]) for n in ["P2","P1F","P3","OracleJ"]}
rows=[]
for lab,s in [("6/8~10/4","2026-06-08"),("7/1~10/4","2026-07-01")]:
    W={n:f[f.t>=s].set_index("t").allow.resample("W-SUN",label="left",closed="left").sum()/2 for n,f in fl.items()}
    for a,b in [("P2","P3"),("P1F","P3"),("P2","P1F"),("P3","OracleJ")]:
        d=(W[b]-W[a]).values; rng=np.random.default_rng(0); bs=d[rng.integers(0,len(d),(5000,len(d)))].sum(1)
        rows.append(dict(period=lab,compare=f"{b}-{a}",weeks=len(d),diff_h=d.sum(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),weeks_pos=int((d>0).sum()),weeks_neg=int((d<0).sum())))
B=pd.DataFrame(rows); B.to_csv(R+"S2_flow_diff_bootstrap.csv",index=False,float_format="%.2f"); print(B.to_string(index=False))
# v17 vs v20 같은 기간(6/8~10/4) 환수 허용
v17={n:pd.read_csv(f"../ref_v17/S_flow_{n}.csv",parse_dates=["t"]) for n in ["P2","P3"]}  # 묶음 안 v17 결과 사본
cmp=[]
for n in ["P2","P3"]:
    for lab,s in [("6/8~10/4","2026-06-08"),("7/1~10/4","2026-07-01")]:
        a=v17[n][(v17[n].t>=s)&(v17[n].t<"2026-10-05")]; b=fl[n][(fl[n].t>=s)&(fl[n].t<"2026-10-05")]
        cmp.append(dict(policy=n,period=lab,v17_allow_h=a.allow.sum()/2,v20_allow_h=b.allow.sum()/2,v17_n=len(a),v20_n=len(b)))
C=pd.DataFrame(cmp); C.to_csv(R+"S2_v17_v20_flow_same_period.csv",index=False); print(C.to_string(index=False))
# 상대전력(시나리오): E = 100·[1 − f·(1 − r^n)]
M=pd.read_csv(R+"main_flow.csv")
E=[]
for _,r in M.iterrows():
    for rr in [0.6,0.7,0.8]:
        for nn in [1,2,3]: E.append(dict(policy=r.policy,period=r.period,allow_pct=r.allow_pct,r=rr,n=nn,rel_energy=r[f"relE_r{rr}_n{nn}"],reduction_pct=100-r[f"relE_r{rr}_n{nn}"]))
E=pd.DataFrame(E); E.to_csv(R+"S2_energy_scenario.csv",index=False,float_format="%.2f")
print(E.groupby(["policy","period"]).reduction_pct.agg(["min","max"]).round(2))
# 개발/확인 기간 환수
dv=[]
for n,f in fl.items():
    for lab,s,e in [("dev 7/1~8/16","2026-07-01","2026-08-17"),("confirm 8/17~10/4","2026-08-17","2026-10-05")]:
        g=f[(f.t>=s)&(f.t<e)]; a=g[g.allow]
        dv.append(dict(policy=n,period=lab,allow_h=a.shape[0]/2,allow_pct=100*len(a)/len(g),viol_path_T_n=int((a.T_path_max>=25).sum()),viol_path_DO7_n=int((a.DO_path_min<7).sum())))
DV=pd.DataFrame(dv); DV.to_csv(R+"S2_flow_dev_confirm.csv",index=False,float_format="%.2f"); print(DV.to_string(index=False))
# 경로 위반 사례 상세
V=[]
for n in ["P2","P1F","P3"]:
    f=fl[n]; a=f[f.allow&((f.T_path_max>=25)|(f.DO_path_min<7))]
    for _,r in a.iterrows(): V.append(dict(policy=n,t=r.t,T_next=r.T_next,T_path_max=r.T_path_max,DO_next=r.DO_next,DO_path_min=r.DO_path_min))
pd.DataFrame(V).to_csv(R+"S2_path_violation_cases.csv",index=False,float_format="%.3f"); print(pd.DataFrame(V).to_string(index=False))

# v19: 경로 위반을 '결정 수'와 '사건 수'로 함께 (같은 고수온 경로를 공유하는 2시간 이내 연속 결정은 1사건)
ev=[]
for n in ["P2","P1F","P3","OracleJ"]:
    f=fl[n]; a=f[f.allow]
    for lab,cond in [("T>=25",a.T_path_max>=25),("DO<7",a.DO_path_min<7),("DO<6",a.DO_path_min<6)]:
        t=a[cond].t.sort_values()
        events=int((t.diff()>pd.Timedelta("2h")).sum()+1) if len(t) else 0
        ev.append(dict(policy=n,kind=lab,decisions=len(t),events=events,allowed_decisions=len(a)))
EV=pd.DataFrame(ev); EV.to_csv(R+"S2_path_violation_events.csv",index=False); print(EV.to_string(index=False))

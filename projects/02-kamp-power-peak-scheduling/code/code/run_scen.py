import sys, time, pandas as pd, numpy as np, itertools
import sched_core as sc, sched_methods as sm
rows=[]
scen=[(f"W{w}_B{int(b*100)}",dict(W=w,budget=b,max_off=2)) for w,b in itertools.product([2,4],[0.10,0.20,0.30])]
scen+=[("W2_B20_멈춤0",dict(W=2,budget=0.20,max_off=0))]
for name,kw in scen:
    cfg=sc.Config(**kw)
    for day in pd.date_range("2021-07-05","2021-08-29"):
        try: P=sc.DayProblem(day,cfg)
        except (ValueError,AssertionError): continue
        if P.base_pred.max()<180: continue
        t=time.time(); Y=sm.beam(P); r=P.summary(Y,"Beam Search",time.time()-t); r["시나리오"]=name; r.update(kw); rows.append(r)
    R=pd.DataFrame(rows); x=R[R.시나리오==name]
    print(name, round(x['감소_kW'].mean(),2), round(x['이후피크'].max(),2), round(x['시드강건_감소_kW'].mean(),2), round(x['이동비율_%'].mean(),1), round(x['인건비할증_%'].mean(),2), int(x['멈춘시간수'].sum()), flush=True)
    R.to_csv("scenario_select.csv",index=False,encoding="utf-8-sig")

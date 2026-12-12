"""환수 제어기 '급이 후 감축 금지 시간' 민감도 (급이 시각 고정 09·13·17 = v21 기준, 정책 P2)"""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, pandas as pd
sys.path.insert(0,".")
import sim2, run2
# v20 post_feed_block은 그날 끼니만 봄 → 금지시간이 자정을 넘으면(≥7h) 전날 저녁 끼니를 놓침.
# 고정일정(P2)이므로 전날 끼니 = 오늘 끼니 − 48칸. 4h·6h에서는 결과 동일(17시+6h=23시).
_orig=sim2.post_feed_block
def post_feed_block(ti,meals_idx,P): return _orig(ti,list(meals_idx)+[s-48 for s in meals_idx],P)
sim2.post_feed_block=post_feed_block
rows=[]
for h in [4,6,9,12,18]:
    P=dict(sim2.DEF); P["post_feed_h"]=h
    R={"P2":sim2.run_policy(P,"fixed",True,False,run2.DAYS),"OracleJ2":sim2.run_policy(P,"fixed",True,True,run2.DAYS)}
    for lab,s,e in [("6/8~10/4",pd.Timestamp("2026-06-08"),pd.Timestamp("2026-10-04")),("7/1~10/4",pd.Timestamp("2026-07-01"),pd.Timestamp("2026-10-04"))]:
        T=run2.flow_table(R,["P2","OracleJ2"],P,s,e)
        for n in T.index:
            r=T.loc[n]; rows.append(dict(post_feed_h=h,period=lab,policy=n,allow_h=r.allow_h,allow_pct=r.allow_pct,
                viol_path_T_n=r.viol_path_T_n,viol_path_DO7_n=r.viol_path_DOd_n,viol_path_DO6_n=r.viol_path_DO6_n,
                relE_r07_n1=r["relE_r0.7_n1"],relE_r07_n3=r["relE_r0.7_n3"]))
    print("done",h,flush=True)
T=pd.DataFrame(rows); T.to_csv("../results/V21_postfeed_sens.csv",index=False,float_format="%.2f")
pd.set_option("display.width",200); print(T.round(1).to_string(index=False))

import sys, os, numpy as np, pandas as pd
sys.argv=[sys.argv[0]]
import opt_feed as O, sim2, run_sda as R_
M=O.M; masks=O.masks; w=O.w
def r_at(lead_h, q=O.Q):
    out=[]
    for _,r in M.iterrows():
        s=sim2.gpos[r.t]; o=sim2.G[s-int(lead_h*2)]
        v=sim2.info_vec("T",o,q,False,"LR"); W=v[s+1:s+1+R_.J_PLAN]
        out.append(np.nan if np.isnan(W).any() else (np.maximum(W-O.TH,0)*w).sum()*0.5)
    return np.array(out)
S={"현장규칙":O.S_re,"예측04:30":O.S_fc}
for L in [3,1.5,0]: S[f"예측직전{L}h"]=r_at(L)
for k,v in S.items(): print(k,"결측",int(np.isnan(v).sum()))
# 결측(예측 원점 없음)은 04:30 예측으로 대체
for k in list(S):
    if k.startswith("예측직전"): S[k]=np.where(np.isnan(S[k]),O.S_fc,S[k])
S["완전예측9h"]=O.S_or9; S["사후최적"]=O.S_post
from opt_frontier import frontier, at
rows=[]
for per,m in masks.items():
    for nm,sc in S.items():
        for lab,f,kw,tg in [("생략",O.cut,dict(lvl=0.0),[95,90,85]),("반감",O.cut,dict(lvl=0.5),[95,90,85]),("감량+보충",O.cutcomp,dict(),[100,99])]:
            P=frontier(f,sc,m,**kw)
            for b in tg: rows.append(dict(period=per,score=nm,rule=lab,feed_min=b,red=at(P,b)))
T=pd.DataFrame(rows); T.to_csv(O.OUT+"OPT_frontier2.csv",index=False,float_format="%.2f")
pd.set_option("display.width",250)
for lab in ["생략","반감","감량+보충"]:
    print("\n==",lab); print(T[T.rule==lab].pivot_table(index=["period","feed_min"],columns="score",values="red",sort=False).round(1).to_string())
pd.DataFrame(S).assign(day=M.day,t=M.t,e=M.e,per=M.per).to_csv(O.OUT+"OPT_scores.csv",index=False)

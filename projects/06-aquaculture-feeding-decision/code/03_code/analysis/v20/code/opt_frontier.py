"""같은 급이량에서 비교: 정책별 τ를 훑어 (급이량%, 노출감소%) 교환곡선을 만들고, 목표 급이량에서 보간."""
import sys, os, numpy as np, pandas as pd
sys.argv=[sys.argv[0]]
import opt_feed as O
M=O.M; masks=O.masks
P0e={k:M.e.values[m].sum() for k,m in masks.items()}
print("P0 노출 합(SDA27_k6):",{k:round(v,1) for k,v in P0e.items()}, "| 노출>0 끼니:",{k:int((M.e.values[m]>0).sum()) for k,m in masks.items()})
SC={"예측":O.S_fc,"현장규칙":O.S_re,"완전예측9h":O.S_or9,"사후최적":O.S_post}
def frontier(f, sc, m, **kw):
    pts=[]
    for tau in np.unique(np.r_[sc[m], sc[m].max()+1]):
        x=f(sc,tau,**kw); r=O.ev(x,m); pts.append((r["feed"],r["red"]))
    P=pd.DataFrame(pts,columns=["feed","red"]).groupby("feed").red.max().sort_index()
    # 단조 상한(같거나 더 적은 급이로 얻을 수 있는 최대 감소)
    return P
def at(P, feed):
    # 급이량 ≥ feed 조건에서 얻을 수 있는 최대 감소
    s=P[P.index>=feed-1e-9]; return s.max() if len(s) else np.nan
rows=[]
for per,m in masks.items():
    for nm,sc in SC.items():
        for lab,f,kw in [("생략",O.cut,dict(lvl=0.0)),("반감",O.cut,dict(lvl=0.5)),("감량+보충",O.cutcomp,dict())]:
            P=frontier(f,sc,m,**kw)
            targets=[100,99] if lab=="감량+보충" else [97,95,90,85,80]
            for b in targets: rows.append(dict(period=per,score=nm,rule=lab,feed_min=b,red=at(P,b)))
T=pd.DataFrame(rows); T.to_csv(O.OUT+"OPT_frontier.csv",index=False,float_format="%.2f")
pd.set_option("display.width",250)
for lab in ["생략","반감","감량+보충"]:
    print("\n==",lab,"(급이량 ≥ X% 에서 최대 노출 감소 %)")
    print(T[T.rule==lab].pivot_table(index=["period","feed_min"],columns="score",values="red",sort=False).round(1)[["현장규칙","예측","완전예측9h","사후최적"]].to_string())

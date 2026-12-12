import sys, os, numpy as np, pandas as pd
sys.path.insert(0,'.')
import run_sda as R_, sim2
M=pd.read_csv('../results/SDA_meals_P0.csv',parse_dates=['day','t'])
M=M[(M.day>=R_.HOT0)&(M.day<=R_.END)&M.valid&(M.cov_k6>=0.9)].copy()
w=R_.KERN['k6'][:R_.J_PLAN]
pred=[];orc=[]
for _,r in M.iterrows():
    o=(r.day+pd.Timedelta('04:30:00')); s=sim2.gpos[r.t]
    v=sim2.info_vec('T',o,0.5,False,'LR'); W=v[s+1:s+1+R_.J_PLAN]
    pred.append(np.nan if np.isnan(W).any() else (np.maximum(W-27,0)*w).sum()*0.5)
    T=sim2.TT[s+1:s+1+R_.J_PLAN]; orc.append((np.maximum(T-27,0)*w).sum()*0.5)
M['pred04']=pred; M['orc9h']=orc
M=M[M.pred04.notna()]
tot=M.SDA27_k6.sum(); n=len(M); print('meals',n,'P0 SDA27_k6',round(tot,1))
def curve(score):
    order=np.argsort(-score.values); out=[]
    for k in [10,20,30,40,50,60]:
        sk=np.zeros(n,bool); sk[order[:k]]=True
        out.append((k, round(100*(1-M.SDA27_k6.values[~sk].sum()/tot),1)))
    return out
print('반응형(끼니 시각 현재 수온 높은 순):', curve(M.T_at_meal))
print('예측형(04:30 LR 예측, 식후 9h 노출 높은 순):', curve(M.pred04))
print('완전예측(식후 9h 실측 노출 높은 순):', curve(M.orc9h))
print('사후 최적(48h 실측 SDA 노출 높은 순):', curve(M.SDA27_k6))

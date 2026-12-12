import sys, numpy as np, pandas as pd
sys.argv=[sys.argv[0]]
import opt_feed as O
from opt_frontier import frontier, at
S=pd.read_csv(O.OUT+"OPT_scores.csv")
SC={"현장규칙":O.S_re,"예측04:30":O.S_fc,"완전예측9h":O.S_or9}
rows=[]
for cap,lab in [(0.5,"1.5배"),(0.25,"1.25배(평소=만복80%)"),(1/9,"1.11배(평소=만복90%)")]:
  for life in [7,14]:
    for per,m in O.masks.items():
      for nm,sc in SC.items():
        P=frontier(O.cutcomp,sc,m,maxup=cap,life_d=life)
        rows.append(dict(cap=lab,life=life,period=per,score=nm,red100=at(P,100),red99=at(P,99),red97=at(P,97)))
T=pd.DataFrame(rows); T.to_csv(O.OUT+"OPT_cap.csv",index=False,float_format="%.2f")
pd.set_option("display.width",250)
print(T.pivot_table(index=["cap","life","period"],columns="score",values=["red100","red97"],sort=False).round(1).to_string())

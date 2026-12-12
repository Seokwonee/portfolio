import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from plot_font import korean_font_name
plt.rcParams.update({"font.family":korean_font_name(),"axes.unicode_minus":False,"font.size":10,
  "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#888","axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"figure.dpi":200})
C1,C2,C3,G="#2a78d6","#eb6834","#1baf7a","#9a9a96"
from pathlib import Path
RES=Path(__file__).resolve().parent.parent/"results"; FIG=Path(__file__).resolve().parent.parent/"figures"; FIG.mkdir(exist_ok=True)
import sched_core as sc, sched_methods as sm
BIG=50.0
class TP(sc.DayProblem):
    T=1e9; delta=0.0
    def objective(self, peak, Y): return super().objective(peak, Y)+BIG*max(0.0, peak+self.delta-self.T)
CFG=sc.Config(W=2, budget=0.20, cap_q=0.95, max_new_active=2, max_off=2, lam_move=0.05, lam_labor=0.05)

# ---- 그림 L1: T별 초과 kW 합 (선택 주) ----
R=pd.read_csv(RES/"A_tariff"/"ladder_vs_base_select.csv")
x=np.arange(len(R)); w=0.26
fig,ax=plt.subplots(figsize=(7.2,3.4))
for i,(col,lab,c) in enumerate([("원래_kW","원래 계획",G),("기존_kW","기존안(하루 최대 최소화)",C1),("요금_kW","요금연동안(T 초과 벌점, δ=20)",C2)]):
    b=ax.bar(x+(i-1)*w,R[col],w-0.03,color=c,label=lab,zorder=3)
    ax.bar_label(b,fmt="%.0f",fontsize=8,padding=2,color="#333")
ax.set_xticks(x,[f"T={t}kW" for t in R["T"]]); ax.set_ylabel("T 초과량 합계 (kW·일)")
ax.legend(frameon=False,fontsize=8.5,loc="upper right"); ax.grid(axis="x",visible=False)
plt.tight_layout(); plt.savefig(FIG/"L1_exceed.png"); plt.close()

# ---- 그림 L2: 7/26 예시 (T=210, δ=20) ----
P=TP("2021-07-26",CFG); P.T, P.delta = 210, 20.0
Y=sm.beam(P); q=P.q_of(Y); p=P.predict_q(q[None])[0]; cf=P.actual+(p-P.base_pred)
pd.DataFrame({"시간":range(24),"원래생산":P.q0,"최적생산":q,"원래예측":P.base_pred,"최적예측":p,"실측":P.actual,"실측보정":cf}).to_csv(RES/"A_tariff"/"example_0726.csv",index=False,encoding="utf-8-sig")
h=np.arange(24)
fig,(a1,a2)=plt.subplots(2,1,figsize=(7.2,4.6),sharex=True,gridspec_kw={"height_ratios":[1,1.3]})
a1.bar(h-0.2,P.q0,0.38,color=G,label="원래 생산계획",zorder=3); a1.bar(h+0.2,q,0.38,color=C1,label="재배치 계획",zorder=3)
a1.set_ylabel("생산량"); a1.legend(frameon=False,fontsize=8,ncol=2,loc="upper left"); a1.grid(axis="x",visible=False)
a2.plot(h,P.actual,color=G,lw=2,marker="o",ms=3,label=f"실측 (최대 {np.nanmax(P.actual):.0f})")
a2.plot(h,cf,color=C2,lw=2,marker="o",ms=3,label=f"실측 보정 재배치 후 (최대 {np.nanmax(cf):.1f})")
a2.axhline(210,color="#c0392b",lw=1,ls="--"); a2.text(0.2,211.5,"관리상한 T=210kW",fontsize=8,color="#c0392b")
a2.set_ylabel("최대15분 전력 (kW)"); a2.set_xlabel("시간"); a2.set_xticks(range(0,24,2)); a2.legend(frameon=False,fontsize=8,loc="lower center")
plt.tight_layout(); plt.savefig(FIG/"L2_example.png"); plt.close()
print("7/26 이동%",round(100*P.moved(Y)/P.total,1),"인건비%",round(100*P.labor_premium(Y)/P.total,2),"max",np.nanmax(P.actual),round(np.nanmax(cf),1),"pred",round(P.base_pred.max(),1),round(p.max(),1))

# ---- 그림 L3: 요금적용전력 기준 이월 (약관 제68조① 해석, 2021 실측만 반영) ----
x0=pd.read_excel("okm_clean_2021.xlsx",sheet_name="데이터")
x0["날짜"]=pd.to_datetime(x0["날짜"].astype(str),format="%Y%m%d")
mm=x0.assign(pk=x0[["15분","30분","45분","60분"]].max(axis=1)).groupby(x0["날짜"].dt.to_period("M"))["pk"].max()
bills=pd.period_range("2021-10","2022-09",freq="M"); rows=[]
for b in bills:
    win=[b-k for k in range(12)]
    known=[mm[m] for m in win if m in mm.index and (m.month in (12,1,2,7,8,9) or m==b)]
    src=[str(m) for m in win if m in mm.index and (m.month in (12,1,2,7,8,9) or m==b) and mm[m]==max(known)] if known else []
    rows.append(dict(검침월=str(b),기존기록기준=max(known) if known else np.nan,결정월=",".join(src)))
B=pd.DataFrame(rows); B.to_csv(RES/"A_tariff"/"rolloff.csv",index=False,encoding="utf-8-sig"); print(B.to_string())
y=list(B["기존기록기준"].values[:11])
fig,ax=plt.subplots(figsize=(7.2,2.8))
xs=[i-0.5 for i in range(11)]+[10.5]; ax.stairs(y,xs,color=C1,lw=2.2,baseline=None,zorder=3)
ax.axvspan(10.5,11.5,color=C2,alpha=0.12,lw=0)
ax.text(-0.3,223.2,"222kW (21.01·21.07 기록)",fontsize=8.5); ax.text(8.6,219.2,"218kW (21.08)",fontsize=8.5); ax.text(9.6,205.2,"204kW (21.09)",fontsize=8.5,ha="center")
ax.text(11,207,"22.09~\n신규 기록만으로\n결정",fontsize=8,ha="center",color="#a0461f")
ax.set_xticks(range(12),[b[2:].replace("-",".") for b in B["검침월"]],fontsize=8); ax.set_xlim(-0.6,11.6); ax.set_ylim(190,228)
ax.set_ylabel("기존 기록에 의한 하한 (kW)"); ax.set_xlabel("검침월"); ax.grid(axis="x",visible=False)
plt.tight_layout(); plt.savefig(FIG/"L3_rolloff.png"); plt.close()

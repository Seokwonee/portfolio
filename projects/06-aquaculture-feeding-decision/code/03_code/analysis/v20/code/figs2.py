"""v20 그림. 모든 그림 제목·기간은 데이터에서 계산. 한글 폰트는 설치된 것을 찾아 쓰고, 없으면 기본 폰트(한글 깨질 수 있음)."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, numpy as np, pandas as pd, matplotlib
os.chdir(os.path.dirname(os.path.abspath(__file__)))
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
def _pick_font():
    for fp in [os.environ.get("V19_FONT",""),"/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
               "C:/Windows/Fonts/malgun.ttf","/System/Library/Fonts/AppleSDGothicNeo.ttc","/Library/Fonts/AppleGothic.ttf"]:
        if fp and os.path.exists(fp):
            try: fm.fontManager.addfont(fp); return fm.FontProperties(fname=fp).get_name()
            except Exception: pass
    for name in ["Malgun Gothic","AppleGothic","NanumGothic","Noto Sans CJK KR","Noto Sans KR"]:
        if any(f.name==name for f in fm.fontManager.ttflist): return name
    print("경고: 한글 폰트를 찾지 못해 기본 폰트 사용 (V19_FONT 환경변수로 경로 지정 가능)"); return None
_fn=_pick_font()
if _fn: plt.rcParams["font.family"]=_fn
plt.rcParams["axes.unicode_minus"]=False
INK="#1f2328"; SUB="#59636e"; GRID="#e6e8eb"; GREY="#8c959f"; GREY2="#b8bec5"; BLUE="#2f6fdb"; ORANGE="#d97706"; TEAL="#0f766e"
R="../results/"; FIG="../figures/"; os.makedirs(FIG,exist_ok=True)
def style(ax):
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["left","bottom"]: ax.spines[s].set_color(GREY2)
    ax.tick_params(colors=SUB,labelsize=9); ax.grid(color=GRID,lw=0.7); ax.set_axisbelow(True)
D=pd.read_csv("../../v15/data/clean_30min.csv",parse_dates=["ts_end"],index_col="ts_end").temp_C
M0=pd.read_csv(R+"R_meals_P0.csv",parse_dates=["day","t"]); M1=pd.read_csv(R+"R_meals_P1.csv",parse_dates=["day","t"])
HOT0=pd.Timestamp("2026-07-01"); SPLIT=pd.Timestamp("2026-08-17")
# ---------- 그림 1: 예시일 3개 (개선 최대 / 중앙 / 악화) ----------
d0=M0[M0.day>=HOT0].groupby("day").agg(P0=("DH27","sum"),v0=("valid","all")); d1=M1[M1.day>=HOT0].groupby("day").agg(P1=("DH27","sum"),v1=("valid","all"))
dd=d0.join(d1); dd=dd[dd.v0&dd.v1&(dd.P0>0)]; dd["gain"]=dd.P0-dd.P1
best=dd.gain.idxmax(); worst=dd.gain.idxmin(); med=(dd.gain-dd.gain.median()).abs().idxmin()
fig,axs=plt.subplots(1,3,figsize=(15,4.4),dpi=200,sharey=True)
for ax,(lab,day) in zip(axs,[("개선이 가장 큰 날",best),("개선이 중앙값인 날",med),("가장 나빠진 날",worst)]):
    real=D.reindex(pd.date_range(day+pd.Timedelta("04:00:00"),day+pd.Timedelta("23:00:00"),freq="30min"))
    ax.plot(real.index,real.values,color=INK,lw=1.8,label="실측 수온(30분 평균)")
    ax.axhline(27,color=GREY2,lw=0.9,ls=":"); ax.axhline(25,color=GREY2,lw=0.9,ls=":")
    lo,hi=np.nanmin(real.values),np.nanmax(real.values)
    for _,r in M0[M0.day==day].iterrows():
        ax.axvspan(r.t,r.t+pd.Timedelta("3h"),ymin=0,ymax=0.06,color=GREY,alpha=0.8,lw=0)
        ax.axvline(r.t,color=GREY,lw=1,ls="--")
    for _,r in M1[M1.day==day].iterrows():
        ax.axvspan(r.t,r.t+pd.Timedelta("3h"),ymin=0.07,ymax=0.13,color=BLUE,alpha=0.8,lw=0)
        ax.axvline(r.t,color=BLUE,lw=1.2)
    g=dd.loc[day]
    ax.set_title(f"{lab} · {day:%m/%d}\n27℃ 초과노출 P0 {g.P0:.1f} → P1 {g.P1:.1f} ℃·h",fontsize=10,color=INK)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H시")); style(ax)
axs[0].set_ylabel("수온 (℃)",color=SUB)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([],[],color=INK,lw=1.8,label="실측 수온"),Line2D([],[],color=GREY,ls="--",label="P0 기준일정 09·13·17시 급이(아래 막대: 노출 3시간)"),
                       Line2D([],[],color=BLUE,label="P1 예측기반 급이시각(위 막대: 노출 3시간)")],fontsize=8.5,frameon=False,loc="lower center",ncol=3)
fig.subplots_adjust(bottom=0.2); fig.suptitle(f"그림 1. 예시일 (실측 수질자료 기반 정책 백테스트, 대표성 없음 · 7/1~10/4 중 P0 노출이 있는 {len(dd)}일에서 선택)",fontsize=11,color=INK,x=0.01,ha="left")
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(FIG+"fig1_examples.png"); plt.close()
# ---------- 그림 2: 주별 27℃ 초과노출 ----------
def wk(M,name):
    m=M[(M.day>=HOT0)&M.valid].copy(); m["w"]=m.day.dt.to_period("W-SUN").dt.start_time; return m.groupby("w").DH27.sum().rename(name)
MO=pd.read_csv(R+"R_meals_OracleF.csv",parse_dates=["day","t"])
W=pd.concat([wk(M0,"P0"),wk(M1,"P1"),wk(MO,"OracleF")],axis=1); W=W[W.P0>0]
fig,ax=plt.subplots(figsize=(10,4.4),dpi=200); x=np.arange(len(W)); b=0.27
for i,(c,col,lab) in enumerate([("P0",GREY,"P0 기준일정 09·13·17시(문헌 일정)"),("P1",BLUE,"P1 예측기반 급이시각"),("OracleF",GREY2,"Oracle(미래 실측을 안다고 가정)")]):
    ax.bar(x+(i-1)*b,W[c],b-0.03,color=col,label=lab)
for i,w in enumerate(W.index):
    red=100*(1-W.P1.iloc[i]/W.P0.iloc[i]); ax.text(i,max(W.P0.iloc[i],W.P1.iloc[i])+1,f"{red:+.0f}%".replace("+","−",1) if red>0 else f"+{-red:.0f}%",ha="center",fontsize=8.5,color=SUB)
ax.set_xticks(x); ax.set_xticklabels([f"{w:%m/%d}주" for w in W.index],fontsize=9)
ax.axvline(np.searchsorted(W.index,SPLIT)-0.5,color=GREY2,ls="--",lw=1); ax.text(np.searchsorted(W.index,SPLIT)-0.45,ax.get_ylim()[1]*0.92,"← 개발 | 확인 →",fontsize=8.5,color=SUB)
ax.set_ylabel("급이 후 3시간 27℃ 초과노출 (℃·h)",color=SUB); style(ax); ax.legend(fontsize=8.5,frameon=False)
ax.set_title(f"그림 2. 주별 급이 후 27℃ 초과노출 (P0>0인 {len(W)}주, 숫자는 P1의 P0 대비 변화)",fontsize=11,color=INK,loc="left")
fig.tight_layout(); fig.savefig(FIG+"fig2_weekly_feed.png"); plt.close()
# ---------- 그림 3: 환수 감량 허용 (시나리오) ----------
fl={n:pd.read_csv(R+f"R_flow_{n}.csv",parse_dates=["t"]) for n in ["P2","P1F","P3","OracleJ"]}
fig,axs=plt.subplots(1,2,figsize=(14,4.4),dpi=200,gridspec_kw=dict(width_ratios=[2.2,1]))
ax=axs[0]
for n,col,lab in [("OracleJ",GREY2,"Oracle"),("P2",GREY,"P2 기준일정+환수"),("P3",BLUE,"P3 통합")]:
    s=fl[n].set_index("t").allow.resample("W-SUN",label="left",closed="left").sum()/2
    ax.plot(s.index,s.values,color=col,lw=2 if n=="P3" else 1.4,marker="o",ms=3,label=lab)
ax.set_ylabel("주간 감량 허용 시간 (h)",color=SUB); style(ax); ax.legend(fontsize=8.5,frameon=False)
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
t0=fl["P3"].t.min(); t1=fl["P3"].t.max()
ax.set_title(f"그림 3a. [시나리오] 주간 환수 감량 허용 시간 ({t0:%m/%d}~{t1:%m/%d})",fontsize=11,color=INK,loc="left")
RS=pd.read_csv(R+"main_flow_reasons_pct.csv",index_col=0).loc["P3"].sort_values()
lab={"fcst_hot":"예측 수온≥25℃","fcst_lowDO":"예측 DO<7","now_hot":"현재 수온≥25℃","post_feed":"급이 후 4시간","no_fcst":"예측 없음","qc":"QC 결측","rapid":"급변","rapid_unknown":"급변 판정 불가"}
ax=axs[1]; ax.barh([lab.get(k,k) for k in RS.index],RS.values,color=BLUE); style(ax)
for i,v in enumerate(RS.values): ax.text(v+0.5,i,f"{v:.0f}%",va="center",fontsize=8.5,color=SUB)
ax.set_xlabel("차단된 30분 구간 비율 (%, 중복 가능)",color=SUB); ax.set_title("그림 3b. P3 감량 차단 사유",fontsize=11,color=INK,loc="left")
fig.tight_layout(); fig.savefig(FIG+"fig3_flow.png"); plt.close()
# ---------- 그림 4: 안정성 Pareto ----------
S=pd.read_csv(R+"SENS2_stab.csv")
fig,ax=plt.subplots(figsize=(8,4.8),dpi=200)
for f,col,mk in [(1.5,BLUE,"o"),(3.0,ORANGE,"s"),(6.0,TEAL,"^")]:
    s=S[S.freeze_h==f].sort_values("kappa")
    ax.plot(s.all_P1_replans_per_day,s.all_P1_DH27red,color=col,marker=mk,lw=1.2,label=f"확정구간 {f:g}시간")
    for _,r in s.iterrows(): ax.annotate(f"κ={r.kappa:g}",(r.all_P1_replans_per_day,r.all_P1_DH27red),fontsize=7.5,color=SUB,xytext=(4,3),textcoords="offset points")
ax.set_xlabel("하루 평균 계획 변경 횟수 (일일계획 이후)",color=SUB); ax.set_ylabel("27℃ 초과노출 감소율 (%, P1 vs P0)",color=SUB); style(ax); ax.legend(fontsize=8.5,frameon=False)
ax.set_title("그림 4. 운영 안정성과 노출감소의 교환관계 (7/1~10/4)",fontsize=11,color=INK,loc="left")
fig.tight_layout(); fig.savefig(FIG+"fig4_pareto.png"); plt.close()
# ---------- 그림 5: 경로 포함률 (전체 + 주별) ----------
C=pd.read_csv(R+"C1_coverage.csv"); CW=pd.read_csv(R+"C1_coverage_weekly.csv",parse_dates=["주"])
c=C[C["기간"]=="7/1~10/5"].set_index("방법")
order=[("v17 같은 적합자료 잔차 q90/q10","v17 같은 자료\n잔차 q90/q10",GREY2),("v18 표본 밖 한계 q90/q10","표본 밖 한계\nq90/q10",GREY2),
       ("경험적 경로 잔차 보정 α=0.05 (기본)","경험적 경로 잔차\n보정 α=0.05 (기본)",BLUE),("경험적 경로 잔차 보정 α=0.025 (보수 민감도)","경험적 경로 잔차\n보정 α=0.025 (민감도)",GREY)]
fig,axs=plt.subplots(1,2,figsize=(14,4.4),dpi=200,gridspec_kw=dict(width_ratios=[1,1.4]))
ax=axs[0]; vals=[c.loc[k,"동시경로"] for k,_,_ in order]
ax.bar(range(4),vals,color=[col for *_,col in order],width=0.6)
for i,(k,_,_) in enumerate(order): ax.text(i,max(vals[i],0.9)+0.015,f"{100*vals[i]:.1f}%\n(주별 최저 {100*c.loc[k,'주별_최저']:.0f}%)",ha="center",fontsize=8,color=INK)
ax.axhline(0.9,color=ORANGE,ls="--",lw=1); ax.text(-0.45,0.86,"목표 90%",fontsize=8.5,color=ORANGE)
ax.set_xticks(range(4)); ax.set_xticklabels([l for _,l,_ in order],fontsize=8); ax.set_ylim(0,1.12); ax.set_ylabel("앞 2시간 수온·DO 동시 포함률",color=SUB); style(ax)
ax.set_title(f"그림 5a. 전체 포함률 (7/1~10/5 원점, n={int(c.n.iloc[0])})",fontsize=11,color=INK,loc="left")
ax=axs[1]
for k,lab,col,mk in [(order[2][0],"α=0.05 (기본)",BLUE,"o"),(order[3][0],"α=0.025 (민감도)",GREY,"s"),(order[1][0],"표본 밖 한계 q90/q10",GREY2,"^")]:
    w=CW[(CW["기간"]=="7/1~10/5")&(CW["방법"]==k)]; ax.plot(w["주"],w["동시경로"],color=col,marker=mk,ms=4,lw=1.6,label=lab)
ax.axhline(0.9,color=ORANGE,ls="--",lw=1); ax.set_ylim(0,1.05); style(ax); ax.legend(fontsize=8.5,frameon=False,loc="lower left")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d")); ax.set_ylabel("주별 동시 포함률",color=SUB)
n9=int(c.loc[order[2][0],"주_090미만"]); nw=int(c.loc[order[2][0],"주수"])
ax.set_title(f"그림 5b. 주별 포함률 — 기본 설정에서 {nw}주 중 {n9}주가 90% 미만",fontsize=11,color=INK,loc="left")
fig.tight_layout(); fig.savefig(FIG+"fig5_coverage.png"); plt.close()
print("best",best.date(),"median",med.date(),"worst",worst.date(),"| hot weeks",len(W))

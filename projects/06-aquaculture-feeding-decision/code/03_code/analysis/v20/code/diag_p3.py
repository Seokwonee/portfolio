"""v19 P3 정렬 진단 (v18 정의 오류 수정).
v18은 일일계획 시점 예측을, 이후 재계획이 반영된 실제 실행과 비교했다(같은 계획 비교가 아님).
v19 주 진단: 재계획을 끈 실행(replan=False)에서 '일일계획 그대로'의 실제 제어기 허용과 비교.
참고 진단: 재계획을 켠 본 실행과의 비교(v18 방식)도 함께 저장.
일일계획을 만들지 못한 날은 이유별로 분류."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import sim2, run2
OUT="../results/"
days=run2.DAYS
rows=[]; fails=[]
for mode_lab,replan in [("일일계획 고정(주 진단)",False),("재계획 포함(v18 방식, 참고)",True)]:
    for orc in [False,True]:
        P=dict(sim2.DEF); P["replan"]=replan
        sim2.DIAG.clear(); sim2.DIAG_FAIL.clear(); sim2._cache.clear()
        M,F,Dd=sim2.run_policy(P,"joint",True,orc,days)
        Dg=pd.DataFrame(sim2.DIAG)
        for x in sim2.DIAG_FAIL: fails.append(dict(진단=mode_lab,oracle=orc,**{k:v for k,v in x.items() if k!="oracle"}))
        tday=pd.Timedelta(P["win"][0]+":00")-pd.Timedelta(hours=P["freeze_h"])
        for _,r in Dg.iterrows():
            d=r.day; f=F[(F.t>=d+tday)&(F.t<d+pd.Timedelta("1D"))]
            rows.append(dict(진단=mode_lab,oracle=orc,day=d,pred_allow=r.pred_allow_dayplan,real_allow=int(f.allow.sum()),
                             blocked_rapid_qc=int(f.reasons.str.contains("rapid|qc").sum()),replans_changed=int(Dd.set_index("day").loc[d,"replans_changed"]),plan=r.plan_day))
A=pd.DataFrame(rows); A.to_csv(OUT+"D_p3_alignment_daily.csv",index=False)
FL=pd.DataFrame(fails); FL.to_csv(OUT+"D_p3_alignment_missing_days.csv",index=False)
summ=[]
for (ml,orc),g in A.groupby(["진단","oracle"],sort=False):
    for lab,gg in [("6/8~10/4 전체",g),("허용이 있는 날만",g[(g.pred_allow>0)|(g.real_allow>0)]),("7/1~10/4",g[g.day>=run2.HOT0])]:
        e=gg.real_allow-gg.pred_allow
        summ.append(dict(진단=ml,oracle=orc,범위=lab,계획일수=len(gg),전체일수=len(days),pred_sum_h=gg.pred_allow.sum()/2,real_sum_h=gg.real_allow.sum()/2,
                         mean_err_intervals=e.mean(),mae_intervals=e.abs().mean(),within_1=(e.abs()<=1).mean(),
                         corr=np.corrcoef(gg.pred_allow,gg.real_allow)[0,1] if gg.pred_allow.std()>0 else np.nan,
                         days_with_replan_change=int((gg.replans_changed>0).sum()),days_rapid_qc_block=int((gg.blocked_rapid_qc>0).sum())))
S=pd.DataFrame(summ); S.to_csv(OUT+"D_p3_alignment_summary.csv",index=False,float_format="%.3f")
m3=pd.read_csv(OUT+"R_meals_P3.csv",parse_dates=["day","t"]); m1=pd.read_csv(OUT+"R_meals_P1F.csv",parse_dates=["day","t"])
diff=(m3.t!=m1.t); hot=m3.day>=run2.HOT0
cmp=dict(meals=len(m3),meals_diff_all=int(diff.sum()),meals_diff_hot=int((diff&hot).sum()),days_diff=int(m3[diff].day.nunique()))
pd.DataFrame([cmp]).to_csv(OUT+"D_p3_vs_p1f_meals.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(S.round(3).to_string(index=False)); print(cmp)
print(FL.groupby(["진단","oracle","reason"]).size() if len(FL) else "no missing")

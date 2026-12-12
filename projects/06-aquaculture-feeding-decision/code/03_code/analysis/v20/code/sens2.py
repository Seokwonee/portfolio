"""v18-4 민감도·검증.
python3 sens2.py stab     # 확정구간 1.5/3/6h × 최소개선 κ: 노출감소 vs 계획변경 (Pareto)
python3 sens2.py feed     # 예측모형 P/S24/LR, 분위수 q, 기준일정 대안
python3 sens2.py p3       # P3·환수 파라미터 (δ, 연속상한, 휴지, 급이보호, θ_r, ε, g_min)
SIM2_CALIB=../results/F2_calibrated_a0.025.npz python3 sens2.py alpha   # 경로보정 α=0.025씩
python3 sens2.py lohwo    # leave-one-hot-week-out: 다른 주로 설정 선택 → 남긴 주 평가
결과: ../results/SENS2_<group>.csv"""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, itertools, numpy as np, pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import sim2, run2
OUT="../results/"; HOT0=run2.HOT0; SPLIT=run2.SPLIT; END=pd.Timestamp("2026-10-04"); START=pd.Timestamp("2026-06-08")
def summarize(R,P,label,extra):
    feedN=[n for n in ["P0","P1","P3","OracleF"] if n in R]
    row=dict(label=label,**extra)
    for lab,s,e in [("all",HOT0,END),("dev",HOT0,SPLIT-pd.Timedelta("1D")),("conf",SPLIT,END)]:
        T,_=run2.feed_table(R,feedN,s,e)
        for n in feedN:
            if n=="P0": row[f"{lab}_P0_DH27"]=T.loc["P0","DH27"]; continue
            row[f"{lab}_{n}_DH27red"]=T.loc[n,"DH27_red_pct"]
            if lab=="all":
                row[f"{lab}_{n}_DH25red"]=T.loc[n,"DH25_red_pct"]; row[f"{lab}_{n}_DH28red"]=T.loc[n,"DH28_red_pct"]
                row[f"{lab}_{n}_replans"]=T.loc[n,"replans_changed"]; row[f"{lab}_{n}_meals_changed"]=T.loc[n,"meals_changed"]
                row[f"{lab}_{n}_replans_per_day"]=T.loc[n,"replans_per_day"]; row[f"{lab}_{n}_abs_shift_h"]=T.loc[n,"mean_abs_shift_h"]
        if lab=="all": row["meals"]=int(T.loc["P0","meals"])
    flowN=[n for n in ["P2","P1F","P3","OracleJ"] if n in R]
    if flowN:
        for lab,s in [("jun_oct",START),("jul_oct",HOT0)]:
            F=run2.flow_table(R,flowN,P,s,END)
            for n in flowN:
                row[f"{lab}_{n}_allow_h"]=F.loc[n,"allow_h"]
                if lab=="jun_oct":
                    row[f"{n}_viol_int_T_h"]=F.loc[n,"viol_int_T_h"]; row[f"{n}_viol_path_T_n"]=F.loc[n,"viol_path_T_n"]
                    row[f"{n}_viol_path_DOd_n"]=F.loc[n,"viol_path_DOd_n"]; row[f"{n}_viol_path_DO6_n"]=F.loc[n,"viol_path_DO6_n"]
    return row
def go(configs,pols,fname):
    rows=[]
    for label,upd in configs:
        P=dict(sim2.DEF); P.update(upd)
        sim2._cache.clear()
        R=run2.run_all(P,{k:run2.POL[k] for k in pols},verbose=False)
        rows.append(summarize(R,P,label,{k:(v if not isinstance(v,tuple) else "|".join(v)) for k,v in upd.items()}))
        print(label,flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT+fname,index=False,float_format="%.3f"); return df
g=sys.argv[1]
if g=="stab":
    cf=[(f"freeze{f}_kappa{k}",dict(freeze_h=f,kappa=k)) for f in [1.5,3.0,6.0] for k in [0.0,0.25,0.5,1.0,2.0]]
    go(cf,["P0","P1","P3","OracleF","P2","P1F"],"SENS2_stab.csv")
elif g=="feed":
    cf=[(f"model_{m}",dict(model=m)) for m in ["P","S24","LR"]]+[(f"q{q}",dict(q_feed=q)) for q in [0.5,0.7,0.9]]
    cf+=[(f"base_{'-'.join(x[:2] for x in b)}",dict(base=b)) for b in [("07:00","12:00","17:00"),("08:00","13:00","18:00"),("08:00","12:00","17:00"),("06:00","11:00","16:00"),("07:00","11:00","15:00")]]
    cf+=[(f"thetaf{t}",dict(theta_f=t)) for t in [24.0,26.0,27.0]]
    go(cf,["P0","P1","OracleF","P2","P1F","P3"],"SENS2_feed.csv")
elif g=="p3":
    cf=[("default",{})]+[(f"delta{d}",dict(delta=d)) for d in [0.5,1.5]]+[(f"maxrun{m}",dict(max_run_min=m)) for m in [30,120,240]]
    cf+=[(f"rest{r}",dict(rest_min=r)) for r in [30,120]]+[(f"postfeed{p}",dict(post_feed_h=p)) for p in [2,3,6]]
    cf+=[(f"thetar{t}",dict(theta_r=t)) for t in [24.0,26.0,27.0]]+[(f"eps{e}",dict(eps=e)) for e in [0.0,1.0,2.0]]+[(f"gmin{x}",dict(g_min=x)) for x in [1,4]]+[("do_model_LR",dict(do_model="LR"))]
    go(cf,["P0","P1","P3","P2","P1F","OracleJ"],"SENS2_p3.csv")
elif g=="alpha":
    go([("alpha0.025",{})],["P0","P1","P3","P2","P1F","OracleJ"],"SENS2_alpha0.025.csv")
elif g=="lohwo":
    grid=[dict(q_feed=q,freeze_h=f,kappa=k) for q in [0.5,0.7,0.9] for f in [1.5,3.0] for k in [0.0,0.25,0.5]]
    days=pd.date_range("2026-06-08",END)
    Ms=[]
    for upd in grid:
        P=dict(sim2.DEF); P.update(upd); sim2._cache.clear()
        M,_,_=sim2.run_policy(P,"feed",False,False,days); M["k"]=M.groupby("day").cumcount(); Ms.append(M.set_index(["day","k"]))
    M0,_,_=sim2.run_policy(sim2.DEF,"fixed",False,False,days); M0["k"]=M0.groupby("day").cumcount(); M0=M0.set_index(["day","k"])
    keep=M0.index[(M0.valid)&(M0.index.get_level_values(0)>=HOT0)]
    for M in Ms: keep=keep.intersection(M.index[M.valid])
    wk=pd.Series(keep.get_level_values(0)).dt.to_period("W-SUN").astype(str).values; W=sorted(set(wk))
    base=np.array([M0.loc[keep,"DH27"].values[wk==w].sum() for w in W])
    pol=np.array([[M.loc[keep,"DH27"].values[wk==w].sum() for w in W] for M in Ms])  # config × week
    rows=[]; held=[]
    for j,w in enumerate(W):
        oth=np.arange(len(W))!=j
        red_oth=1-pol[:,oth].sum(1)/base[oth].sum(); c=int(np.argmax(red_oth))
        held.append(pol[c,j]); dflt=grid.index(dict(q_feed=0.7,freeze_h=1.5,kappa=0.25))
        rows.append(dict(held_week=w,P0_DH27=base[j],chosen=str(grid[c]),chosen_DH27=pol[c,j],default_DH27=pol[dflt,j],
                         default_red_drop_this_week=100*(1-pol[dflt,oth].sum()/base[oth].sum())))
    df=pd.DataFrame(rows)
    tot=dict(held_week="TOTAL",P0_DH27=base.sum(),chosen="(주마다 다름)",chosen_DH27=float(np.sum(held)),default_DH27=pol[grid.index(dict(q_feed=0.7,freeze_h=1.5,kappa=0.25))].sum(),
             default_red_drop_this_week=np.nan)
    df=pd.concat([df,pd.DataFrame([tot])]); df["chosen_red_pct"]=100*(1-df.chosen_DH27/df.P0_DH27); df["default_red_pct"]=100*(1-df.default_DH27/df.P0_DH27)
    df.to_csv(OUT+"SENS2_lohwo.csv",index=False,float_format="%.3f")
    G=pd.DataFrame([dict(**g_,red_all=100*(1-pol[i].sum()/base.sum())) for i,g_ in enumerate(grid)]); G.to_csv(OUT+"SENS2_lohwo_grid.csv",index=False,float_format="%.3f")
    print(df.round(2).to_string(index=False)); print(G.round(2).to_string(index=False))

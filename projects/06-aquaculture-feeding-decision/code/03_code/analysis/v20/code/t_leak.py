"""v19 미래정보 누설 시험 (v18보다 범위 확대).
A. 파이프라인: 기준시각 c 이후의 수온·DO·염분 실측을 무작위로 바꾼 자료로 f2_forecasts.py와 calib.py(α=0.05)를 처음부터 다시 실행.
   원점 ≤ c 인 모든 점예측(T_P,T_S24,T_LR,DO_P,DO_LR)·분위수(Q_*)·경로보정(C_*) 배열이 원래와 완전히 같아야 한다.
   대조: 원점 > c 인 배열은 달라져야 한다(시험이 작동하는지).
   c: 주 경계 2개, 주 중간 고수온 시각 1개, 포함률이 가장 낮았던 주 경계 1개.
B. 정책: 시각 t* 이후 실측만 바꿨을 때 t* 이전의 환수 결정·일일계획·이미 정해진 끼니가 같아야 한다(P1과 P3).
   날짜: 결측이 가장 많은 날, 고수온일, 주 경계일(월), 확인기간 하루.
결과: ../results/T_leak.csv. 하나라도 실패하면 AssertionError."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, sys, subprocess, tempfile, numpy as np, pandas as pd
rng=np.random.default_rng(7); res=[]
src="../../v15/data/clean_30min.csv"; base=pd.read_csv(src,parse_dates=["ts_end"])
B0=np.load("../results/F2_points.npz",allow_pickle=True); C0=np.load("../results/F2_calibrated.npz",allow_pickle=True)
O=pd.to_datetime([str(o) for o in B0["origins"]])
for c in ["2026-07-06 00:00","2026-08-19 13:30","2026-08-17 00:00","2026-09-28 00:00"]:
    cut=pd.Timestamp(c); d=base.copy(); m=d.ts_end>cut
    for col,mu,sd in [("temp_C",28,3),("do_mg_L",5,2),("salinity_PSU",30,3)]: d.loc[m,col]=rng.normal(mu,sd,m.sum())
    with tempfile.TemporaryDirectory() as td:
        dp=os.path.join(td,"clean.csv"); d.to_csv(dp,index=False); env=dict(os.environ,V19_DATA=dp,V19_RES=td+os.sep,PYTHONIOENCODING="utf-8")
        for scr in [["f2_forecasts.py"],["calib.py","0.05"]]: subprocess.run([sys.executable,"-I"]+scr,env=env,check=True,capture_output=True)
        B1=np.load(os.path.join(td,"F2_points.npz"),allow_pickle=True); C1=np.load(os.path.join(td,"F2_calibrated.npz"),allow_pickle=True)
        past=O<=cut; fut=O>cut
        for Z0,Z1,keys in [(B0,B1,[k for k in B0.files if k!="origins"]),(C0,C1,[k for k in C0.files if k not in ("origins","QS")])]:
            for k in keys:
                a,b=Z0[k],Z1[k]
                same_past=bool(np.array_equal(a[past],b[past],equal_nan=True))
                changed_future=not np.array_equal(a[fut],b[fut],equal_nan=True)
                res.append(dict(test="A_pipeline",cut=c,array=k,past_identical=same_past,future_changed=changed_future))
    print("A",c,"done",flush=True)
# ---------- B. 정책 ----------
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import sim2
P=dict(sim2.DEF)
G=sim2.G; nanday=pd.Series(np.isnan(sim2.TT),index=G)[(G>=pd.Timestamp("2026-06-08"))&(G<pd.Timestamp("2026-10-05"))].groupby(lambda t:t.normalize()).sum().idxmax()
cases=[(nanday,"12:00","결측 최다일"),(pd.Timestamp("2026-08-08"),"11:00","고수온일"),(pd.Timestamp("2026-08-17"),"09:30","주 경계(월)"),(pd.Timestamp("2026-09-02"),"15:00","확인기간")]
for day,tcut,lab in cases:
    tstar=day+pd.Timedelta(tcut+":00"); ti=sim2.gpos[tstar]
    for mode in ["feed","joint"]:
        out=[]
        for scr in [False,True]:
            T0,D0,S0=sim2.TT,sim2.DD,sim2.SS; sim2.TT,sim2.DD,sim2.SS=T0.copy(),D0.copy(),S0.copy()
            if scr:
                n=len(sim2.TT)-ti-1; sim2.TT[ti+1:]=rng.normal(30,3,n); sim2.DD[ti+1:]=rng.normal(5,2,n); sim2.SS[ti+1:]=rng.normal(30,3,n)
            sim2._cache.clear(); sim2.DIAG.clear()
            plan,flow,_,_,_=sim2.run_day(day,P,mode,True,False,(0,10**6))
            out.append(([f[1] for f in flow if f[0]<=tstar],[x["plan_day"] for x in sim2.DIAG],[p for p in plan if p<=ti],[f[2] for f in flow if f[0]>tstar]))
            sim2.TT,sim2.DD,sim2.SS=T0,D0,S0
        res.append(dict(test="B_policy",cut=f"{day.date()} {tcut} ({lab})",array=mode,past_identical=out[0][:3]==out[1][:3],future_changed=out[0][3]!=out[1][3]))
R=pd.DataFrame(res); R.to_csv("../results/T_leak.csv",index=False)
pd.set_option("display.width",200)
print(R.groupby(["test","cut"]).agg(n=("past_identical","size"),past_identical_all=("past_identical","all"),future_changed_any=("future_changed","any")).to_string())
assert R.past_identical.all(), "누설 의심: 기준시각 이전 값이 바뀜"
assert R.groupby(["test","cut"]).future_changed.any().all(), "대조 실패: 시험이 미래 변화를 감지하지 못함"
print("PASS")

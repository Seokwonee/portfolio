"""TimesFM 결과가 오면 이 파일 하나만 실행하면 된다.
사용: python tfm_run_all.py 결과.csv [모델이름필터 또는 -] [저장이름(기본 TFM)]
하는 일
  0) 예측·보정 배열(npz)이 없으면 f2_forecasts.py, calib.py로 먼저 만든다(LR 기준선)
  1) tfm_hook.py 로 외부 예측을 F2_points.npz에 추가
  2) calib.py 로 LR과 똑같은 규칙(과거 14일 표본 밖 오차)으로 분위수·경로보정 생성
  3) 정확도: 7/1~10/5, 모든 모형 공통 유효표본 MAE                 → results/TFM_accuracy_<이름>.csv
  4) 경로 포함률: 전체·주별 (수온은 해당 모형, DO는 지속예측)       → results/TFM_coverage_<이름>.csv
  5) 정책: 같은 틀로 P0/P1/P3/Oracle(급이), P2/P1F/P3/Oracle(환수)  → results/TFM_policy_<이름>.csv
  6) 요약 표                                                         → results/TFM_summary_<이름>.md
LR 결과(main_*.csv)와 나란히 비교한다. TimesFM이 나쁘면 나쁜 그대로 보고한다."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, sys, subprocess, numpy as np, pandas as pd
R="../results/"
def run(args):
    print("[run]"," ".join(args),flush=True); subprocess.run([sys.executable,"-I"]+args,check=True,env=dict(os.environ,PYTHONIOENCODING="utf-8"))
if sys.argv[1]=="--policy":   # 내부용: 보정 배열을 새로 읽도록 별도 프로세스에서 실행
    name=sys.argv[2]; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
    import sim2, run2
    rows=[]
    for model in ["LR",name]:
        P=dict(sim2.DEF); P["model"]=model; sim2._cache.clear()
        Rr=run2.run_all(P,verbose=False)
        T,common=run2.feed_table(Rr,["P0","P1","P3","OracleF"],run2.HOT0,pd.Timestamp("2026-10-04"))
        Td,_=run2.feed_table(Rr,["P0","P1"],run2.HOT0,run2.SPLIT-pd.Timedelta("1D")); Tc,_=run2.feed_table(Rr,["P0","P1"],run2.SPLIT,pd.Timestamp("2026-10-04"))
        bs=run2.week_boot(Rr,common,"P0","P1","DH27")
        Fl=run2.flow_table(Rr,["P2","P1F","P3","OracleJ"],P,pd.Timestamp("2026-06-08"),pd.Timestamp("2026-10-04"))
        rows.append(dict(model=model,meals=int(T.loc["P0","meals"]),P0_DH27=T.loc["P0","DH27"],P1_DH27=T.loc["P1","DH27"],
                         P1_DH25_red=T.loc["P1","DH25_red_pct"],P1_DH27_red=T.loc["P1","DH27_red_pct"],P1_DH28_red=T.loc["P1","DH28_red_pct"],
                         P1_DH27_red_lo=bs["lo"],P1_DH27_red_hi=bs["hi"],dev_P1_DH27_red=Td.loc["P1","DH27_red_pct"],conf_P1_DH27_red=Tc.loc["P1","DH27_red_pct"],
                         P1_replans_per_day=T.loc["P1","replans_per_day"],Oracle_DH27_red=T.loc["OracleF","DH27_red_pct"],
                         P2_allow_h=Fl.loc["P2","allow_h"],P1F_allow_h=Fl.loc["P1F","allow_h"],P3_allow_h=Fl.loc["P3","allow_h"],
                         P3_viol_path_T=int(Fl.loc["P3","viol_path_T_n"]),P3_viol_path_DO7=int(Fl.loc["P3","viol_path_DOd_n"]),P3_viol_int_T_h=Fl.loc["P3","viol_int_T_h"]))
    pd.DataFrame(rows).to_csv(R+f"TFM_policy_{name}.csv",index=False,float_format="%.3f"); sys.exit(0)
src=os.path.abspath(sys.argv[1]); filt=sys.argv[2] if len(sys.argv)>2 else "-"; name=sys.argv[3] if len(sys.argv)>3 else "TFM"
if not os.path.exists(R+"F2_points.npz") and not os.path.exists(R+"F2_points_noTFM.npz"): run(["f2_forecasts.py"])
run(["tfm_hook.py",src,filt,name]); run(["calib.py"])
# ---------- 정확도 ----------
c=pd.read_csv("../../v15/data/clean_30min.csv",parse_dates=["ts_end"],index_col="ts_end")
Z=np.load(R+"F2_points.npz",allow_pickle=True); K=np.load(R+"F2_calibrated.npz",allow_pickle=True); O=pd.to_datetime([str(o) for o in Z["origins"]])
sel=O>=pd.Timestamp("2026-07-01"); Y=np.stack([c.temp_C.reindex(O+pd.Timedelta(minutes=30*h)).values for h in range(1,49)],1)
models=["P","S24","LR",name]; ok=sel[:,None]&~np.isnan(Y)
for m in models: ok&=~np.isnan(Z[f"T_{m}"])
acc=[]
for m in models:
    E=np.abs(Z[f"T_{m}"]-Y); r=dict(model=m)
    for h in [1,2,4,6,12,24,36,48]: r[f"MAE_{h/2:g}h"]=np.nanmean(np.where(ok[:,h-1],E[:,h-1],np.nan))
    r["n_공통(h=6)"]=int(ok[:,5].sum()); acc.append(r)
A=pd.DataFrame(acc); A.to_csv(R+f"TFM_accuracy_{name}.csv",index=False,float_format="%.3f")
# ---------- 경로 포함률 ----------
YT=Y[:,:4]; YD=np.stack([c.do_mg_L.reindex(O+pd.Timedelta(minutes=30*k)).values for k in range(1,5)],1); LD=Z["DO_P"][:,:4]-K["C_DO_P"][:,None]
cov=[]
for m in ["LR",name]:
    UT=Z[f"T_{m}"][:,:4]+K[f"C_T_{m}"][:,None]
    okc=sel&~np.isnan(YT).any(1)&~np.isnan(YD).any(1)&~np.isnan(UT).any(1)&~np.isnan(LD).any(1)
    b=(YT[okc]<=UT[okc]).all(1)&(YD[okc]>=LD[okc]).all(1); W=pd.Series(b).groupby(pd.Series(O[okc]).dt.to_period("W-SUN").values).mean()
    cov.append(dict(model=m,n=int(okc.sum()),T경로=(YT[okc]<=UT[okc]).all(1).mean(),동시경로=b.mean(),주별_최저=W.min(),주_090미만=int((W<0.9).sum()),주수=len(W),수온_평균여유=np.nanmean(K[f"C_T_{m}"][okc])))
C=pd.DataFrame(cov); C.to_csv(R+f"TFM_coverage_{name}.csv",index=False,float_format="%.3f")
# ---------- 정책 ----------
run(["tfm_run_all.py","--policy",name]); Pp=pd.read_csv(R+f"TFM_policy_{name}.csv")
L=[f"# {name} vs LR 비교 요약 (자동 생성)","",f"입력: `{os.path.basename(src)}`","","## 정확도 (7/1~10/5, 공통 유효표본 MAE ℃)","",A.round(3).to_markdown(index=False),"",
   "## 2시간 경로 포함률 (경험적 경로 잔차 보정 α=0.05, 수온만 모형별)","",C.round(3).to_markdown(index=False),"","## 정책 성과 (같은 틀, 7/1~10/4 급이 / 6/8~10/4 환수)","",Pp.round(2).T.to_markdown(),"",
   "읽는 법: P1_DH27_red가 급이 후 27℃ 초과노출 감소율(%), P3_allow_h가 통합 정책 환수 감량 검토 가능 시간(h). 정확도(MAE)가 좋아도 정책 성과가 나쁠 수 있으니 둘 다 보고."]
open(R+f"TFM_summary_{name}.md","w",encoding="utf-8").write("\n".join(L))
print("\n".join(L))

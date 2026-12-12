"""v18-3 주 정책 실행: P0, P1, P1F, P2, P3, OracleF, OracleJ.
실행 기간: 6/8~10/4 (표본 밖 보정값이 처음 생기는 주부터).
급이 주결과: 7/1~10/4, 정책 공통 유효끼니. 개발 7/1~8/16, 확인 8/17~10/4.
환수 결과: 6/8~10/4 및 7/1~10/4. 위반은 '구간 단위'(감량 구간 (t,t+30] 실측)와 '경로 단위'(t 이후 2시간 실측) 둘 다.
사용: python3 run2.py            (기본값)
      python3 run2.py tag key=val ...  (민감도: 결과 파일 접두어 tag)"""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import sim2
OUT="../results/"
DAYS=pd.date_range("2026-06-08","2026-10-04")
HOT0=pd.Timestamp("2026-07-01"); SPLIT=pd.Timestamp("2026-08-17")
POL={"P0":("fixed",False,False),"P1":("feed",False,False),"P2":("fixed",True,False),"P1F":("feed",True,False),
     "P3":("joint",True,False),"OracleF":("feed",False,True),"OracleJ":("joint",True,True)}
def parse(argv):
    P=dict(sim2.DEF); tag="main"
    if argv: tag=argv[0]
    for kv in argv[1:]:
        k,v=kv.split("="); P[k]=type(sim2.DEF[k])(v) if not isinstance(sim2.DEF[k],tuple) else tuple(v.split(","))
    return tag,P
def run_all(P,pols=POL,days=DAYS,verbose=True):
    R={}
    for name,(fm,fl,orc) in pols.items():
        t=time.time(); R[name]=sim2.run_policy(P,fm,fl,orc,days)
        if verbose: print(f"  {name}: {time.time()-t:.0f}s",flush=True)
    return R
def feed_table(R,names,start,end):
    """정책 공통 유효끼니(모든 정책에서 3시간 실측이 완전한 같은 날·같은 끼니 번호)만 사용."""
    keyed={}
    for n in names:
        M=R[n][0].copy(); M["k"]=M.groupby("day").cumcount(); M=M[(M.day>=start)&(M.day<=end)]; keyed[n]=M.set_index(["day","k"])
    common=None
    for n in names:
        v=keyed[n].index[keyed[n].valid]; common=v if common is None else common.intersection(v)
    rows=[]
    for n in names:
        M=keyed[n].loc[common]; Dd=R[n][2]; Dd=Dd[(Dd.day>=start)&(Dd.day<=end)]
        rows.append(dict(policy=n,meals=len(M),DH25=M.DH25.sum(),DH27=M.DH27.sum(),DH28=M.DH28.sum(),h28=M.h28.sum(),
                         meals_T3max_ge27=int((M.T3max>=27).sum()),meals_T3max_ge28=int((M.T3max>=28).sum()),
                         mean_abs_shift_h=M.shift_h.abs().mean(),days=len(Dd),replans_changed=int(Dd.replans_changed.sum()),
                         meals_changed=int(Dd.meals_changed.sum()),replans_per_day=Dd.replans_changed.mean(),
                         DOenv_min3h_mean=M.DOenv_min3h.mean()))
    T=pd.DataFrame(rows).set_index("policy")
    for c in ["DH25","DH27","DH28"]: T[c+"_red_pct"]=100*(1-T[c]/T.loc["P0",c])
    return T,common
def flow_table(R,names,P,start,end):
    rows=[]
    for n in names:
        F=R[n][1]; F=F[(F.t>=start)&(F.t<end+pd.Timedelta("1D"))]; a=F[F.allow]; N=len(F)
        r=dict(policy=n,intervals=N,allow_h=len(a)/2,allow_pct=100*len(a)/N,
               viol_int_T_h=(a.T_next>=P["theta_r"]).sum()/2,viol_int_DO6_h=(a.DO_next<6).sum()/2,
               viol_int_DOd_h=(a.DO_next<6+P["delta"]).sum()/2,
               viol_path_T_n=int((a.T_path_max>=P["theta_r"]).sum()),viol_path_DO6_n=int((a.DO_path_min<6).sum()),
               viol_path_DOd_n=int((a.DO_path_min<6+P["delta"]).sum()),
               max_T_next_allowed=a.T_next.max(),min_DO_next_allowed=a.DO_next.min())
        for rr in [0.6,0.7,0.8]:
            for nn in [1,2,3]: r[f"relE_r{rr}_n{nn}"]=100*(1-(len(a)/N)*(1-rr**nn))
        rows.append(r)
    return pd.DataFrame(rows).set_index("policy")
def reasons_table(R,names,start,end):
    rows=[]
    for n in names:
        F=R[n][1]; F=F[(F.t>=start)&(F.t<end+pd.Timedelta("1D"))]; N=len(F)
        cnt={}
        for s in F.reasons:
            for x in (s.split("|") if s else []): cnt[x]=cnt.get(x,0)+1
        rows.append(dict(policy=n,**{k:100*v/N for k,v in sorted(cnt.items())}))
    return pd.DataFrame(rows).set_index("policy")
def week_boot(R,common,a,b,metric="DH27",B=5000,seed=0):
    Ma=R[a][0].copy(); Ma["k"]=Ma.groupby("day").cumcount(); Ma=Ma.set_index(["day","k"]).loc[common]
    Mb=R[b][0].copy(); Mb["k"]=Mb.groupby("day").cumcount(); Mb=Mb.set_index(["day","k"]).loc[common]
    wk=pd.Series(Ma.index.get_level_values(0)).dt.to_period("W-SUN").values
    W=sorted(set(wk)); A=np.array([Ma[metric].values[wk==w].sum() for w in W]); Bv=np.array([Mb[metric].values[wk==w].sum() for w in W])
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(W),(B,len(W)))
    sa=A[idx].sum(1); sb=Bv[idx].sum(1); red=100*(1-sb/np.where(sa>0,sa,np.nan))
    return dict(base=a,policy=b,metric=metric,weeks=len(W),point=100*(1-Bv.sum()/A.sum()),lo=np.nanpercentile(red,2.5),hi=np.nanpercentile(red,97.5),
                p_le0=float(np.nanmean(red<=0)))
if __name__=="__main__":
    tag,P=parse(sys.argv[1:]); t0=time.time()
    R=run_all(P)
    for n,(M,F,Dd) in R.items():
        if tag=="main":
            M.to_csv(f"{OUT}R_meals_{n}.csv",index=False); Dd.to_csv(f"{OUT}R_daily_{n}.csv",index=False)
            if F is not None: F.to_csv(f"{OUT}R_flow_{n}.csv",index=False)
    feedN=["P0","P1","P3","OracleF","OracleJ"]
    out=[]
    for lab,s,e in [("hot_all",HOT0,pd.Timestamp("2026-10-04")),("dev",HOT0,SPLIT-pd.Timedelta("1D")),("confirm",SPLIT,pd.Timestamp("2026-10-04")),
                    ("jun",pd.Timestamp("2026-06-08"),HOT0-pd.Timedelta("1D"))]:
        T,common=feed_table(R,feedN,s,e); T.insert(0,"period",lab); out.append(T)
        if lab=="hot_all": COMMON=common
    FT=pd.concat(out); FT.to_csv(f"{OUT}{tag}_feed.csv",float_format="%.3f")
    flowN=["P2","P1F","P3","OracleJ"]
    FL=pd.concat([flow_table(R,flowN,P,pd.Timestamp("2026-06-08"),pd.Timestamp("2026-10-04")).assign(period="6/8~10/4"),
                  flow_table(R,flowN,P,HOT0,pd.Timestamp("2026-10-04")).assign(period="7/1~10/4")])
    FL.to_csv(f"{OUT}{tag}_flow.csv",float_format="%.3f")
    RS=reasons_table(R,flowN,pd.Timestamp("2026-06-08"),pd.Timestamp("2026-10-04")); RS.to_csv(f"{OUT}{tag}_flow_reasons_pct.csv",float_format="%.2f")
    if tag=="main":
        bs=[week_boot(R,COMMON,"P0",b,m) for b in ["P1","P3","OracleF"] for m in ["DH25","DH27","DH28"]]
        pd.DataFrame(bs).to_csv(f"{OUT}main_feed_bootstrap.csv",index=False,float_format="%.3f")
    pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
    print(FT[["period","meals","DH25","DH27","DH28","DH25_red_pct","DH27_red_pct","DH28_red_pct","replans_changed","meals_changed","replans_per_day"]].round(2).to_string())
    print(FL[["period","allow_h","allow_pct","viol_int_T_h","viol_int_DO6_h","viol_path_T_n","viol_path_DO6_n","viol_path_DOd_n","relE_r0.7_n3"]].round(2).to_string())
    print(f"total {time.time()-t0:.0f}s")

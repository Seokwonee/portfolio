"""v19 급이·환수 통합 시뮬레이터 (v18 sim2 + 06:00 경계 수정 + 진단용 재계획 끄기)
원래 설명: v18-3 급이·환수 통합 시뮬레이터 (하루 단위 시간 루프).
시간 표기: 30분 평균의 구간 끝 시각(ts_end). 결정 시각 t의 정보 = t까지 확정된 실측 + t에 만든 예측.
급이: (급이창 시작−확정구간) 시각에 일일계획, 이후 19:00까지 30분마다 재계획(확정구간 밖 끼니만), 계획 변경은 최소개선(hysteresis) 이상일 때만.
환수: 매 t에 구간 (t, t+30]의 감량 허용 여부 결정(C1~C9, 연속·휴지 상태전이).
P3: 후보 급이계획마다 '그날 남은 구간의 예측 감량 허용 수'를 실제 제어기와 같은 상태전이로 모의해 최대화(ε-제약)."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(CP949)에서도 한글·기호 출력 오류 없게
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import itertools, os, numpy as np, pandas as pd
H30=pd.Timedelta("30min")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
D=pd.read_csv("../../v15/data/clean_30min.csv",parse_dates=["ts_end"],index_col="ts_end")
G=pd.date_range("2026-05-15 00:00","2026-10-07 00:00",freq="30min"); gpos={t:i for i,t in enumerate(G)}
TT=D.temp_C.reindex(G).values; DD=D.do_mg_L.reindex(G).values; SS=D.salinity_PSU.reindex(G).values
_Zp=np.load("../results/F2_points.npz",allow_pickle=True); import os
_Zc=np.load(os.environ.get("SIM2_CALIB","../results/F2_calibrated.npz"),allow_pickle=True)
# npz는 접근할 때마다 압축을 다시 풀기 때문에 메모리로 한 번만 읽어 둔다(v18 속도 수정)
Zp={k:_Zp[k] for k in _Zp.files}; Zc={k:_Zc[k] for k in _Zc.files}
ORIG={pd.Timestamp(str(o)):k for k,o in enumerate(Zp["origins"])}; QS=[round(float(q),2) for q in Zc["QS"]]
NG=len(G)
def qi(q): return QS.index(round(q,2))
# v20: 기준일정 P0를 문헌 일정 09·13·17시로 변경(국내 가자미류 하루 3회 급이 실험 일정, 한국수산과학회지 2019, doi:10.5657/kfas.2019.0468). v19까지는 08·12·17시(작업 가정).
DEF=dict(base=("09:00","13:00","17:00"),shift_h=2,gap_h=3,win=("06:00","19:00"),freeze_h=1.5,theta_f=25.0,q_feed=0.7,
         kappa=0.25,g_min=2,eps=0.5,model="LR",
         theta_r=25.0,delta=1.0,max_run_min=60,rest_min=60,post_feed_h=4,rapid_T=2.0,rapid_S=1.0,rapid_DO=1.0,
         q_plan_T=0.95,q_plan_DO=0.05,do_model="P")
# ---------- 예측 접근 (결정 시각 o 기준 '정보 벡터') ----------
_cache={}
def info_vec(var,o,q,oracle,model="LR"):
    """길이 NG+60 벡터. 인덱스<=o: 실측, o+1..o+48: 시각 o의 분위수 예측, 그 밖: NaN. oracle이면 전부 실측."""
    key=(var,o,q,oracle,model)
    if key in _cache: return _cache[key]
    src=TT if var=="T" else DD
    v=np.full(NG+60,np.nan)
    if oracle: v[:NG]=src
    else:
        oi=gpos[o]; v[:oi+1]=src[:oi+1]; k=ORIG.get(o)
        if k is not None:
            name=("Q_T_"+model) if var=="T" else ("Q_DO_"+model)
            v[oi+1:oi+49]=Zc[name][k,:,qi(q)]
    if len(_cache)>4000: _cache.clear()
    _cache[key]=v; return v
def T_quant(o,targets,q,oracle): return info_vec("T",o,q,oracle)[np.asarray(targets)]
def DO_quant(o,targets,q,oracle): return info_vec("DO",o,q,oracle)[np.asarray(targets)]
def path_bounds(t,oracle,model="LR",do_model="P"):
    """제어기용 2시간 경로 경계: 수온 상한 = 점예측 + c_T, DO 하한 = 점예측 − c_DO (과거 14일 경험적 경로 잔차 보정)."""
    ti=gpos[t]; tg=np.arange(ti+1,ti+5)
    if oracle: return TT[tg],DD[tg]
    k=ORIG.get(t)
    if k is None: return None,None
    return Zp["T_"+model][k,:4]+Zc["C_T_"+model][k], Zp["DO_"+do_model][k,:4]-Zc["C_DO_"+do_model][k]
# ---------- 환수 제어기 ----------
def static_reasons(t,P,oracle):
    """급이와 무관한 조건(C1,C2,C6,C7,C8,C9). 반환 이유 목록."""
    ti=gpos[t]; r=[]
    if not (np.isfinite(TT[ti]) and np.isfinite(DD[ti]) and np.isfinite(SS[ti])): return ["qc"]
    if TT[ti]>=P["theta_r"]: r.append("now_hot")
    tp=ti-2
    if not all(np.isfinite(x[tp]) for x in (TT,SS,DD)): r.append("rapid_unknown")
    elif abs(TT[ti]-TT[tp])>=P["rapid_T"] or abs(SS[ti]-SS[tp])>=P["rapid_S"] or abs(DD[ti]-DD[tp])>=P["rapid_DO"]: r.append("rapid")
    up,lo=path_bounds(t,oracle,P.get("model","LR"),P.get("do_model","P"))
    if up is None or np.isnan(up).any() or np.isnan(lo).any(): r.append("no_fcst")
    else:
        if up.max()>=P["theta_r"]: r.append("fcst_hot")
        if lo.min()<6.0+P["delta"]: r.append("fcst_lowDO")
    return r
def post_feed_block(ti,meals_idx,P):
    hb=int(P["post_feed_h"]*2)
    return any((s==ti) or (s<ti+1<=s+hb) for s in meals_idx)
def step_state(ok,run,rest,P):
    m=P["max_run_min"]//30; rho=P["rest_min"]//30
    can= (ok and run<m) if run>0 else (ok and rest>=rho)
    return (can,run+1,0) if can else (can,0,rest+1)
# ---------- 급이 계획 ----------
def slots(day,P):
    w0=gpos[day+pd.Timedelta(P["win"][0]+":00")]; w1=gpos[day+pd.Timedelta(P["win"][1]+":00")]
    base=[gpos[day+pd.Timedelta(b+":00")] for b in P["base"]]; sh=int(P["shift_h"]*2)
    return base,[list(range(max(b-sh,w0),min(b+sh,w1)+1)) for b in base]
def risk_by_slot(o,cand_slots,P,oracle):
    """r(s) = Σ_{j=1..6} max(0, T_q(s+j) − θ_f)·0.5."""
    v=info_vec("T",o,P["q_feed"],oracle,P.get("model","LR"))
    allc=np.array(sorted(set(x for c in cand_slots for x in c)),int)
    W=v[allc[:,None]+np.arange(1,7)[None,:]]
    rr=np.where(np.isnan(W).any(1),np.nan,np.maximum(W-P["theta_f"],0).sum(1)*0.5)
    return dict(zip(allc.tolist(),rr.tolist()))
def pred_eligibility(o,day,P,oracle):
    """계획용: 그날 남은 각 구간 (t,t+30]의 예측 감량 가능(급이 보호 제외) — C1,C2,C8의 예측판(q0.95/q0.05)."""
    oi=gpos[o]; end=gpos[day+pd.Timedelta("24h")]-1; ts=np.arange(oi,end+1)
    vT=info_vec("T",o,P["q_plan_T"],oracle,P.get("model","LR")); vD=info_vec("DO",o,P["q_plan_DO"],oracle,P.get("do_model","P"))
    idx=ts[:,None]+np.arange(1,5)[None,:]
    UT=vT[idx]; LD=vD[idx]; now=vT[ts]
    e=(~np.isnan(UT).any(1))&(~np.isnan(LD).any(1))&np.isfinite(now)
    with np.errstate(invalid="ignore"):
        e&=(np.nanmax(np.where(np.isnan(UT),-np.inf,UT),1)<P["theta_r"])&(np.nanmin(np.where(np.isnan(LD),np.inf,LD),1)>=6.0+P["delta"])&(now<P["theta_r"])
    return ts,e
def simulate_allow(ts,e,plans,run0,rest0,P):
    """후보 급이계획 배열(plans: n×3 G인덱스)마다 남은 구간의 예측 허용 수를 실제 제어기와 같은 상태전이로 계산(벡터화)."""
    n=len(plans); hb=int(P["post_feed_h"]*2); m=P["max_run_min"]//30; rho=P["rest_min"]//30
    run=np.full(n,run0); rest=np.full(n,rest0); cnt=np.zeros(n,int)
    for j,ti in enumerate(ts):
        blk=((plans==ti)|((plans<ti+1)&(ti+1<=plans+hb))).any(1)
        ok=e[j]&~blk
        can=np.where(run>0,ok&(run<m),ok&(rest>=rho))
        cnt+=can; run=np.where(can,run+1,0); rest=np.where(can,0,rest+1)
    return cnt
def best_plan(o,day,fixed,P,mode,oracle,state):
    base,cs=slots(day,P); oi=gpos[o]; lo=oi+int(P["freeze_h"]*2)
    k0=len(fixed); cand=[ [s for s in cs[k] if s>=lo] for k in range(k0,3)]  # v19: 정확히 F시간 전 공지도 허용(06:00 포함)
    if any(len(c)==0 for c in cand): return None
    r=risk_by_slot(o,cand,P,oracle)
    combos=np.array(list(itertools.product(*cand)),int).reshape(-1,3-k0)
    full=np.hstack([np.tile(np.array(fixed,int),(len(combos),1)),combos]) if k0 else combos
    g=int(P["gap_h"]*2); ok=(np.diff(full,axis=1)>=g).all(1)
    rk=np.array([sum(r[s] for s in row) for row in combos]); ok&=~np.isnan(rk)
    if not ok.any(): return None
    full,rk,combos=full[ok],rk[ok],combos[ok]
    shift=np.abs(combos-np.array(base[k0:])[None,:]).sum(1)
    res=dict(plans=full,risk=rk,shift=shift)
    if mode=="joint":
        sel=rk<=rk.min()+P["eps"]+1e-9
        ts,e=pred_eligibility(o,day,P,oracle)
        al=np.full(len(full),-1); al[sel]=simulate_allow(ts,e,full[sel],state[0],state[1],P)
        res["allow"]=al; res["ts"]=ts; res["e"]=e
    return res
def choose(res,mode):
    if mode=="feed": i=np.lexsort((res["shift"],np.round(res["risk"],6)))[0]
    else:
        a=res["allow"]; i=np.lexsort((res["shift"],np.round(res["risk"],6),-a))[0]
    return i
def eval_plan(res,plan,mode,P,o,day,state,oracle):
    """현재 계획을 같은 기준으로 평가(위험, 허용 수)."""
    pl=np.array(plan,int)
    k=[j for j in range(len(res["plans"])) if (res["plans"][j]==pl).all()]
    if k: j=k[0]; return res["risk"][j],(res["allow"][j] if mode=="joint" else 0)
    return np.inf,-1
# ---------- 하루 실행 ----------
DIAG=[]  # P3 정렬 진단: 일일계획 시점의 예측 허용 구간 수
DIAG_FAIL=[]  # 일일계획을 만들지 못한 날과 이유
def run_day(day,P,feed_mode,flow_on,oracle,state):
    """feed_mode: fixed/feed/joint. state=(run,rest) 전날 이어받음. 반환: 끼니, 흐름표, 변경 기록, 새 state."""
    base,_=slots(day,P); plan=list(base); changes=0; changed_meals=0
    # 일일계획 시각 = 급이창 시작 − 확정구간 → 모든 끼니가 최소 freeze_h 전에 공지됨(v18: 확정구간 6h에서도 계획 가능)
    tday=(day+pd.Timedelta(P["win"][0]+":00")-pd.Timedelta(hours=P["freeze_h"])).floor("30min")
    t0=day; flow=[]; run,rest=state
    for ti in range(gpos[t0],gpos[t0+pd.Timedelta("24h")]):
        t=G[ti]
        if feed_mode!="fixed" and t==tday and not (oracle or t in ORIG): DIAG_FAIL.append(dict(day=day,oracle=oracle,mode=feed_mode,reason="no_forecast_origin"))
        if feed_mode!="fixed" and t>tday and not P.get("replan",True): pass  # 진단용: 일일계획 고정(재계획 없음)
        elif feed_mode!="fixed" and tday<=t<=day+pd.Timedelta("19:00:00") and (oracle or t in ORIG):
            executed=[s for s in plan if s<=ti]; frozen=[s for s in plan if ti<s<=ti+int(P["freeze_h"]*2)]
            fixed=executed+frozen
            if len(fixed)<3 and fixed==plan[:len(fixed)]:
                res=best_plan(t,day,fixed,P,feed_mode,oracle,(run,rest))
                if res is None and t==tday: DIAG_FAIL.append(dict(day=day,oracle=oracle,mode=feed_mode,reason="no_valid_plan(위험 예측 결측·보정값 없음)"))
                if res is not None:
                    i=choose(res,feed_mode); new=list(res["plans"][i])
                    if t==tday and feed_mode=="joint":
                        DIAG.append(dict(day=day,oracle=oracle,pred_allow_dayplan=int(res["allow"][i]),plan_day="|".join(str(G[x])[11:16] for x in new)))
                    if new!=plan:
                        if t==tday: plan=new
                        else:
                            rc,ac=eval_plan(res,plan,feed_mode,P,t,day,(run,rest),oracle)
                            better_risk=rc-res["risk"][i]>=P["kappa"]
                            better_allow=feed_mode=="joint" and (res["risk"][i]<=rc+1e-9) and (res["allow"][i]-ac>=P["g_min"])
                            if not np.isfinite(rc) or better_risk or better_allow:
                                changed_meals+=sum(a!=b for a,b in zip(plan,new)); changes+=1; plan=new
        if flow_on:
            r=static_reasons(t,P,oracle)
            if post_feed_block(ti,plan,P): r.append("post_feed")
            can,run,rest=step_state(len(r)==0,run,rest,P)
            flow.append((t,can,"|".join(r),TT[ti+1],DD[ti+1],np.nanmax(TT[ti+1:ti+5]) if np.isfinite(TT[ti+1:ti+5]).any() else np.nan,np.nanmin(DD[ti+1:ti+5]) if np.isfinite(DD[ti+1:ti+5]).any() else np.nan))
    return plan,flow,changes,changed_meals,(run,rest)
def meal_rows(day,plan,base):
    rows=[]
    for s,b in zip(plan,base):
        tv=TT[s+1:s+7]
        rows.append(dict(day=day,t=G[s],shift_h=(s-b)/2,T_first30_after=tv[0],T3max=np.nanmax(tv) if np.isfinite(tv).any() else np.nan,
                         DH25=np.nansum(np.maximum(tv-25,0))*0.5,DH27=np.nansum(np.maximum(tv-27,0))*0.5,DH28=np.nansum(np.maximum(tv-28,0))*0.5,
                         h28=np.nansum(tv>=28)*0.5,valid=bool(np.isfinite(tv).all()),DOenv_min3h=np.nanmin(DD[s+1:s+7]) if np.isfinite(DD[s+1:s+7]).any() else np.nan))
    return rows
def run_policy(P,feed_mode,flow_on,oracle,days):
    meals=[];flows=[];daily=[];state=(0,10**6)
    for d in days:
        base,_=slots(d,P)
        plan,flow,ch,cm,state=run_day(d,P,feed_mode,flow_on,oracle,state)
        meals+=meal_rows(d,plan,base); flows+=flow; daily.append(dict(day=d,replans_changed=ch,meals_changed=cm))
    M=pd.DataFrame(meals); F=pd.DataFrame(flows,columns=["t","allow","reasons","T_next","DO_next","T_path_max","DO_path_min"]) if flow_on else None
    return M,F,pd.DataFrame(daily)

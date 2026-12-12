"""v20 문서용 표를 결과 CSV에서 직접 생성 (손으로 옮겨 적는 오류 방지). 출력: ../v20_tables.md
v19 비교값은 ../../v19/results 가 있으면 읽고, 없으면 생략."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, numpy as np, pandas as pd
R="../results/"; L=[]
def T(df): L.append(df.to_markdown(index=False)); L.append("")
def H(x): L.append(x); L.append("")
f1=lambda x:f"{x:.1f}"; pct=lambda x:f"{x:.1f}%"
# ---------- A ----------
F=pd.read_csv(R+"main_feed.csv"); bs=pd.read_csv(R+"main_feed_bootstrap.csv")
H("### 표 A [백테스트] 급이 후 3시간 고수온 노출 (7/1~10/4, 공통 유효끼니)")
a=F[F.period=="hot_all"].set_index("policy")
rows=[]
for p,lab in [("P0","P0 가정 기준일정"),("P1","P1 예측 기반"),("P3","P3 통합"),("OracleF","OracleF (상한)")]:
    r=a.loc[p]; red=lambda c:"" if p=="P0" else f" (−{r[c+'_red_pct']:.1f}%)"
    rows.append({"정책":lab,"끼니":int(r.meals),"25℃ 초과 (℃·h)":f1(r.DH25)+red("DH25"),"27℃ 초과":f1(r.DH27)+red("DH27"),"28℃ 초과":f1(r.DH28)+red("DH28"),
                 "3h 최고≥27℃ 끼니":int(r.meals_T3max_ge27),"≥28℃ 끼니":int(r.meals_T3max_ge28),"평균 이동(h)":f"{r.mean_abs_shift_h:.2f}",
                 "변경 횟수/변경 끼니":"—" if p.startswith("Oracle") else f"{int(r.replans_changed)} / {int(r.meals_changed)}","하루 변경":"—" if p.startswith("Oracle") else f"{r.replans_per_day:.2f}"})
T(pd.DataFrame(rows))
b=bs.set_index(["policy","metric"])
H("주 단위 군집 재표집(14주, 5000회) 95% 구간: "+", ".join(f"P1 {m[2:]}℃ {b.loc[('P1',m),'lo']:.1f}~{b.loc[('P1',m),'hi']:.1f}% (≤0 비율 {100*b.loc[('P1',m),'p_le0']:.1f}%)" for m in ["DH25","DH27","DH28"]))
H(f"P1/Oracle(27℃) = {a.loc['P1','DH27_red_pct']/a.loc['OracleF','DH27_red_pct']*100:.0f}%")
# ---------- B ----------
S=pd.read_csv(R+"SENS2_stab.csv")
H("### 표 B 확정구간 F × 최소개선 κ (셀 = P1 27℃ 감소율 · 하루 변경, [개발/확인 감소율])")
rows=[]
for f in [1.5,3.0,6.0]:
    r={"F \\ κ":f"{f:g}h"}
    for k in [0.0,0.25,0.5,1.0,2.0]:
        x=S[(S.freeze_h==f)&(S.kappa==k)].iloc[0]; r[f"{k:g}"]=f"{x.all_P1_DH27red:.1f}% · {x.all_P1_replans_per_day:.2f} [{x.dev_P1_DH27red:.1f}/{x.conf_P1_DH27red:.1f}]"
    rows.append(r)
T(pd.DataFrame(rows))
H("P3 하루 변경(F=1.5): "+", ".join(f"κ{k:g} {S[(S.freeze_h==1.5)&(S.kappa==k)].all_P3_replans_per_day.iloc[0]:.2f}" for k in [0.0,0.25,0.5,1.0,2.0]))
# ---------- C-1 ----------
H("### 표 C-1 개발/확인")
rows=[]
for per,lab in [("dev","개발 7/1~8/16"),("confirm","확인 8/17~10/4")]:
    g=F[F.period==per].set_index("policy")
    rows.append({"기간":lab,"끼니":int(g.loc["P0","meals"]),"P0 27℃":f1(g.loc["P0","DH27"]),"P1 감소율 25/27/28℃":f"{g.loc['P1','DH25_red_pct']:.1f} / {g.loc['P1','DH27_red_pct']:.1f} / {g.loc['P1','DH28_red_pct']:.1f}%",
                 "Oracle 27℃":pct(g.loc["OracleF","DH27_red_pct"]),"P1 변경":int(g.loc["P1","replans_changed"])})
T(pd.DataFrame(rows))
# ---------- C-2 ----------
Lw=pd.read_csv(R+"SENS2_lohwo.csv"); G=pd.read_csv(R+"SENS2_lohwo_grid.csv")
H("### 표 C-2 LOHWO")
x=Lw[(Lw.P0_DH27>0)]
rows=[{"남긴 주":w.held_week if w.held_week=="TOTAL" else w.held_week[5:10].replace("-","/")+"~"+w.held_week[16:21].replace("-","/"),"P0 27℃":f1(w.P0_DH27),
       "고른 설정":w.chosen,"남긴 주 감소율(고른 설정)":pct(w.chosen_red_pct),"기본 설정":pct(w.default_red_pct),
       "그 주 뺀 나머지 기본":"" if pd.isna(w.default_red_drop_this_week) else pct(w.default_red_drop_this_week)} for _,w in x.iterrows()]
T(pd.DataFrame(rows))
H(f"격자 18개 전체기간 감소율 범위: {G.red_all.min():.1f}~{G.red_all.max():.1f}%")
# ---------- C-3 ----------
Fs=pd.read_csv(R+"SENS2_feed.csv")
H("### 표 C-3 모형·분위수·기준·기준일정 (27℃)")
rows=[{"설정":r.label,"P0 27℃":f1(r.all_P0_DH27),"P1":pct(r.all_P1_DH27red),"개발":pct(r.dev_P1_DH27red),"확인":pct(r.conf_P1_DH27red),"Oracle":pct(r.all_OracleF_DH27red),
       "하루 변경":f"{r.all_P1_replans_per_day:.2f}","P2/P1F/P3 허용(7/1~)":f"{r.jul_oct_P2_allow_h:.1f}/{r.jul_oct_P1F_allow_h:.1f}/{r.jul_oct_P3_allow_h:.1f}"} for _,r in Fs.iterrows()]
T(pd.DataFrame(rows))
# ---------- D ----------
D=pd.read_csv(R+"D_p3_alignment_summary.csv"); MD=pd.read_csv(R+"D_p3_alignment_missing_days.csv"); cmp=pd.read_csv(R+"D_p3_vs_p1f_meals.csv").iloc[0]
H("### 표 D P3 정렬")
rows=[{"진단":r["진단"],"정책":"OracleJ" if r.oracle else "P3","범위":r["범위"],"일수":f"{int(r.계획일수)}/{int(r.전체일수)}","예측 합계(h)":f1(r.pred_sum_h),"실제 합계(h)":f1(r.real_sum_h),
       "평균 차이(구간)":f"{r.mean_err_intervals:+.3f}","MAE(구간)":f"{r.mae_intervals:.3f}","±1구간 이내":pct(100*r.within_1),"상관":f"{r['corr']:.3f}","재계획 변경 있던 날":int(r.days_with_replan_change)} for _,r in D.iterrows()]
T(pd.DataFrame(rows))
if len(MD): H("일일계획을 못 만든 날: "+"; ".join(f"{k[0]}/{'Oracle' if k[1] else 'P3'}/{k[2]}: {v}일" for k,v in MD.groupby(["진단","oracle","reason"]).size().items()))
H(f"P3 vs P1F 끼니: {int(cmp.meals)}개 중 {int(cmp.meals_diff_all)}개 다름({int(cmp.days_diff)}일)")
# ---------- E ----------
Fl=pd.read_csv(R+"main_flow.csv"); E=pd.read_csv(R+"S2_energy_scenario.csv"); EV=pd.read_csv(R+"S2_path_violation_events.csv"); DC=pd.read_csv(R+"S2_flow_dev_confirm.csv")
H("### 표 E-1 환수")
rows=[]
for p in ["P2","P1F","P3","OracleJ"]:
    a6=Fl[(Fl.policy==p)&(Fl.period=="6/8~10/4")].iloc[0]; a7=Fl[(Fl.policy==p)&(Fl.period=="7/1~10/4")].iloc[0]
    e=E[(E.policy==p)&(E.period=="6/8~10/4")].reduction_pct; ev=EV[EV.policy==p].set_index("kind")
    rows.append({"정책":p,"6/8~10/4 허용":f"{a6.allow_h:.1f}h","비율":pct(a6.allow_pct),"7/1~10/4 허용":f"{a7.allow_h:.1f}h",
                 "구간 위반(≥25/DO<6/DO<7)":f"{a6.viol_int_T_h:g} / {a6.viol_int_DO6_h:g} / {a6.viol_int_DOd_h:g}",
                 "경로 ≥25℃ 결정/사건":f"{int(ev.loc['T>=25','decisions'])} / {int(ev.loc['T>=25','events'])}","경로 DO<7 결정/사건":f"{int(ev.loc['DO<7','decisions'])} / {int(ev.loc['DO<7','events'])}",
                 "경로 DO<6":int(ev.loc['DO<6','decisions']),"허용 결정 수":int(ev.loc['T>=25','allowed_decisions']),"이론 상대전력 감소":f"{e.min():.1f}~{e.max():.1f}%"})
T(pd.DataFrame(rows))
H("개발/확인 허용 비율: "+", ".join(f"{r.policy} {r.period} {r.allow_pct:.1f}%" for _,r in DC.iterrows()))
B2=pd.read_csv(R+"S2_flow_diff_bootstrap.csv")
H("### 표 E-2 차이(주 단위 군집 재표집)")
T(B2.rename(columns={"period":"기간","compare":"비교","weeks":"주","diff_h":"차이(h)","lo":"하한","hi":"상한","weeks_pos":"증가 주","weeks_neg":"감소 주"}))
P3s=pd.read_csv(R+"SENS2_p3.csv"); Al=pd.read_csv(R+"SENS2_alpha0.025.csv")
H("### 표 E-3 환수 규칙 민감도 (6/8~10/4)")
allp=pd.concat([P3s,Al])
rows=[{"설정":r.label,"P1 27℃":pct(r.all_P1_DH27red),"P2":f1(r.jun_oct_P2_allow_h),"P1F":f1(r.jun_oct_P1F_allow_h),"P3":f1(r.jun_oct_P3_allow_h),
       "P3−P2":f"{r.jun_oct_P3_allow_h-r.jun_oct_P2_allow_h:+.1f}","P3−P1F":f"{r.jun_oct_P3_allow_h-r.jun_oct_P1F_allow_h:+.1f}",
       "P3 경로(≥θr/DO<7/DO<6)":f"{int(r.P3_viol_path_T_n)}/{int(r.P3_viol_path_DOd_n)}/{int(r.P3_viol_path_DO6_n)}","P3 구간 수온위반(h)":f"{r.P3_viol_int_T_h:g}"} for _,r in allp.iterrows()]
T(pd.DataFrame(rows))
d1=allp.jun_oct_P3_allow_h-allp.jun_oct_P1F_allow_h; d2=allp.jun_oct_P3_allow_h-allp.jun_oct_P2_allow_h
H(f"P3−P1F: {len(allp)}개 설정 중 양수 {int((d1>0).sum())}, 범위 {d1.min():+.1f}~{d1.max():+.1f} / P3−P2: 양수 {int((d2>0).sum())}, 음수 {int((d2<0).sum())}, 0 {int((d2==0).sum())}, 범위 {d2.min():+.1f}~{d2.max():+.1f}")
# ---------- F ----------
C=pd.read_csv(R+"C1_coverage.csv")
H("### 표 F 경로 포함률")
T(C[["기간","방법","n","T경로","DO경로","동시경로","주수","주별_최저","주별_중앙값","주_090미만","최저주","T상한_평균여유","DO하한_평균여유"]].round(3))
CW=pd.read_csv(R+"C1_coverage_weekly.csv")
w=CW[(CW["기간"]=="7/1~10/5")&(CW["방법"]=="경험적 경로 잔차 보정 α=0.05 (기본)")]
H("기본 설정 주별(7/1~10/5): "+", ".join(f"{r['주'][5:]} {r['동시경로']:.3f}(T {r['T경로']:.2f}, DO {r['DO경로']:.2f})" for _,r in w.iterrows()))
# ---------- G ----------
A=pd.read_csv(R+"C2_accuracy.csv"); H("### 표 G 정확도"); T(A)
# ---------- v19 비교 ----------
v18="../../v19/results/"
if os.path.exists(v18+"main_feed.csv"):
    f8=pd.read_csv(v18+"main_feed.csv"); l8=pd.read_csv(v18+"main_flow.csv"); s8=pd.read_csv(v18+"SENS2_stab.csv")
    def g(Fx,p,per,c): return Fx[(Fx.policy==p)&(Fx.period==per)][c].iloc[0]
    rows=[]
    for lab,fn in [("P1 27℃ 감소율 (7/1~10/4)",lambda Fx,Lx,Sx:g(Fx,"P1","hot_all","DH27_red_pct")),("P1 25℃ 감소율",lambda Fx,Lx,Sx:g(Fx,"P1","hot_all","DH25_red_pct")),
                   ("P1 28℃ 감소율",lambda Fx,Lx,Sx:g(Fx,"P1","hot_all","DH28_red_pct")),("Oracle 27℃",lambda Fx,Lx,Sx:g(Fx,"OracleF","hot_all","DH27_red_pct")),
                   ("개발 P1 27℃",lambda Fx,Lx,Sx:g(Fx,"P1","dev","DH27_red_pct")),("확인 P1 27℃",lambda Fx,Lx,Sx:g(Fx,"P1","confirm","DH27_red_pct")),
                   ("P1 변경(96일)",lambda Fx,Lx,Sx:g(Fx,"P1","hot_all","replans_changed")),("P3 변경(96일)",lambda Fx,Lx,Sx:g(Fx,"P3","hot_all","replans_changed")),
                   ("P2 허용 h (6/8~)",lambda Fx,Lx,Sx:Lx[(Lx.policy=="P2")&(Lx.period=="6/8~10/4")].allow_h.iloc[0]),
                   ("P1F 허용 h",lambda Fx,Lx,Sx:Lx[(Lx.policy=="P1F")&(Lx.period=="6/8~10/4")].allow_h.iloc[0]),
                   ("P3 허용 h",lambda Fx,Lx,Sx:Lx[(Lx.policy=="P3")&(Lx.period=="6/8~10/4")].allow_h.iloc[0]),
                   ("F=3h κ0.25 P1 27℃",lambda Fx,Lx,Sx:Sx[(Sx.freeze_h==3.0)&(Sx.kappa==0.25)].all_P1_DH27red.iloc[0]),
                   ("F=6h κ0.25 P1 27℃",lambda Fx,Lx,Sx:Sx[(Sx.freeze_h==6.0)&(Sx.kappa==0.25)].all_P1_DH27red.iloc[0])]:
        a8=fn(f8,l8,s8); a9=fn(F,Fl,S); rows.append({"지표":lab,"v19 (기준 08·12·17)":f"{a8:.2f}","v20 (기준 09·13·17)":f"{a9:.2f}","차이":f"{a9-a8:+.2f}"})
    H("### v19 → v20 수치 변화"); T(pd.DataFrame(rows))
open("../v20_tables.md","w",encoding="utf-8").write("\n".join(L)); print("written",len(L))

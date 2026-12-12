"""v20 전체 재현 (Windows·macOS·Linux 공통). 사용: v20/code 폴더에서  python run_all.py
필요: Python 3.9+, numpy, pandas, matplotlib. 한글 그림 폰트는 자동 탐색(없으면 V19_FONT=폰트경로).
끝나면 예상 산출물이 모두 '이번 실행에서 새로 생성'됐는지 검사하고, 빠지거나 오래된 파일이 있으면 실패로 끝난다."""
import os, sys, subprocess, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T0=time.time()
STEPS=[["f2_forecasts.py"],["calib.py"],["calib.py","0.025"],["calib.py","0.05","rank"],
       ["c0_check_v17.py"],["c1_coverage.py"],["c2_accuracy.py"],
       ["run2.py"],["sens2.py","stab"],["sens2.py","feed"],["sens2.py","p3"],["sens2.py","lohwo"],
       (["sens2.py","alpha"],{"SIM2_CALIB":"../results/F2_calibrated_a0.025.npz"}),
       ["diag_p3.py"],["stats2.py"],["t_invariants.py"],["t_leak.py"],["figs2.py"]]
EXPECTED=["C1_coverage.csv","C1_coverage_weekly.csv","C2_accuracy.csv","F2_calib_weeks.csv","F2_calib_weeks_a0.025.csv","F2_calib_weeks_rank.csv",
          "main_feed.csv","main_flow.csv","main_flow_reasons_pct.csv","main_feed_bootstrap.csv",
          "SENS2_stab.csv","SENS2_feed.csv","SENS2_p3.csv","SENS2_lohwo.csv","SENS2_lohwo_grid.csv","SENS2_alpha0.025.csv",
          "D_p3_alignment_daily.csv","D_p3_alignment_summary.csv","D_p3_alignment_missing_days.csv","D_p3_vs_p1f_meals.csv",
          "S2_flow_diff_bootstrap.csv","S2_v17_v20_flow_same_period.csv","S2_energy_scenario.csv","S2_flow_dev_confirm.csv",
          "S2_path_violation_cases.csv","S2_path_violation_events.csv","T_invariants.csv","T_leak.csv"]+\
         [f"R_{k}_{p}.csv" for p in ["P0","P1","P2","P1F","P3","OracleF","OracleJ"] for k in ["meals","daily"]]+\
         [f"R_flow_{p}.csv" for p in ["P2","P1F","P3","OracleJ"]]
FIGS=["fig1_examples.png","fig2_weekly_feed.png","fig3_flow.png","fig4_pareto.png","fig5_coverage.png"]
for st in STEPS:
    args,extra=(st if isinstance(st,tuple) else (st,{}))
    env=dict(os.environ,PYTHONIOENCODING="utf-8",**extra); t=time.time()
    print(f"[run] {' '.join(args)}",flush=True)
    r=subprocess.run([sys.executable,"-I"]+args,env=env)
    if r.returncode!=0: sys.exit(f"[실패] {' '.join(args)} (종료코드 {r.returncode})")
    print(f"      {time.time()-t:.0f}s",flush=True)
try:
    import tabulate  # noqa: 문서용 표(선택)
    subprocess.run([sys.executable,"-I","make_tables.py"],env=dict(os.environ,PYTHONIOENCODING="utf-8"),check=True); print("[run] make_tables.py (문서 표 ../v20_tables.md)")
except ImportError: print("[건너뜀] make_tables.py: tabulate 패키지 없음(문서 표만 영향, 결과 CSV와 무관)")
bad=[]
for f in [os.path.join("../results",x) for x in EXPECTED]+[os.path.join("../figures",x) for x in FIGS]:
    if not os.path.exists(f): bad.append(f+" (없음)")
    elif os.path.getmtime(f)<T0: bad.append(f+" (이번 실행에서 새로 생성되지 않음)")
if bad: sys.exit("[실패] 산출물 검사:\n  "+"\n  ".join(bad))
print(f"[완료] 산출물 {len(EXPECTED)}개 CSV + 그림 {len(FIGS)}개 모두 이번 실행에서 생성됨 ({time.time()-T0:.0f}s)")

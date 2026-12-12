"""TimesFM 보조 비교: (1) 7/1~10/5 정확도 h=0.5~24h, (2) 2시간 경로 포함률, (3) 환수 제어기(P2, 급이 후 6h)에서 수온 예측모형만 LR↔TFM 교체"""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
import sim2, run2
R = "../results/"
c = pd.read_csv("../../v15/data/clean_30min.csv", parse_dates=["ts_end"], index_col="ts_end")
Z = np.load(R + "F2_points.npz", allow_pickle=True); K = np.load(R + "F2_calibrated.npz", allow_pickle=True)
O = pd.to_datetime([str(o) for o in Z["origins"]]); sel = O >= pd.Timestamp("2026-07-01")
Y = np.stack([c.temp_C.reindex(O + pd.Timedelta(minutes=30 * h)).values for h in range(1, 49)], 1)
ok = sel[:, None] & np.isfinite(Y)
MS = {"지속예측": "P", "전일동시각": "S24", "선형회귀": "LR", "TimesFM": "TFM"}
for m in MS.values(): ok &= np.isfinite(Z[f"T_{m}"])
acc = []
for h in [1, 2, 4, 6, 12, 18, 24, 36, 48]:
    r = {"앞(h)": h / 2, "n": int(ok[:, h - 1].sum())}
    for lab, m in MS.items(): r[lab] = np.mean(np.abs(Z[f"T_{m}"][:, h - 1] - Y[:, h - 1])[ok[:, h - 1]])
    acc.append(r)
A = pd.DataFrame(acc); A.to_csv(R + "V21_TFM_accuracy.csv", index=False, float_format="%.3f")
print("== 정확도 MAE ℃ (7/1~10/5, 공통 원점)"); print(A.round(3).to_string(index=False))
# 포함률
YT = Y[:, :4]; cov = []
for m in ["LR", "TFM"]:
    UT = Z[f"T_{m}"][:, :4] + K[f"C_T_{m}"][:, None]; okc = sel & np.isfinite(YT).all(1) & np.isfinite(UT).all(1)
    b = (YT[okc] <= UT[okc]).all(1); W = pd.Series(b).groupby(pd.Series(O[okc]).dt.to_period("W-SUN").values).mean()
    cov.append(dict(model=m, n=int(okc.sum()), 경로포함률=b.mean(), 주별최저=W.min(), 평균여유_C=np.nanmean(K[f"C_T_{m}"][okc])))
C = pd.DataFrame(cov); C.to_csv(R + "V21_TFM_coverage.csv", index=False, float_format="%.3f")
print("\n== 2시간 수온 경로 포함률 (목표 95%)"); print(C.round(3).to_string(index=False))
# 환수 제어기
_orig = sim2.post_feed_block
sim2.post_feed_block = lambda ti, ms, P: _orig(ti, list(ms) + [s - 48 for s in ms], P)
rows = []
for m in ["LR", "TFM"]:
    P = dict(sim2.DEF); P["post_feed_h"] = 6; P["model"] = m; sim2._cache.clear()
    Rr = {"P2": sim2.run_policy(P, "fixed", True, False, run2.DAYS)}
    for lab, s, e in [("6/8~10/4", pd.Timestamp("2026-06-08"), pd.Timestamp("2026-10-04")), ("7/1~10/4", pd.Timestamp("2026-07-01"), pd.Timestamp("2026-10-04"))]:
        T = run2.flow_table(Rr, ["P2"], P, s, e).loc["P2"]
        rows.append(dict(model=m, period=lab, allow_h=T.allow_h, allow_pct=T.allow_pct, 경로위반_수온=int(T.viol_path_T_n), 경로위반_DO7=int(T.viol_path_DOd_n),
                         구간위반_수온_h=T.viol_int_T_h, 상대전력절감_r07=100 - T["relE_r0.7_n1"]))
F = pd.DataFrame(rows); F.to_csv(R + "V21_TFM_flow.csv", index=False, float_format="%.2f")
print("\n== 환수 제어기 P2 (급이 시각 고정, 급이 후 6h 금지)"); print(F.round(2).to_string(index=False))

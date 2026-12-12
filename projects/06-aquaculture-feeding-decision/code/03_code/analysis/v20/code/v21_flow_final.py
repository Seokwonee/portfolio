"""환수 감축 허가 최종 표: 예측모형(LR·TFM)·완전예측 × 급이 후 감축 금지 시간(4·6·9·12h), 6/8~10/4 · 7/1~10/4"""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, pandas as pd
sys.path.insert(0, ".")
import sim2, run2
_orig = sim2.post_feed_block
sim2.post_feed_block = lambda ti, ms, P: _orig(ti, list(ms) + [s - 48 for s in ms], P)
rows = []
for h in [4, 6, 9, 12]:
    for m in ["LR", "TFM"]:
        P = dict(sim2.DEF); P["post_feed_h"] = h; P["model"] = m; sim2._cache.clear()
        Rr = {"예측": sim2.run_policy(P, "fixed", True, False, run2.DAYS)}
        if m == "LR": Rr["완전예측"] = sim2.run_policy(P, "fixed", True, True, run2.DAYS)
        for lab, s, e in [("6/8~10/4", pd.Timestamp("2026-06-08"), pd.Timestamp("2026-10-04")), ("7/1~10/4", pd.Timestamp("2026-07-01"), pd.Timestamp("2026-10-04"))]:
            T = run2.flow_table(Rr, list(Rr), P, s, e)
            for n in T.index:
                r = T.loc[n]
                rows.append(dict(post_feed_h=h, period=lab, model=("완전예측" if n == "완전예측" else m), allow_h=r.allow_h, allow_pct=r.allow_pct,
                                 int_viol_T_h=r.viol_int_T_h, path_T_n=int(r.viol_path_T_n), path_DO7_n=int(r.viol_path_DOd_n), path_DO6_n=int(r.viol_path_DO6_n)))
        print("done", h, m, flush=True)
F = pd.DataFrame(rows); F.to_csv("../results/V21_flow_final.csv", index=False, float_format="%.2f")
print(F.round(2).to_string(index=False))

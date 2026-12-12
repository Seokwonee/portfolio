"""[v21 후보] 식후 산소 요구(SDA) 곡선 지표 + 현장 규칙 기준. 기존 v20 코드는 수정하지 않고 덮어쓰기(monkeypatch)로만 추가.
근거: Lee J (2015) Fish Aquat Sci 18(4):373-378, 광어 300±100 g, 25℃ 생사료(MP) 회귀식
  상승기(3·6h): OC = 102.35 + 47.48·pf, 감소기(9~48h): OC = 203.82 − 12.435·pf  (pf = 측정 순번 3h=1,6h=2,9h=3,12h=4,18h=5,24h=6,36h=7,48h=8)
  공복(48h) ≈ 104.3 mg O2/kg/h 를 빼서 '식후 추가 산소 요구' 곡선을 만듦 [문헌 유도]. 0~3h는 직선 상승 [가정].
지표: SDA27 = 0.5·Σ_j k(j)·max(0, T(s+j) − 27),  k는 정점=1로 정규화, j = 30분 칸 1..96(48h)  → '정점 환산 ℃·h'
  끼니가 여러 개면 곡선을 더함[가정] → 지표가 선형이라 끼니별 합과 같음.
민감도: 정점 6h(기본, 25℃ 측정) vs 4h(더 높은 수온에서 정점이 빨라질 가능성).
계획: 예측으로 앞 9h(18칸)만 사용(04:30 계획에서 19:00 끼니까지 24h 예측 안에 들어오는 최대 길이). 평가: 실측 48h 전체.
현장 규칙 기준: 끼니 시각의 현재 수온(직전 30분 평균) ≥ 27℃면 그 끼니 생략 [운영자 확인: 고수온 시 급이 안 함, 기준값 27℃는 가정]."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2, run2
OUT = "../results/"

# ---------- 커널 ----------
pts_t = np.array([0, 3, 6, 9, 12, 18, 24, 36, 48], float)
oc = np.array([np.nan, 102.35 + 47.48 * 1, 102.35 + 47.48 * 2] + [203.82 - 12.435 * p for p in range(3, 9)])
rest = 203.82 - 12.435 * 8
exc = np.r_[0.0, oc[1:] - rest]
def k6(t): return np.interp(t, pts_t, exc, right=0.0)
def k4(t):
    t = np.asarray(t, float)
    return np.where(t <= 4, k6(t * 1.5), k6(t + 2))
tj = np.arange(1, 97) * 0.5
KERN = {"k6": k6(tj) / k6(tj).max(), "k4": k4(tj) / k4(tj).max()}
J_PLAN = 18

# ---------- 계획 위험(덮어쓰기) ----------
_orig_risk = sim2.risk_by_slot
def risk_by_slot(o, cand_slots, P, oracle):
    kn = P.get("kern")
    if not kn: return _orig_risk(o, cand_slots, P, oracle)
    v = sim2.info_vec("T", o, P["q_feed"], oracle, P.get("model", "LR"))
    allc = np.array(sorted(set(x for c in cand_slots for x in c)), int)
    W = v[allc[:, None] + np.arange(1, J_PLAN + 1)[None, :]]
    w = KERN[kn][:J_PLAN]
    rr = np.where(np.isnan(W).any(1), np.nan, (np.maximum(W - P["theta_f"], 0) * w).sum(1) * 0.5)
    return dict(zip(allc.tolist(), rr.tolist()))
sim2.risk_by_slot = risk_by_slot

# ---------- 평가 지표(덮어쓰기) ----------
_orig_rows = sim2.meal_rows
TT = sim2.TT
def meal_rows(day, plan, base):
    rows = _orig_rows(day, plan, base)
    for r, s in zip(rows, plan):
        r["T_at_meal"] = TT[s]                       # 끼니 시각의 현재 수온(직전 30분 평균)
        tv = TT[s + 1:s + 97]
        fin = np.isfinite(tv)
        for kn, w in KERN.items():
            cov = w[fin].sum() / w.sum()
            for th in (25, 27):
                e = (w[fin] * np.maximum(tv[fin] - th, 0)).sum() * 0.5 / max(cov, 1e-9)
                r[f"SDA{th}_{kn}"] = e
            r[f"cov_{kn}"] = cov
    return rows
sim2.meal_rows = meal_rows

POL = {"P0": ("fixed", None, False), "P1_3h": ("feed", None, False), "P1_k6": ("feed", "k6", False),
       "P1_k4": ("feed", "k4", False), "Or_3h": ("feed", None, True), "Or_k6": ("feed", "k6", True),
       "Or_k4": ("feed", "k4", True)}
DAYS = run2.DAYS; HOT0 = run2.HOT0; END = pd.Timestamp("2026-10-04"); SPLIT = run2.SPLIT

def run():
    R = {}
    for n, (fm, kn, orc) in POL.items():
        P = dict(sim2.DEF); P["kern"] = kn; t = time.time()
        R[n] = sim2.run_policy(P, fm, False, orc, DAYS); print(f"  {n}: {time.time()-t:.0f}s", flush=True)
    return R

def keyed(R, n, s, e):
    M = R[n][0].copy(); M["k"] = M.groupby("day").cumcount(); M = M[(M.day >= s) & (M.day <= e)]
    return M.set_index(["day", "k"])

def table(R, s, e, metrics):
    K = {n: keyed(R, n, s, e) for n in R}
    common = None
    for n, M in K.items():
        v = M.index[M.valid & (M.cov_k6 >= 0.9) & (M.cov_k4 >= 0.9)]
        common = v if common is None else common.intersection(v)
    rows = []
    for n, M in K.items():
        M = M.loc[common]; r = dict(policy=n, meals=len(M))
        for m in metrics: r[m] = M[m].sum()
        rows.append(r)
    T = pd.DataFrame(rows).set_index("policy")
    for m in metrics: T[m + "_red"] = 100 * (1 - T[m] / T.loc["P0", m])
    return T, common, K

def skip_rule(K, common, n, metrics, thr=27.0):
    M = K[n].loc[common].copy(); sk = M.T_at_meal >= thr
    r = dict(policy=n + f"+skip{int(thr)}", meals=len(M), skipped=int(sk.sum()), skipped_pct=100 * sk.mean())
    for m in metrics: r[m] = M[m].where(~sk, 0).sum()
    return r

if __name__ == "__main__":
    t0 = time.time(); R = run()
    for n, (M, F, Dd) in R.items(): M.to_csv(f"{OUT}SDA_meals_{n}.csv", index=False)
    met = ["DH27", "SDA27_k6", "SDA27_k4", "SDA25_k6"]
    out = []
    for lab, s, e in [("7/1~10/4", HOT0, END), ("dev", HOT0, SPLIT - pd.Timedelta("1D")), ("confirm", SPLIT, END)]:
        T, common, K = table(R, s, e, met); T.insert(0, "period", lab); out.append(T)
        if lab == "7/1~10/4": COMMON, KK = common, K
    TAB = pd.concat(out); TAB.to_csv(f"{OUT}SDA_feed.csv", float_format="%.3f")
    # 현장 규칙
    SK = pd.DataFrame([skip_rule(KK, COMMON, n, met) for n in ["P0", "P1_3h", "P1_k6", "P1_k4"]]).set_index("policy")
    p0 = TAB[TAB.period == "7/1~10/4"].loc["P0"]
    for m in met: SK[m + "_red_vsP0"] = 100 * (1 - SK[m] / p0[m])
    SK.to_csv(f"{OUT}SDA_skiprule.csv", float_format="%.3f")
    # 주 단위 재표집 (run2.week_boot 재사용)
    Rb = {n: R[n] for n in R}
    bs = [run2.week_boot(Rb, COMMON, "P0", b, m) for b in ["P1_3h", "P1_k6", "P1_k4", "Or_k6"] for m in ["SDA27_k6", "SDA27_k4", "DH27"]]
    pd.DataFrame(bs).to_csv(f"{OUT}SDA_bootstrap.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(TAB.round(2).to_string()); print(SK.round(2).to_string()); print(pd.DataFrame(bs).round(2).to_string())
    print("kernel k6 (0.5h steps, first 24):", np.round(KERN["k6"][:24], 2))
    print(f"total {time.time()-t0:.0f}s")

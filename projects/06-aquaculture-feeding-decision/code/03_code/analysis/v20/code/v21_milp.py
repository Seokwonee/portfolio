"""v21 사후 최적해(MILP) 벤치마크 — 운영 규칙이 '진짜 최적해'를 얼마나 따라가는가
사용: python v21_milp.py            (입력: results/V21_meals.csv, v21_feed.py 실행 후)

실측 노출 e(식후 48h SDA 가중 27℃ 초과)를 모두 안다고 가정하고 scipy.optimize.milp(HiGHS)로 푼다.
  변수  z_i ∈ {0,1} 생략,  x_i 급이량,  y_ij ≥ 0  끼니 i의 생략분을 끼니 j에서 보충한 양
  min  Σ e_i x_i
  s.t. x_i = 1 − z_i + Σ_j y_ji ,  x_i ≤ (1+c)(1 − z_i)          (생략 또는 평소~만복)
       Σ_j y_ij ≤ z_i  (j는 i 이후 7일 이내 끼니)                   (7일 내 상환)
       Σ_{최근 7일} z ≤ Q                                           (주간 생략 한도)
       Σ x_i ≥ F·n                                                   (사료 예산)
  버전  A: 예산만 (보충 위치 자유, x ∈ {0}∪[1,1+c])      → 이론적 최선
        C: 예산 + 7일 내 상환                            → 교환곡선 비교용
        B: 예산 + 7일 내 상환 + 주간 한도 Q              → 운영 규칙과 같은 구조의 최선
비교: 같은 급이량(F = 규칙이 실제로 준 양)에서 규칙 감소율 / 최적해 감소율."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix

OUT = "../results/"
M = pd.read_csv(OUT + "V21_meals.csv", parse_dates=["day", "t"])
M = M.sort_values("t").reset_index(drop=True)
TH = 27.0
MODELS = [c[3:] for c in M.columns if c.startswith("예측_")]
SC = ["현장규칙"] + [f"예측_{m}" for m in MODELS] + ["완전예측"]
FLAG = {"현장규칙": M.T_now.values >= TH, "완전예측": M.완전예측.values > 0}
for m_ in MODELS: FLAG[f"예측_{m_}"] = M[f"예측_{m_}"].values > 0
MASK = {"7/1~10/4": np.ones(len(M), bool), "dev": (M.per == "dev").values, "confirm": (M.per == "confirm").values}
SCEN = {"S100": (0.0, 2), "S90": (1 / 9, 2), "S80": (0.25, 5)}
LIFE_D = 7


# ---------- v21_feed.py와 같은 운영 규칙 (재현 확인용) ----------
def rule_policy(Mx, s, cap, quota, life_d=LIFE_D):
    flag = pd.Series(FLAG[s][Mx.index.values], index=Mx.index); rank = Mx[s]
    x = pd.Series(1.0, index=Mx.index); skipped_days = []; debt = []
    for d, g in Mx.groupby("day", sort=True):
        ii = g.index.values; cand = [i for i in ii if flag[i]]
        if quota is not None:
            used = sum(1 for t in skipped_days if t > d - pd.Timedelta(days=7)); room = max(quota - used, 0)
            if s.startswith("예측_") or s == "완전예측": cand = sorted(cand, key=lambda i: -rank[i])
            cand = cand[:room]
        cand = set(cand); debt = [(t, a) for t, a in debt if t >= d]
        for i in ii:
            if i in cand:
                x[i] = 0.0; skipped_days.append(d)
                if cap > 0: debt.append((d + pd.Timedelta(days=life_d), 1.0))
            elif cap > 0 and debt and not flag[i]:
                up = 0.0
                while debt and up < cap - 1e-12:
                    t, a = debt[0]; p = min(a, cap - up); up += p; a -= p
                    if a <= 1e-12: debt.pop(0)
                    else: debt[0] = (t, a)
                x[i] = 1 + up
    return x.values


def ev(e, x):
    return 100 * x.sum() / len(x), 100 * (1 - (e * x).sum() / e.sum())


# ---------- MILP ----------
def solve(sub, cap, F, version, quota=None, life_d=LIFE_D):
    """sub: 끼니 DataFrame(시간순). F: 최소 급이량 비율(0~1). 반환 x, 감소율, 상태"""
    n = len(sub); e = sub.e.values; days = sub.day.values.astype("datetime64[D]")
    use_y = version in ("B", "C") and cap > 0
    pairs = []
    if use_y:
        for i in range(n):
            lim = days[i] + np.timedelta64(life_d, "D")
            for j in range(i + 1, n):
                if days[j] > lim: break
                pairs.append((i, j))
    P = len(pairs); nv = 2 * n + P
    iz, ix = np.arange(n), n + np.arange(n)
    c_obj = np.zeros(nv); c_obj[ix] = e
    rows, lo, hi = [], [], []
    A = lil_matrix((0, nv))
    cons = []

    def add(coefs, l, h):
        cons.append((coefs, l, h))

    # x_i ≤ (1+c)(1−z_i)  ->  x_i + (1+c) z_i ≤ 1+c
    for i in range(n): add({ix[i]: 1, iz[i]: 1 + cap}, -np.inf, 1 + cap)
    if use_y:
        inn = [[] for _ in range(n)]; outp = [[] for _ in range(n)]
        for p, (i, j) in enumerate(pairs): outp[i].append(2 * n + p); inn[j].append(2 * n + p)
        # x_i − (1 − z_i) − Σ y_in = 0 -> x_i + z_i − Σ y_in = 1
        for i in range(n):
            d = {ix[i]: 1, iz[i]: 1}; d.update({v: -1 for v in inn[i]}); add(d, 1, 1)
        # Σ y_out ≤ z_i
        for i in range(n):
            if outp[i]:
                d = {v: 1 for v in outp[i]}; d[iz[i]] = -1; add(d, -np.inf, 0)
    else:
        # x_i ≥ 1 − z_i
        for i in range(n): add({ix[i]: 1, iz[i]: 1}, 1, np.inf)
    if version == "B" and quota is not None:
        ud = np.unique(days)
        for d in ud:
            idx = np.where((days > d - np.timedelta64(7, "D")) & (days <= d))[0]
            add({iz[i]: 1 for i in idx}, -np.inf, quota)
    # 예산
    add({ix[i]: 1 for i in range(n)}, F * n - 1e-9, np.inf)
    A = lil_matrix((len(cons), nv)); L = np.empty(len(cons)); H = np.empty(len(cons))
    for r, (d, l, h) in enumerate(cons):
        for k, v in d.items(): A[r, k] = v
        L[r], H[r] = l, h
    integrality = np.zeros(nv); integrality[iz] = 1
    lb = np.zeros(nv); ub = np.full(nv, np.inf); ub[iz] = 1; ub[ix] = 1 + cap
    res = milp(c_obj, constraints=LinearConstraint(csr_matrix(A), L, H), integrality=integrality,
               bounds=Bounds(lb, ub), options={"time_limit": 120, "mip_rel_gap": 1e-6})
    if res.x is None: return None, np.nan, res.status
    x = res.x[ix]
    return x, 100 * (1 - (e * x).sum() / e.sum()), res.status


t0 = time.time()
rows = []
XR = {(scn, s): rule_policy(M, s, SCEN[scn][0], SCEN[scn][1]) for scn in SCEN for s in SC}
for scn, (cap, Q) in SCEN.items():
    for per, m in MASK.items():
        sub = M[m].copy()
        for s in SC:
            xr = XR[(scn, s)][m]
            f, r = ev(sub.e.values, xr)
            F = xr.sum() / len(xr)
            out = dict(scenario=scn, period=per, score=s, 급이량=f, 규칙_감소=r)
            for ver in ("A", "C", "B"):
                if ver == "C" and cap == 0: out[f"최적_{ver}"] = out.get("최적_A"); continue
                _, ro, st = solve(sub, cap, F, ver, Q)
                out[f"최적_{ver}"] = ro; out[f"st_{ver}"] = st
            rows.append(out)
            print(scn, per, s, f"급이 {f:.1f}% 규칙 {r:.1f}% | 최적 A {out['최적_A']:.1f} C {out['최적_C']:.1f} B {out['최적_B']:.1f}", f"({time.time()-t0:.0f}s)", flush=True)
R = pd.DataFrame(rows)
R["달성률_B"] = 100 * R.규칙_감소 / R.최적_B
R["달성률_A"] = 100 * R.규칙_감소 / R.최적_A
R.to_csv(OUT + "V21_milp_vs_rule.csv", index=False, float_format="%.2f")

# ---------- 솔버 ε-제약 교환곡선 (S90, 7일 상환 C; 주간 한도 없음 — 규칙 교환곡선과 같은 조건) ----------
fr = []
for scn in ("S90", "S80", "S100"):
    cap, Q = SCEN[scn]
    for per, m in MASK.items():
        sub = M[m].copy()
        for F in np.arange(100, 84.5, -0.5):
            for ver in (("A", "C") if cap > 0 else ("A",)):
                _, ro, st = solve(sub, cap, F / 100, ver)
                fr.append(dict(scenario=scn, period=per, version=ver, 급이량_최소=F, 최적_감소=ro))
    print("frontier", scn, f"({time.time()-t0:.0f}s)", flush=True)
FR = pd.DataFrame(fr); FR.to_csv(OUT + "V21_milp_frontier.csv", index=False, float_format="%.2f")
print(f"완료 {time.time()-t0:.0f}s")

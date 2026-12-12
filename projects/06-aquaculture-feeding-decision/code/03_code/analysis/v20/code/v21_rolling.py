"""v21 롤링 MILP — 매일 04:30에 예측만으로 솔버를 돌리면 문턱 규칙보다 나은가?
사용: python v21_rolling.py   (입력: results/V21_meals.csv, v21_milp.py와 같은 폴더)
매일 새벽: 오늘 3끼는 그날 예측 노출(score)을 알고, 이후 6일치 끼니의 노출은 '과거 평균'으로 가정한다.
7일 창 MILP(주 한도 Q, 7일 내 보충, 누적 급이량 하한 F)를 풀고 오늘 3끼 결정만 실행한다."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
OUT = "../results/"
M = pd.read_csv(OUT + "V21_meals.csv", parse_dates=["day", "t"]).sort_values("t").reset_index(drop=True)
DAYS = sorted(M.day.unique()); NH = 7
CAP, Q = 1 / 9, 2   # S90

def solve_day(sc_today, prior, qhist, debts, nfeed, nmeal, F, d_idx):
    """sc_today: 오늘 3끼 score. 미래 6일은 prior. qhist: 최근 6일 중 날짜별 생략 수 {offset:-6..-1: z}. debts: [(남은일수,양)]"""
    H = 3 * min(NH, len(DAYS) - d_idx); sc = np.r_[sc_today, np.full(H - 3, prior)]
    day_of = np.arange(H) // 3
    src = [("o", a, b) for a, b in debts]            # 과거 미상환
    pairs = []                                         # (src_id, j)
    for si, (_, a, b) in enumerate(src):
        for j in range(H):
            if day_of[j] <= a: pairs.append((si, j))   # a = 남은 일수(오늘=0)
    ns = len(src)
    for i in range(H):
        for j in range(i + 1, H):
            if day_of[j] <= day_of[i] + 7 and day_of[j] < NH: pairs.append((ns + i, j))
    P = len(pairs); nv = 2 * H + P; iz = np.arange(H); ix = H + np.arange(H)
    c = np.zeros(nv); c[ix] = sc
    A, L, U = [], [], []
    def add(d, l, u): A.append(d); L.append(l); U.append(u)
    inn = [[] for _ in range(H)]; outp = {}
    for p, (s_, j) in enumerate(pairs): inn[j].append(2 * H + p); outp.setdefault(s_, []).append(2 * H + p)
    for i in range(H):
        add({ix[i]: 1, iz[i]: 1 + CAP}, -np.inf, 1 + CAP)
        d = {ix[i]: 1, iz[i]: 1}; d.update({v: -1 for v in inn[i]}); add(d, 1, 1)
        if (ns + i) in outp:
            d = {v: 1 for v in outp[ns + i]}; d[iz[i]] = -1; add(d, -np.inf, 0)
    for si in range(ns):
        if si in outp: add({v: 1 for v in outp[si]}, -np.inf, src[si][2])
    for dd in range(min(NH, len(DAYS) - d_idx)):       # 주간 한도: 날짜 dd 기준 최근 7일(dd-6..dd)
        past = sum(qhist.get(o, 0) for o in range(dd - 6, 0))
        idx = [i for i in range(H) if 0 <= day_of[i] <= dd]
        add({iz[i]: 1 for i in idx}, -np.inf, Q - past)
    add({ix[i]: 1 for i in range(H)}, F * (nmeal + H) - nfeed - 1e-9, np.inf)
    Am = np.zeros((len(A), nv))
    for r, d in enumerate(A):
        for k, v in d.items(): Am[r, k] = v
    integ = np.zeros(nv); integ[iz] = 1
    ub = np.full(nv, np.inf); ub[iz] = 1; ub[ix] = 1 + CAP
    res = milp(c, constraints=LinearConstraint(csr_matrix(Am), L, U), integrality=integ, bounds=Bounds(np.zeros(nv), ub),
               options={"time_limit": 20, "mip_rel_gap": 1e-6})
    if res.x is None: return None, None, {}, res.status
    z = np.round(res.x[iz[:3]]); x = res.x[ix[:3]]
    ypay = {}
    for p, (s_, j) in enumerate(pairs):
        if j < 3 and res.x[2 * H + p] > 1e-9: ypay[s_] = ypay.get(s_, 0) + res.x[2 * H + p]
    return z, x, ypay, res.status

def run(score_col, F, prior_mode="last7"):
    x_all = np.ones(len(M)); skipped = {}; debts = []; nfeed = 0.0; nmeal = 0; past = []
    for di, d in enumerate(DAYS):
        idx = M.index[M.day == d].values
        sc_today = M.loc[idx, score_col].values
        if len(sc_today) < 3: sc_today = np.r_[sc_today, np.zeros(3 - len(sc_today))]
        prior = {"zero": 0.0, "exp": float(np.mean(past)) if past else 0.0, "last7": float(np.mean(past[-21:])) if past else 0.0, "half": 0.5 * (float(np.mean(past[-21:])) if past else 0.0)}[prior_mode]
        qhist = {o: skipped.get(di + o, 0) for o in range(-6, 0)}
        deb = [(max(a - 1, 0) if False else a, b) for a, b in debts]
        z, x, yp, st = solve_day(sc_today, prior, qhist, [(a, b) for a, b in debts], nfeed, nmeal, F, di)
        if z is None: z = np.zeros(3); x = np.ones(3); yp = {}
        for k, i in enumerate(idx):
            x_all[i] = x[k] if k < 3 else 1.0
        skipped[di] = int(z[:len(idx)].sum())
        # 부채 갱신
        newd = []
        for si, (a, b) in enumerate(debts):
            rem = b - yp.get(si, 0)
            if a - 1 >= 0 and rem > 1e-9: newd.append((a - 1, rem))
        for k in range(len(idx)):
            if z[k] > 0.5: newd.append((7 - 1, 1.0 - yp.get(len(debts) + k, 0)))
        debts = [(a, b) for a, b in newd if b > 1e-9]
        nfeed += x_all[idx].sum(); nmeal += len(idx); past += list(M.loc[idx, score_col].values)
    return x_all

def ev(e, x): return 100 * x.sum() / len(x), 100 * (1 - (e * x).sum() / e.sum())
if __name__ == "__main__":
    t0 = time.time(); rows = []
    ref = {"예측_LR": 0.963, "예측_TFM": 0.964, "완전예측": 0.967}
    for col, F in ref.items():
        for pm in ("zero", "exp", "last7", "half"):
            x = run(col, F, pm)
            for per, m in {"7/1~10/4": np.ones(len(M), bool), "dev": (M.per == "dev").values, "confirm": (M.per == "confirm").values}.items():
                f, r = ev(M.e.values[m], x[m]); rows.append(dict(score=col, F=F, prior=pm, period=per, 급이량=f, 롤링MILP_감소=r))
        print(col, f"{time.time()-t0:.0f}s", flush=True)
    R_ = pd.DataFrame(rows); R_.to_csv(OUT + "V21_rolling_milp.csv", index=False, float_format="%.2f")
    print(R_[R_.period == "7/1~10/4"].round(1).to_string())

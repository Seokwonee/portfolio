"""[v21 후보] 고수온기 급이량 배분 최적화 (급이 시각은 기준 09·13·17 고정, 끼니별 급이량 비율 x만 결정)
결정: x(d,k) ∈ {0, 0.5, 1, 1.5}  (1 = 평소 1끼 양)
위험계수: r̂(d,k) = 04:30 예측(LR, q) 기준 식후 9h SDA 가중 27℃ 초과  (run_sda 커널 k6)
평가: 실측 SDA27_k6(식후 48h) × x  [가정: 식후 산소 요구는 급이량에 비례]
정책
  P0        : 전부 1
  DAY100    : 하루 총량 3 유지, 하루 안에서 재배분 (정수계획, 4^3 전수열거)
  CUT(τ)    : 주간/기간 예산 제약의 라그랑주 완화 → r̂>τ 끼니 감량(0 또는 0.5)  (τ = 예산의 잠재가격)
  CUTCOMP(τ): CUT + 감량분을 이후 위험 낮은 끼니에 최대 +0.5씩 보충(7일 안에 못 갚으면 소멸)
  REACT     : 현장 규칙형. 끼니 시각 현재 수온 ≥ τT 이면 감량 (예측 안 씀)
τ는 dev(7/1~8/16)에서 예산을 맞추도록 정하고 confirm(8/17~10/4)에 그대로 적용."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_sda as R_, sim2, run2
OUT = "../results/"
Q = float(os.environ.get("OPT_Q", 0.7)); TH = 27.0
HOT0, SPLIT, END = R_.HOT0, R_.SPLIT, R_.END
w = R_.KERN["k6"][:R_.J_PLAN]

M = pd.read_csv(OUT + "SDA_meals_P0.csv", parse_dates=["day", "t"])
M = M[(M.day >= HOT0) & (M.day <= END) & M.valid & (M.cov_k6 >= 0.9)].copy()
def rhat(r, q, oracle=False):
    o = r.day + pd.Timedelta("04:30:00"); s = sim2.gpos[r.t]
    v = sim2.info_vec("T", o, q, oracle, "LR"); W = v[s + 1:s + 1 + R_.J_PLAN]
    return np.nan if np.isnan(W).any() else (np.maximum(W - TH, 0) * w).sum() * 0.5
M["r"] = [rhat(r, Q) for _, r in M.iterrows()]
M["r_or9"] = [rhat(r, Q, True) for _, r in M.iterrows()]
M = M[M.r.notna()].sort_values("t").reset_index(drop=True)
M["e"] = M.SDA27_k6; M["k"] = M.groupby("day").cumcount()
M["per"] = np.where(M.day < SPLIT, "dev", "confirm")
print(f"끼니 {len(M)} (dev {(M.per=='dev').sum()}, confirm {(M.per=='confirm').sum()}), q={Q}")

LV = np.array([0, .5, 1, 1.5])
import itertools
COMB = np.array([c for c in itertools.product(LV, repeat=3) if abs(sum(c) - 3) < 1e-9])
def day100(score):
    x = np.ones(len(M))
    for d, g in M.groupby("day"):
        if len(g) != 3: continue
        sc = score[g.index.values]
        cost = COMB @ sc + 1e-6 * np.abs(COMB - 1).sum(1)
        x[g.index] = COMB[np.argmin(cost)]
    return x
def cut(score, tau, lvl=0.0):
    return np.where(score > tau, lvl, 1.0)
def cutcomp(score, tau, lvl=0.0, maxup=0.5, life_d=7):
    x = np.ones(len(M)); debt = []   # [(만기일, 양)]
    for i in range(len(M)):
        d = M.day[i]; debt = [(t, a) for t, a in debt if t >= d]
        if score[i] > tau:
            x[i] = lvl; debt.append((d + pd.Timedelta(days=life_d), 1 - lvl))
        else:
            up = 0.0
            while debt and up < maxup - 1e-9:
                t, a = debt[0]; p = min(a, maxup - up); up += p
                debt[0] = (t, a - p)
                if debt[0][1] <= 1e-9: debt.pop(0)
            x[i] = 1 + up
    return x
def ev(x, mask):
    e = M.e.values[mask]; xx = x[mask]
    return dict(feed=100 * xx.sum() / mask.sum(), red=100 * (1 - (e * xx).sum() / e.sum()),
                n_cut=int((xx < 1).sum()), n_up=int((xx > 1).sum()))
masks = {"7/1~10/4": np.ones(len(M), bool), "dev": (M.per == "dev").values, "confirm": (M.per == "confirm").values}
rows = []
def add(name, x, extra=None):
    for lab, m in masks.items():
        r = dict(policy=name, period=lab, **ev(x, m)); r.update(extra or {}); rows.append(r)

S_fc, S_or9, S_post, S_re = M.r.values, M.r_or9.values, M.e.values, M.T_at_meal.values
add("P0", np.ones(len(M)))
add("DAY100_예측", day100(S_fc)); add("DAY100_완전예측9h", day100(S_or9)); add("DAY100_사후", day100(S_post))

def calib(score, target, f, **kw):
    """dev에서 급이량(%)이 target 이상이면서 가장 많이 줄이는 τ."""
    dm = masks["dev"]; cands = np.unique(np.r_[score[dm], score[dm].max() + 1])
    best = None
    for tau in cands:
        x = f(score, tau, **kw); fe = ev(x, dm)["feed"]
        if fe >= target - 1e-9 and (best is None or tau < best): best = tau
    return best
# 감량형(예산 b): 예측 vs 현장 규칙, 같은 예산으로 dev에서 τ 결정 → confirm 적용
for b in [95, 90, 85, 80]:
    for lvl in [0.0, 0.5]:
        for nm, sc in [("예측", S_fc), ("현장규칙", S_re), ("완전예측9h", S_or9)]:
            tau = calib(sc, b, cut, lvl=lvl)
            add(f"CUT{b}_{'생략' if lvl==0 else '반감'}_{nm}", cut(sc, tau, lvl), dict(tau=tau, budget=b))
# 감량+보충(목표 100%)
for nm, sc in [("예측", S_fc), ("현장규칙", S_re), ("완전예측9h", S_or9)]:
    for b in [99, 97]:
        tau = calib(sc, b, cutcomp)
        add(f"COMP{b}_{nm}", cutcomp(sc, tau), dict(tau=tau, budget=b))
T = pd.DataFrame(rows)
T.to_csv(OUT + "OPT_feed.csv", index=False, float_format="%.3f")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
P = T.pivot_table(index="policy", columns="period", values=["feed", "red"], sort=False).round(1)
print(P.to_string())
M.to_csv(OUT + "OPT_meals_base.csv", index=False)

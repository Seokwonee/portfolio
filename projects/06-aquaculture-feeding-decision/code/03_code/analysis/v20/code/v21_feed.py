"""v21 고수온기 급이량 재배분 최적화 + 환수 연계 (본체)
사용: python v21_feed.py [모델들, 기본 LR]     예) python v21_feed.py LR,TFM

[문제] 급이 시각은 기준일정 09·13·17시 고정. 끼니별 급이량 x를 정한다.
  min  Σ e(d,k)·x(d,k)                      (e: 식후 산소요구(SDA) 가중 27℃ 초과노출, 실측)
  s.t. 총 급이량 ≥ B (기준일정 대비 %)       (성장 보장)
       x ∈ {0} ∪ [1, 1+c]                    (생략 또는 평소~만복, c = 보충 여유)
  실제로는 e를 모르므로 결정 시점의 정보로 만든 위험점수 r로 정한다.
  예산 제약의 라그랑주 완화 → '위험점수 > τ 인 끼니를 생략' (τ = 사료 예산의 잠재가격).
  생략한 양은 이후 위험점수 ≤ τ 인 끼니에 최대 c씩 보충하고, 7일 안에 못 갚으면 소멸.

[시나리오] 평소 급이 수준(만복 대비)을 모름 → 3가지
  S100: 평소=만복 → c=0 (보충 불가, 줄이기만)     ← 현장이 배부르게 주는 경우
  S90 : 평소=만복 90% → c=1/9                     ← Kim 외 2009 (여름 성어 90%=만복과 성장 차이 없음)
  S80 : 평소=만복 80% → c=1/4                     ← Okorie 외 2014 (적정 급이율 ≈ 만복의 70~90%, 본인 계산)

[위험점수] (결정 시각에 알 수 있는 정보만 사용)
  현장규칙 : 끼니 시각의 현재 수온(직전 30분 평균) — 현장 방식
  예측_<모델>: 당일 04:30 예측(q0.7)으로 식후 9h SDA 가중 27℃ 초과 — 새벽 일일지시표
  완전예측 : 식후 9h 실측 (상한, 비교용)

[평가] 7/1~10/4 기준일정 끼니 중 실측 48h 노출 계산 가능한 끼니, 모든 점수가 있는 공통 끼니.
  τ는 dev(7/1~8/16)에서 정하고 confirm(8/17~10/4)에는 그대로 적용(표본 밖 검증). 주 단위 재표집 95% 구간.
  교환곡선(그림)은 기간별로 τ를 훑은 것(사후, 설명용).
[가정] 식후 산소요구는 급이량에 비례. SDA 곡선 Lee(2015) 25℃ 회귀식(정점 6h), 민감도로 정점 4h."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_sda as R_, sim2
OUT = "../results/"; TAG = "V21"
MODELS = (sys.argv[1] if len(sys.argv) > 1 else "LR").split(",")
HOT0, SPLIT, END = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-08-17"), pd.Timestamp("2026-10-04")
TH, Q, J = 27.0, 0.7, R_.J_PLAN
BASE = ("09:00", "13:00", "17:00")
SCEN = {"S100": 0.0, "S90": 1 / 9, "S80": 0.25}
SCEN_LAB = {"S100": "평소=만복(보충 불가)", "S90": "평소=만복 90%", "S80": "평소=만복 80%"}
LIFE_D = 7; B_BOOT = 2000; RNG = np.random.default_rng(0)
TT, G, gpos = sim2.TT, sim2.G, sim2.gpos

# ---------------- 1. 끼니 표 ----------------
def realized(s, kern):
    w = R_.KERN[kern]; tv = TT[s + 1:s + 97]; fin = np.isfinite(tv); cov = w[fin].sum() / w.sum()
    return (w[fin] * np.maximum(tv[fin] - TH, 0)).sum() * 0.5 / max(cov, 1e-9), cov
def fscore(s, o, model, oracle=False):
    v = sim2.info_vec("T", o, Q, oracle, model); W = v[s + 1:s + 1 + J]
    return np.nan if np.isnan(W).any() else (np.maximum(W - TH, 0) * R_.KERN["k6"][:J]).sum() * 0.5
rows = []
for d in pd.date_range(HOT0, END):
    o = d + pd.Timedelta("04:30:00")
    for k, b in enumerate(BASE):
        t = d + pd.Timedelta(b + ":00"); s = gpos[t]
        e6, c6 = realized(s, "k6"); e4, c4 = realized(s, "k4")
        r = dict(day=d, k=k, t=t, s=s, e=e6, e_k4=e4, covw=min(c6, c4), T_now=TT[s],
                 ok3h=bool(np.isfinite(TT[s + 1:s + 7]).all()), 완전예측=fscore(s, o, "LR", True))
        for m in MODELS: r[f"예측_{m}"] = fscore(s, o, m)
        rows.append(r)
M = pd.DataFrame(rows)
SC = ["현장규칙"] + [f"예측_{m}" for m in MODELS] + ["완전예측"]
M["현장규칙"] = M.T_now
keep = (M.covw >= 0.9) & M.ok3h & M[SC].notna().all(1)
print(f"끼니 {len(M)} 중 공통 유효 {keep.sum()}  (제외: 실측48h 부족 {(M.covw<0.9).sum()}, 예측 결측 {M[SC].isna().any(axis=1).sum()})")
M = M[keep].sort_values("t").reset_index(drop=True)
M["per"] = np.where(M.day < SPLIT, "dev", "confirm"); M["wk"] = M.day.dt.to_period("W-SUN")
MASK = {"7/1~10/4": np.ones(len(M), bool), "dev": (M.per == "dev").values, "confirm": (M.per == "confirm").values}
print({k: int(v.sum()) for k, v in MASK.items()}, "| 기준일정 노출(℃·h 정점환산):", {k: round(M.e[v].sum(), 1) for k, v in MASK.items()})

# ---------------- 2. 정책 ----------------
def policy(score, tau, cap, life_d=LIFE_D):
    """위험점수 > τ → 생략(0). 그 외 끼니에 미상환분을 cap까지 보충. 미상환분은 life_d일 뒤 소멸."""
    x = np.ones(len(M)); debt = []
    days = M.day.values
    for i in range(len(M)):
        d = days[i]; debt = [(t, a) for t, a in debt if t >= d]
        if score[i] > tau:
            x[i] = 0.0
            if cap > 0: debt.append((d + np.timedelta64(life_d, "D"), 1.0))
        elif cap > 0 and debt:
            up = 0.0
            while debt and up < cap - 1e-12:
                t, a = debt[0]; p = min(a, cap - up); up += p; a -= p
                if a <= 1e-12: debt.pop(0)
                else: debt[0] = (t, a)
            x[i] = 1 + up
    return x
def ev(x, m, col="e"):
    e = M[col].values[m]; xx = x[m]
    return 100 * xx.sum() / m.sum(), 100 * (1 - (e * xx).sum() / e.sum()), int((xx == 0).sum()), int((xx > 1).sum())
def cands(score, m):
    u = np.unique(score[m]); return np.r_[u[u > 0], np.inf]   # τ 후보(0은 '노출 예상 없음'이므로 제외)
FEED_MIN = 99.0
def pick_tau(score, cap, feed_min):
    """dev에서 급이량 ≥ feed_min 을 지키면서 노출 감소가 최대인 τ."""
    best = (None, -1e9); m = MASK["dev"]
    for tau in cands(score, m):
        f, r, _, _ = ev(policy(score, tau, cap), m)
        if f >= feed_min - 1e-9 and r > best[1] + 1e-9: best = (tau, r)
    return best[0]
def boot(x, m, col="e", x2=None):
    """주 단위 재표집: 감소율(%) 또는 두 정책 감소율 차이의 95% 구간."""
    W = M.wk.values[m]; e = M[col].values[m]; a = (e * x[m]); b = (e * x2[m]) if x2 is not None else None
    wks = np.unique(W); idx = {w: np.where(W == w)[0] for w in wks}; out = []
    for _ in range(B_BOOT):
        pick = RNG.choice(wks, len(wks)); ii = np.concatenate([idx[w] for w in pick]); E = e[ii].sum()
        if E <= 0: continue
        r = 100 * (1 - a[ii].sum() / E)
        out.append(r if b is None else r - 100 * (1 - b[ii].sum() / E))
    return np.percentile(out, [2.5, 97.5])

# ---------- 헤드라인: 튜닝 없는 운영 규칙 + 예산(상환 가능) 제약 ----------
# 생략 판단(문턱값 고정, 고를 값 없음)
#   현장규칙 : 끼니 시각 현재 수온 ≥ 27℃                       (면담: 고수온 시 급이 안 함, 27℃ = 면담 폐사 위험 수온)
#   예측_<m> : 04:30 예측(q0.7)상 식후 9h 안에 27℃ 초과가 있음   (새벽 일일 지시표)
#   완전예측 : 식후 9h 실측에 27℃ 초과가 있음                    (상한)
# 예산 제약(롤링 MPC): 최근 7일 생략 끼니 수 ≤ 주간 한도.  한도 = ⌊보충여유 c × 21끼⌋ → 생략분을 7일 안에 갚을 수 있는 만큼만 생략
#   같은 날 생략 후보가 한도보다 많으면: 예측 정책은 04:30에 세 끼를 다 보고 위험 큰 순, 현장규칙은 시간 순(미래를 모름)
RULES = [("S100", "제약 없음(현장 방식 그대로)", 0.0, None), ("S100", "주 2끼 한도(급이 ≈90%)", 0.0, 2),
         ("S90", "주 2끼 한도(7일 내 상환)", 1 / 9, 2), ("S80", "주 5끼 한도(7일 내 상환)", 0.25, 5)]
FLAG = {"현장규칙": M.T_now.values >= TH, "완전예측": M.완전예측.values > 0}
for m_ in MODELS: FLAG[f"예측_{m_}"] = M[f"예측_{m_}"].values > 0
def rule_policy(s, cap, quota, life_d=LIFE_D):
    flag = FLAG[s]; rank = M[s].values; x = np.ones(len(M)); skipped_days = []; debt = []
    for d, g in M.groupby("day", sort=True):
        ii = g.index.values; cand = [i for i in ii if flag[i]]
        if quota is not None:
            used = sum(1 for t in skipped_days if t > d - pd.Timedelta(days=7)); room = max(quota - used, 0)
            if s.startswith("예측_") or s == "완전예측": cand = sorted(cand, key=lambda i: -rank[i])
            cand = cand[:room]
        cand = set(cand)
        debt = [(t, a) for t, a in debt if t >= d]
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
    return x
res, X = [], {}
for sc_name, rl, cap, quota in RULES:
    for s in SC:
        x = rule_policy(s, cap, quota); X[(sc_name, rl, s)] = x
        for per, m in MASK.items():
            f, r, nskip, nup = ev(x, m); lo, hi = boot(x, m); _, r4, _, _ = ev(x, m, "e_k4")
            res.append(dict(scenario=sc_name, 시나리오=SCEN_LAB[sc_name], 규칙=rl, score=s, period=per,
                            급이량=f, 노출감소=r, CI_lo=lo, CI_hi=hi, 노출감소_정점4h=r4, 생략끼니=nskip, 보충끼니=nup, 끼니=int(m.sum())))
RES = pd.DataFrame(res); RES.to_csv(OUT + f"{TAG}_feed_main.csv", index=False, float_format="%.2f")
dif = []
for (sc_name, rl, s), x in X.items():
    if s == "현장규칙": continue
    xr = X[(sc_name, rl, "현장규칙")]
    for per, m in MASK.items():
        lo, hi = boot(x, m, x2=xr)
        dif.append(dict(scenario=sc_name, 규칙=rl, score=s, period=per, 차이_pp=ev(x, m)[1] - ev(xr, m)[1], CI_lo=lo, CI_hi=hi,
                        급이량차_pp=ev(x, m)[0] - ev(xr, m)[0]))
DIF = pd.DataFrame(dif); DIF.to_csv(OUT + f"{TAG}_feed_vs_field.csv", index=False, float_format="%.2f")

# ---------------- 3. 교환곡선(사후, 설명·그림용) ----------------
fr = []
for sc_name, cap in SCEN.items():
    for s in SC + ["사후최적"]:
        sc = M[s].values if s != "사후최적" else M.e.values
        for per, m in MASK.items():
            for tau in cands(sc, m):
                f, r, _, _ = ev(policy(sc, tau, cap), m); fr.append(dict(scenario=sc_name, score=s, period=per, tau=tau, 급이량=f, 노출감소=r))
FR = pd.DataFrame(fr); FR.to_csv(OUT + f"{TAG}_frontier_points.csv", index=False, float_format="%.3f")
def envelope(df):
    df = df.sort_values("급이량", ascending=False); best = -np.inf; pts = []
    for f, r in zip(df.급이량, df.노출감소):
        best = max(best, r); pts.append((f, best))
    return pd.DataFrame(pts, columns=["급이량", "노출감소"]).groupby("급이량").노출감소.max().reset_index()

# ---------------- 4. 환수 연계: 생략한 끼니는 급이 후 보호(4h) 해제 ----------------
P = dict(sim2.DEF)
POST_H = float(os.environ.get("V21_POST_H", 6))   # 급이 후 감축 금지 시간. 기본 6h = Lee(2015) SDA 정점 (v20은 4h, 근거 없음)
P["post_feed_h"] = POST_H
def flow_hours(x, model):
    """고정일정 + v20 환수 제어기(C1~C9). 생략한 끼니는 급이 후 금지 해제. 전날 끼니도 금지 판단에 포함(v20은 당일만)."""
    P["model"] = model; skip = set(M.s.values[x == 0]); state = (0, 10 ** 6); allow = 0; ntot = 0
    for d in pd.date_range(HOT0, END):
        meals = [gpos[d + pd.Timedelta(b + ":00")] for b in BASE]; meals = meals + [s - 48 for s in meals]
        meals = [s for s in meals if s not in skip]
        run, rest = state
        for ti in range(gpos[d], gpos[d + pd.Timedelta("24h")]):
            t = G[ti]; r = sim2.static_reasons(t, P, False)
            if sim2.post_feed_block(ti, meals, P): r.append("post_feed")
            can, run, rest = sim2.step_state(len(r) == 0, run, rest, P); allow += can; ntot += 1
        state = (run, rest)
    return allow * 0.5, ntot * 0.5
fl = []
base_h, tot_h = flow_hours(np.ones(len(M)), "LR")
fl.append(dict(policy="기준일정(모든 끼니)", 급이량=100.0, 환수감축허용_h=base_h, 비율=100 * base_h / tot_h))
for (sc_name, rl, s), x in X.items():
    h, _ = flow_hours(x, "LR")
    fl.append(dict(policy=f"{sc_name}·{rl}·{s}", 급이량=ev(x, MASK["7/1~10/4"])[0], 환수감축허용_h=h, 비율=100 * h / tot_h, 증가_h=h - base_h))
FL = pd.DataFrame(fl); FL.to_csv(OUT + f"{TAG}_flow_link.csv", index=False, float_format="%.2f")

# ---------------- 5. 그림: 교환곡선 ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm_
for f in ["NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans KR", "Noto Sans CJK"]:
    hit = [x.name for x in fm_.fontManager.ttflist if f in x.name]
    if hit: plt.rcParams["font.family"] = hit[0]; break
plt.rcParams["axes.unicode_minus"] = False
COL = {"현장규칙": "#8a8a8a", "완전예측": "#2a6f97", "사후최적": "#c9c9c9"}
pal = ["#d1495b", "#edae49", "#00798c"]
for i, m in enumerate(MODELS): COL[f"예측_{m}"] = pal[i % 3]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
for ax, (sc_name, cap) in zip(axs, SCEN.items()):
    for s in ["사후최적", "완전예측", "현장규칙"] + [f"예측_{m}" for m in MODELS]:
        E = envelope(FR[(FR.scenario == sc_name) & (FR.score == s) & (FR.period == "7/1~10/4")])
        E = E[E.급이량 >= 80]
        ax.step(E.급이량, E.노출감소, where="post", color=COL[s], lw=2.2 if s.startswith("예측") else 1.6,
                ls="--" if s in ("완전예측", "사후최적") else "-", label=s.replace("_", " "))
    ax.set_xlim(101.5 if cap > 0 else 100.5, 80); ax.set_title(SCEN_LAB[sc_name], fontsize=12)
    ax.set_xlabel("총 급이량 (기준일정 대비 %)"); ax.grid(alpha=.25)
axs[0].set_ylabel("식후 고수온 노출 감소 (%)"); axs[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("급이량–고수온 노출 교환곡선 (7/1~10/4 백테스트, 기간 사후 τ, 설명용)", fontsize=12)
fig.tight_layout(); os.makedirs("../figures", exist_ok=True); fig.savefig(f"../figures/{TAG}_frontier.png", dpi=180); plt.close(fig)

# ---------------- 6. 요약 ----------------
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
H = RES.pivot_table(index=["scenario", "규칙", "score"], columns="period", values=["급이량", "노출감소", "CI_lo", "CI_hi"], sort=False)
def fmt(r, per): return f"{r[('노출감소', per)]:.1f} [{r[('CI_lo', per)]:.1f}, {r[('CI_hi', per)]:.1f}] (급이 {r[('급이량', per)]:.1f}%)"
L = [f"# v21 급이 재배분 결과 요약 (자동 생성, 모델: {', '.join(MODELS)})", "",
     f"- 공통 유효 끼니 {len(M)}개 (dev {MASK['dev'].sum()}, confirm {MASK['confirm'].sum()}), 기준일정 09·13·17시",
     "- 값: 기준일정 대비 식후 SDA 가중 27℃ 초과노출 감소율 % [주 단위 재표집 95% 구간] (실제 급이량 %).",
     "- 생략 문턱값은 고정(27℃), 튜닝 없음 → dev·confirm 모두 표본 밖과 같은 조건.", ""]
for sc_name, rl, cap, quota in RULES:
    L += [f"## {SCEN_LAB[sc_name]} · {rl}", "", "| 생략 판단 | 7/1~10/4 | dev 7/1~8/16 | confirm 8/17~10/4 |", "|---|---|---|---|"]
    for s in SC:
        r = H.loc[(sc_name, rl, s)]; L.append(f"| {s} | {fmt(r,'7/1~10/4')} | {fmt(r,'dev')} | {fmt(r,'confirm')} |")
    L.append("")
EQ = []
for sc_name, cap in SCEN.items():
    for per in MASK:
        for s_ in SC + ["사후최적"]:
            E = envelope(FR[(FR.scenario == sc_name) & (FR.score == s_) & (FR.period == per)])
            for fmin in ([99, 97, 95] if cap > 0 else [97, 95, 90]):
                v = E[E.급이량 >= fmin - 1e-9].노출감소.max(); EQ.append(dict(scenario=sc_name, period=per, 급이량_최소=fmin, score=s_, 노출감소=v))
EQ = pd.DataFrame(EQ); EQ.to_csv(OUT + f"{TAG}_equal_feed.csv", index=False, float_format="%.2f")
L += ["## 같은 급이량에서 비교 (교환곡선: 기간마다 τ를 사후로 훑은 최대값, 모든 점수에 같은 조건)", "",
      "급이량이 '최소' 이상일 때 얻을 수 있는 최대 노출 감소율 %. 사후 선택이라 절대값보다 점수 간 순서를 보는 용도.", ""]
for sc_name in SCEN:
    t = EQ[EQ.scenario == sc_name].pivot_table(index=["period", "급이량_최소"], columns="score", values="노출감소", sort=False)[SC + ["사후최적"]]
    L += [f"### {SCEN_LAB[sc_name]}", "", t.round(1).to_markdown(), ""]
L += ["## 예측 − 현장규칙 (노출 감소율 차이 %p, 95% 구간)", "", DIF.round(1).to_markdown(index=False), "",
      f"## 환수 연계 (생략한 끼니는 급이 후 {POST_H:g}h 감축 금지 해제, 7/1~10/4, 환수 제어기 예측모형 LR)", "", FL.round(1).to_markdown(index=False), "",
      "## 민감도: SDA 정점 4h (`노출감소_정점4h` 열, V21_feed_main.csv)", "",
      RES[RES.period == "7/1~10/4"][["scenario", "규칙", "score", "노출감소", "노출감소_정점4h"]].round(1).to_markdown(index=False)]
open(OUT + f"{TAG}_summary.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
M.to_csv(OUT + f"{TAG}_meals.csv", index=False)

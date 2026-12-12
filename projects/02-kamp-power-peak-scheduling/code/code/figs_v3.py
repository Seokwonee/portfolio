import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from plot_font import korean_font_name
plt.rcParams.update({"font.family": korean_font_name(), "axes.unicode_minus": False, "font.size": 9.5,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
B, O, G, A, INK = "#2a78d6", "#eb6834", "#b8b7b0", "#1baf7a", "#0b0b0b"
T = "최대15분"
def clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis=grid, color="#ecebe6", lw=0.8); ax.set_axisbelow(True)
def title(ax, s): ax.set_title(s, fontsize=9.5, color="#52514e", loc="left")
P = pd.read_pickle("preds_v3.pkl")
# F3
am = P[("final", "A", "LightGBM 점 예측")]; aj = P[("final", "A", "LightGBM 피크형 (최종)")]
fig, ax = plt.subplots(figsize=(7.4, 2.6), dpi=200)
ax.plot(am.ts, am[T], color=G, lw=1.6, label="실제")
ax.plot(am.ts, am.pred, color=B, lw=1.0, label="A 점 예측 (피크MAE 7.65)")
ax.plot(aj.ts, aj.pred, color=O, lw=1.0, label="A 피크형 최종 (피크MAE 6.83)")
ax.axhline(180, color=INK, ls=":", lw=0.8); ax.set_ylabel("kW"); clean(ax)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); fig.autofmt_xdate()
plt.tight_layout(); plt.savefig("f3_final_ts.png"); plt.close()
# F4 SHAP
S = pd.read_pickle("shap_v3.pkl")
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), dpi=200)
for ax, key, ttl in [(axs[0], "A_final", "A 피크형(최종): 평균 |기여도| (kW)"), (axs[1], "B_main", "B 점 예측: 평균 |기여도| (kW)")]:
    imp = S[key][0].head(7)[::-1]
    ax.barh(imp.index, imp.values, color=B, height=0.6); clean(ax, "x"); title(ax, ttl)
    for i, v in enumerate(imp.values): ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=7.5)
plt.tight_layout(); plt.savefig("f4_shap.png"); plt.close()
# F5
E = pd.read_pickle("err_v3.pkl")
fig, ax = plt.subplots(figsize=(7.4, 2.6), dpi=200); w = 0.27
for k, (key, col, lab) in enumerate([(("A", "LightGBM 점 예측"), G, "A 점 예측"), (("A", "LightGBM 피크형 (최종)"), O, "A 피크형(최종)"), (("B", "LightGBM 점 예측 (경보용)"), B, "B 점 예측")]):
    t = E[key][0]; t = t[t["구분"] == "시간대"]
    ax.bar(np.arange(len(t)) + (k - 1) * w, t["MAE"], width=w, color=col, label=lab); labels = t["값"].tolist()
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("MAE (kW)"); clean(ax); ax.legend(frameon=False, fontsize=8)
title(ax, "시간대별 오차 (선택+최종 10주, 원본일): A는 낮 가동시간, B는 7시 기동 시점이 어려움")
plt.tight_layout(); plt.savefig("f5_err_hour.png"); plt.close()
# F6 경보
R = pd.read_csv("alarm_compare_v3.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), dpi=200, sharey=True)
for ax, per, ttl in [(axs[0], "select", "선택 주 (규칙 결정)"), (axs[1], "final", "최종 주 (1회 적용)")]:
    r = R[R["구간"] == per]; mg = r[r["규칙"].str.startswith("주모델 + 여유")]
    ax.plot(mg["헛경보_일평균"], mg["Recall"], color=B, lw=1, marker="o", ms=5, label="점 예측 + 고정 여유값")
    for _, row in mg.iterrows():
        ax.annotate(row["규칙"].split("여유 ")[1], (row["헛경보_일평균"], row["Recall"]), xytext=(-4, 5), textcoords="offset points", fontsize=7, color="#52514e", ha="right")
    cf_ = r[r["규칙"].str.contains("컨포멀")].iloc[0]
    pk = r[r["규칙"].str.startswith("피크형")]
    ax.plot(pk["헛경보_일평균"], pk["Recall"], color=A, lw=1, marker="s", ms=5, label="피크형 모델 (+0/+3kW)")
    ax.scatter(cf_["헛경보_일평균"], cf_["Recall"], s=70, marker="*", color=O, zorder=4, label="점 예측 + 컨포멀 90% 상한 (채택)")
    ax.set_xlabel("하루 평균 헛경보 수"); clean(ax, "both"); title(ax, ttl)
axs[0].set_ylabel("피크 포착률 (Recall)"); axs[1].legend(frameon=False, fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig("f6_alarm.png"); plt.close()
# F7
r = pd.read_csv("compare_select.csv")
g = r.groupby("기법").agg(감소=("감소_kW", "mean"), 기간최대=("이후피크", "max"), 시드=("시드강건_감소_kW", "mean")).sort_values("감소")
fig, ax = plt.subplots(figsize=(7.4, 2.5), dpi=200)
ax.barh(g.index, g["감소"], color=[B if i == "Beam Search" else G for i in g.index], height=0.55)
for i, (k, v) in enumerate(g.iterrows()): ax.text(v["감소"] + 0.12, i, f"−{v['감소']:.1f}kW (기간최대 {v['기간최대']:.1f}, 시드강건 −{v['시드']:.1f})", va="center", fontsize=7.8)
ax.set_xlim(0, 14); ax.set_xlabel("하루 최대 예측피크 평균 감소 (kW)"); clean(ax, "x"); title(ax, "스케줄링 기법 비교 (선택 주 31일, 원래 기간 최대 202.9kW)")
plt.tight_layout(); plt.savefig("f7_opt_methods.png"); plt.close()
# F8 9/10
pl = pd.read_csv("opt_results/final_week_plan.csv"); d = pl[pl["날짜"] == "2021-09-10"]; h = d["시간"].values
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 3.6), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
a1.plot(h, d["실제"], color=G, lw=1.8, label=f"실제 (최대 {d['실제'].max():.0f})")
a1.plot(h, d["원래예측"], color=INK, lw=1.0, ls="--", label=f"원래 계획 예측 (최대 {d['원래예측'].max():.1f})")
a1.plot(h, d["최적예측"], color=B, lw=1.8, label=f"최적 계획 예측 (최대 {d['최적예측'].max():.1f})")
a1.axhline(180, color=O, ls=":", lw=1); a1.set_ylabel("kW"); clean(a1); a1.legend(frameon=False, fontsize=7.5, loc="lower center", ncol=3)
a2.bar(h - 0.2, d["원래생산량"], width=0.38, color=G, label="원래 생산량"); a2.bar(h + 0.2, d["최적생산량"], width=0.38, color=B, label="최적 생산량")
a2.set_xticks(range(0, 24, 2)); a2.set_xlabel("시각"); a2.set_ylabel("생산량"); clean(a2); a2.legend(frameon=False, fontsize=7.5)
title(a1, "최종 주 실제 최대일(9/10): 11·14시 생산을 9·12·15시로 이동 → 예측 최대 191.3→181.5kW")
plt.tight_layout(); plt.savefig("f8_opt_day.png"); plt.close()
print("ok")

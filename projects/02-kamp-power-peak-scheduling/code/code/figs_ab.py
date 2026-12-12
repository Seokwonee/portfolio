# -*- coding: utf-8 -*-
"""figs_ab.py — A+B 폐루프 보고서 그림: AB1 7/19 경보·재배치 타임라인"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_font import korean_font_name
plt.rcParams.update({"font.family": korean_font_name(), "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "figure.dpi": 200})
C1, C2, G, RED = "#2a78d6", "#eb6834", "#9a9a96", "#c0392b"
ROOT = Path(__file__).resolve().parent.parent
H = pd.read_csv(ROOT / "results/AB_closed_loop/select/01_hourly_log.csv")
d = H[H["date"] == "2021-07-19"].sort_values("hour"); h = d["hour"].values
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
a1.bar(h - 0.2, d["original_plan"], 0.38, color=G, label="원래(=A) 계획", zorder=3)
a1.bar(h + 0.2, d["AB_current_plan"], 0.38, color=C1, label="08시 경보 후 재배치", zorder=3)
a1.set_ylabel("생산량"); a1.legend(frameon=False, fontsize=8, ncol=2, loc="upper left"); a1.grid(axis="x", visible=False)
for x in h[d["alarm_stage"].values == 3]:
    a2.axvspan(x - 0.5, x + 0.5, color=C2, alpha=0.10, lw=0)
a2.plot(h, d["actual_observed"], color=G, lw=2, marker="o", ms=3, label="실측 (최대 222)")
a2.plot(h, d["B_pred_before_action"], color=C1, lw=1.6, ls="--", marker="s", ms=2.5, label="B 1시간 선행 예측")
a2.axhline(210, color=RED, lw=1, ls=":"); a2.text(20.3, 212.5, "T=210kW", fontsize=8, color=RED)
a2.annotate("11시 실측 222\n(B 예측 190)", xy=(11, 222), xytext=(14.2, 214), fontsize=8, arrowprops=dict(arrowstyle="->", color="#555"))
a2.text(8.6, 60, "주황 음영 = '매우 위험' 경보 시간", fontsize=8, color="#a0461f")
a2.set_ylabel("최대15분 전력 (kW)"); a2.set_xlabel("시간"); a2.set_xticks(range(0, 24, 2)); a2.set_ylim(0, 235)
a2.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.62))
plt.tight_layout(); plt.savefig(ROOT / "figures/AB1_0719_timeline.png"); plt.close()
print("ok")

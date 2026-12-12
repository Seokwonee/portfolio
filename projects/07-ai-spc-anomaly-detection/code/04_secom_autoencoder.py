"""
[4단계] 실제 반도체 공정 데이터(UCI SECOM)에 적용 — 오토인코더(6장)

왜 오토인코더인가?
  - 시뮬레이션에서는 "이상 패턴 정답"을 우리가 정했지만, 실제 공정에는 그런 정답이 없음
  - 실제로 아는 것은 "이 웨이퍼가 최종 검사에서 합격/불합격했나" 정도
  - 불합격은 6.6%(104/1567)뿐이라 불량 패턴을 학습할 만큼 모이지 않음
  → 합격(정상) 웨이퍼만으로 "정상 공정이 어떤 모습인지" 학습하고,
    잘 복원되지 않는(=평소와 다른) 웨이퍼에 경보를 울림 (비지도 이상탐지)

SECOM: 실제 반도체 공정 웨이퍼 1,567개 × 센서 590개 + 합격/불합격 + 측정 시각

비교 대상 (같은 경보 비율에서 비교)
  - 기존 방식: 센서별 3σ 관리도를 590개 각각 걸어 두고, 한계를 벗어난 센서 수로 판단
  - AI 방식  : 오토인코더 복원 오차로 판단
"""
import os
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ALARM_RATE = 0.10        # 전체 웨이퍼 중 10%에 경보를 울린다고 가정 (검사 여력)
torch.manual_seed(0)
np.random.seed(0)
if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

# ---------- 1. 데이터 불러오기 + 시간순 정렬 ----------
X = pd.read_csv(os.path.join(HERE, "secom", "secom.data"), sep=r"\s+", header=None)
lab = pd.read_csv(os.path.join(HERE, "secom", "secom_labels.data"), sep=r"\s+", header=None,
                  names=["label", "when"])          # 따옴표로 묶인 "날짜 시각"은 한 칸으로 읽힘
lab["ts"] = pd.to_datetime(lab["when"], format="%d/%m/%Y %H:%M:%S")
order = lab["ts"].argsort().values
X, lab = X.iloc[order].reset_index(drop=True), lab.iloc[order].reset_index(drop=True)
y = (lab["label"] == 1).values            # True = 불합격
print(f"원본: 웨이퍼 {X.shape[0]}개, 센서 {X.shape[1]}개, 불합격 {y.sum()}개 ({y.mean():.1%})")
print(f"기간: {lab['ts'].min():%Y-%m-%d} ~ {lab['ts'].max():%Y-%m-%d}")

# ---------- 2. 시간순 분리: 학습(앞 45%) / 검증(다음 15%) / 시험(뒤 40%) ----------
# 과거 데이터로 학습해서 미래 웨이퍼를 감시하는 실제 상황을 흉내냄 (미래 정보 사용 금지)
# 검증 기간: 학습에 안 쓴 웨이퍼로 경보 기준선을 정하는 용도
n = len(X)
tr, va, te = np.arange(int(n * .45)), np.arange(int(n * .45), int(n * .6)), np.arange(int(n * .6), n)
for nm, idx in [("학습", tr), ("검증", va), ("시험", te)]:
    print(f"  {nm} 기간 웨이퍼 {len(idx)}개, 불합격률 {y[idx].mean():.1%}")

# ---------- 3. 전처리 (학습 기간 정보만 사용) ----------
missing = X.iloc[tr].isna().mean()
Xk = X[missing[missing < 0.5].index]                     # 결측 50% 이상 센서 제거
tr_pass = tr[~y[tr]]                                     # 학습은 '합격' 웨이퍼만
Xf = Xk.fillna(Xk.iloc[tr_pass].median())                # 남은 결측은 중앙값으로
# 센서값에 극단값이 많아서 평균·표준편차 대신 중앙값·사분위범위(IQR)로 표준화
med = Xf.iloc[tr_pass].median()
iqr = (Xf.iloc[tr_pass].quantile(.75) - Xf.iloc[tr_pass].quantile(.25)).replace(0, np.nan)
keep = iqr.dropna().index                                # 값이 거의 안 변하는 센서 제거
Z = ((Xf[keep] - med[keep]) / iqr[keep]).clip(-10, 10).values.astype(np.float32)
print(f"전처리 후 센서 {Z.shape[1]}개 (결측 많거나 값이 일정한 센서 {X.shape[1]-Z.shape[1]}개 제거)")

# ---------- 4. 기존 방식: 센서별 관리도 ----------
rule_score = (np.abs(Z) > 3).sum(1).astype(float)        # 한계를 벗어난 센서 수

# ---------- 5. AI 방식: 오토인코더 ----------
d = Z.shape[1]
ae = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 8), nn.ReLU(),     # 압축(인코더): 436 → 8
                   nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, d))                # 복원(디코더): 8 → 436
opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-4)
Zt = torch.tensor(Z[tr_pass])
for ep in range(50):
    for i in range(0, len(Zt), 64):
        b = Zt[torch.randperm(len(Zt))[:64]]
        opt.zero_grad()
        loss = ((ae(b) - b) ** 2).mean()
        loss.backward()                                  # 역전파
        opt.step()
    if (ep + 1) % 10 == 0:
        print(f"  오토인코더 학습 {ep+1}/50 에폭, 복원 오차 {loss.item():.3f}")
with torch.no_grad():
    ae_score = ((ae(torch.tensor(Z)) - torch.tensor(Z)) ** 2).mean(1).numpy()

# 혼합: 센서별 관리도 순위 + 오토인코더 순위 (3단계 결론과 같은 아이디어)
hybrid_score = rankdata(rule_score) + rankdata(ae_score)

# ---------- 6. 평가 (시험 기간 = 학습·검증에 안 쓴 미래 웨이퍼) ----------
base = y[te].mean()
print(f"\n[시험 기간] 웨이퍼 {len(te)}개, 실제 불합격률 {base:.1%}")
print(f"경보 기준선: 검증 기간 합격 웨이퍼의 상위 {ALARM_RATE:.0%} 지점")
print(f"{'방식':22s} | AUC   | 경보 비율 | 경보 웨이퍼 불합격률 | 불합격 중 잡은 비율 | 배수")
results = {}
for name, s in [("기존: 센서별 관리도", rule_score), ("AI: 오토인코더", ae_score),
                ("혼합: 관리도+오토인코더", hybrid_score)]:
    va_pass = va[~y[va]]
    th = np.quantile(s[va_pass], 1 - ALARM_RATE)
    alarm = s[te] > th
    auc = roc_auc_score(y[te], s[te])
    prec = y[te][alarm].mean() if alarm.any() else 0
    recall = alarm[y[te]].mean()
    results[name] = (auc, prec, recall, prec / base, th, alarm.mean())
    print(f"{name:22s} | {auc:.3f} | {alarm.mean():8.1%} | {prec:17.1%} | {recall:16.1%} | {prec/base:.2f}배")
print("(AUC: 0.5 = 동전 던지기, 1.0 = 완벽)")

# ---------- 7. 그림: 실제 공정에 건 AI 관리도 ----------
th_ae = results["AI: 오토인코더"][4]
fig, ax = plt.subplots(figsize=(12, 4.5))
t_te = lab["ts"].iloc[te]
ax.scatter(t_te[~y[te]], ae_score[te][~y[te]], s=8, c="#1f77b4", label="합격 웨이퍼")
ax.scatter(t_te[y[te]], ae_score[te][y[te]], s=30, c="red", marker="x", label="불합격 웨이퍼")
ax.axhline(th_ae, color="orange", ls="--", label="경보 기준선")
ax.set_yscale("log")
ax.set_ylabel("오토인코더 복원 오차 (평소와 다른 정도)")
ax.set_title("실제 반도체 공정(SECOM) 시험 기간에 적용한 AI 관리도")
ax.legend()
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig8_secom_chart.png"), dpi=150)

# 비교 막대그래프
fig, ax = plt.subplots(figsize=(8.5, 4.2))
names = list(results)
vals = [results[n][1] for n in names]
bars = ax.bar(["실제 불합격률\n(무작위 검사)"] + [n.replace(": ", ":\n") for n in names],
              [base] + vals, color=["#bbb", "#ff7f0e", "#1f77b4", "#9467bd"])
for b, v in zip(bars, [base] + vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.1%}", ha="center")
ax.set_ylabel("경보 울린 웨이퍼 중 실제 불합격 비율")
ax.set_title(f"경보가 울린 웨이퍼, 진짜 불량이었나? (경보 비율 {ALARM_RATE:.0%})")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig9_secom_compare.png"), dpi=150)
print("\n저장: fig8_secom_chart.png, fig9_secom_compare.png")

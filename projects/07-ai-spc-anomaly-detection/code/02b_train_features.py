"""
[2-2단계] 개선 시도: 통계 특징 추가 + "현장 기준" 정확도로 다시 평가

2단계 결과 문제점:
  - 모델들이 측정값 32개를 '각각 따로' 보기 때문에 "흐름"(기울기, 계단)을 잘 못 봄
  - 오분류의 대부분이 '이동 ↔ 같은 방향 추세' 혼동

시도 1: 사람이 관리도를 볼 때 보는 특징을 직접 계산해서 추가
  평균, 표준편차, 기울기, 직선으로 맞췄을 때 오차, 계단으로 맞췄을 때 오차,
  계단 크기, 자기상관(앞뒤 값이 닮았나), 앞 8장 평균, 뒤 8장 평균

시도 2: 평가 기준을 현장 관점으로 바꿔서 다시 봄
  - 6종 정확도      : 패턴 6가지를 정확히 맞혔나
  - 방향 정확도     : 정상 / 올라감(상향 이동·상승 추세) / 내려감 / 주기 4가지로 맞혔나
                      → 현장 조치(공정 재조정 방향)는 이 수준만 맞으면 같음
  - 이상 감지율     : 이상 패턴을 '정상'으로 놓친 비율이 얼마나 적나
  - 오경보율        : 정상을 '이상'으로 잘못 경보한 비율
"""
import os
import platform
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = ["정상", "상향 이동", "하향 이동", "상승 추세", "하강 추세", "주기"]
DIRECTION = np.array([0, 1, 2, 1, 2, 3])   # 정상 / 올라감 / 내려감 / 주기
if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


def features(X):
    """관리도 한 묶음(32장)에서 사람이 눈으로 보는 특징을 숫자로 계산"""
    w = X.shape[1]
    t = np.arange(w)
    out = []
    for x in X:
        slope, icpt = np.polyfit(t, x, 1)
        err_line = ((x - (slope * t + icpt)) ** 2).mean()       # 직선(추세)으로 설명되는 정도
        err_step, jump = 1e9, 0.0
        for k in range(4, w - 4):                                # 계단(이동)으로 설명되는 정도
            a, b = x[:k].mean(), x[k:].mean()
            e = (((x[:k] - a) ** 2).sum() + ((x[k:] - b) ** 2).sum()) / w
            if e < err_step:
                err_step, jump = e, b - a
        ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]                   # 바로 옆 값과 닮은 정도
        ac4 = np.corrcoef(x[:-4], x[4:])[0, 1]                   # 반 주기 뒤 값과 닮은 정도
        out.append([x.mean(), x.std(), slope * w, err_line, err_step, jump,
                    err_line - err_step, ac1, ac4, x[:8].mean(), x[-8:].mean()])
    return np.array(out)


def evaluate(y_true, y_pred):
    acc6 = (y_true == y_pred).mean()
    acc_dir = (DIRECTION[y_true] == DIRECTION[y_pred]).mean()
    abn = y_true != 0
    detect = (y_pred[abn] != 0).mean()            # 이상을 이상이라고 잡은 비율
    false_alarm = (y_pred[~abn] != 0).mean()      # 정상인데 경보
    return acc6, acc_dir, detect, false_alarm


data = np.load(os.path.join(HERE, "spc_data.npz"))
X, y = data["X"], data["y"]
idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
print("특징 계산 중... (10초 정도)")
F = np.hstack([X, features(X)])     # 원래 측정값 32개 + 특징 11개

models = {
    "의사결정나무": DecisionTreeClassifier(random_state=0),
    "나이브베이즈": GaussianNB(),
    "k-NN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "랜덤포레스트(앙상블)": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    "MLP(신경망)": make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=800, random_state=0)),
}

old = joblib.load(os.path.join(HERE, "models.joblib"))   # 2단계(측정값만) 모델
print(f"\n{'모델':14s} | {'6종 정확도':>14s} | {'방향 정확도':>14s} | 이상 감지율 | 오경보율")
print("-" * 80)
rows = {}
for name, model in models.items():
    model.fit(F[idx_tr], y[idx_tr])
    new = evaluate(y[idx_te], model.predict(F[idx_te]))
    before = evaluate(y[idx_te], old[name].predict(X[idx_te]))
    rows[name] = (before, new)
    print(f"{name:14s} | {before[0]:.3f} → {new[0]:.3f} | {before[1]:.3f} → {new[1]:.3f} |"
          f"   {new[2]:.3f}   |  {new[3]:.3f}")

best = max(rows, key=lambda k: rows[k][1][0])
print(f"\n개선 후 최고 모델: {best}")
cm = confusion_matrix(y[idx_te], models[best].predict(F[idx_te]))
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("AI 판정")
ax.set_ylabel("실제 패턴")
ax.set_title(f"오분류표 - {best} + 특징 추가")
plt.xticks(rotation=30)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig4_confusion_features.png"), dpi=150)

joblib.dump({"models": models, "best": best}, os.path.join(HERE, "models_features.joblib"))
print("저장: fig4_confusion_features.png, models_features.joblib")

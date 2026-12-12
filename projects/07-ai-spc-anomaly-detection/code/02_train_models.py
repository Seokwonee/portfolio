"""
[2단계] 관리도 패턴 분류 AI 학습 및 비교

수업 내용과 연결:
  - 의사결정나무 (3장, 지니 인덱스)
  - 나이브 베이즈, k-NN (4장 분류)
  - 랜덤포레스트 = 의사결정나무 여러 개의 앙상블 (4장 앙상블)
  - 다층 신경망 MLP (5장, 역전파 학습)
평가:
  - 5-겹 교차검증 정확도 (4장 교차검증)
  - 학습에 안 쓴 시험 데이터의 오분류표 (4장 Confusion Matrix)
"""
import os
import time
import platform
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = ["정상", "상향 이동", "하향 이동", "상승 추세", "하강 추세", "주기"]
if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

# 1. 데이터 불러오기 (1단계에서 만든 것)
data = np.load(os.path.join(HERE, "spc_data.npz"))
X, y = data["X"], data["y"]

# 2. 학습용 80% / 시험용 20% 분리 (시험용은 학습에 절대 안 씀)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
print(f"학습 {len(X_tr)}개 / 시험 {len(X_te)}개\n")

# 3. 비교할 모델들
models = {
    "의사결정나무": DecisionTreeClassifier(criterion="gini", random_state=0),
    "나이브베이즈": GaussianNB(),
    "k-NN": KNeighborsClassifier(n_neighbors=5),
    "랜덤포레스트(앙상블)": RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1),
    "MLP(신경망)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=0),
}

results = {}
for name, model in models.items():
    t0 = time.time()
    cv = cross_val_score(model, X_tr, y_tr, cv=5)          # 5-겹 교차검증
    model.fit(X_tr, y_tr)
    test_acc = accuracy_score(y_te, model.predict(X_te))
    results[name] = (cv.mean(), cv.std(), test_acc)
    print(f"{name:12s} | 교차검증 {cv.mean():.3f} ± {cv.std():.3f} | 시험 정확도 {test_acc:.3f} | {time.time()-t0:.1f}초")

# 4. 시험 정확도가 가장 높은 모델의 오분류표
best = max(results, key=lambda k: results[k][2])
print(f"\n최고 모델: {best}")
cm = confusion_matrix(y_te, models[best].predict(X_te))
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("AI 판정")
ax.set_ylabel("실제 패턴")
ax.set_title(f"오분류표 - {best} (시험 데이터 {len(X_te)}개)")
plt.xticks(rotation=30)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig2_confusion.png"), dpi=150)

# 5. 모델별 정확도 막대그래프
fig, ax = plt.subplots(figsize=(8, 4))
names = list(results)
accs = [results[n][2] for n in names]
bars = ax.bar(names, accs, color=["#bbb" if n != best else "#1f77b4" for n in names])
for b, a in zip(bars, accs):
    ax.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center")
ax.set_ylim(min(accs) - 0.1, 1.02)
ax.set_ylabel("시험 정확도")
ax.set_title("모델별 패턴 인식 정확도")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_model_compare.png"), dpi=150)

# 6. 3단계(감지 속도 비교)에서 쓰도록 모델 저장
joblib.dump({n: m for n, m in models.items()}, os.path.join(HERE, "models.joblib"))
print("저장: fig2_confusion.png, fig3_model_compare.png, models.joblib")

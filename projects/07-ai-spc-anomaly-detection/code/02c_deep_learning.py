"""
[2-3단계] 딥러닝 모델 추가: 1D-CNN(7장) · LSTM(8장)

2-2단계 결론: 사람이 특징을 직접 만들어 넣어야 성능이 올랐음(특히 의사결정나무).
질문: 딥러닝은 특징을 스스로 뽑아낸다는데, 측정값 32개만 넣어도 그만큼 하나?
  - 1D-CNN : 필터가 관리도 위를 미끄러지며 '계단·기울기·물결' 같은 국소 모양을 스스로 찾음 (7장 합성곱)
  - LSTM   : 웨이퍼를 순서대로 읽으며 '흐름'을 기억함 (8장 순환신경망, 시계열)
평가 기준은 2-2단계와 동일 (6종 / 방향 / 이상 감지율 / 오경보율)

설치 필요: pip3 install torch
"""
import os
import time
import platform
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = ["정상", "상향 이동", "하향 이동", "상승 추세", "하강 추세", "주기"]
DIRECTION = np.array([0, 1, 2, 1, 2, 3])
EPOCHS = 30
torch.manual_seed(0)
if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


class CNN1D(nn.Module):
    def __init__(self, n_class=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.ReLU(),   # 국소 모양 감지 필터 16개
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool1d(2),                                          # 32 → 16
            nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Linear(32 * 4, 64), nn.ReLU(), nn.Linear(64, n_class))

    def forward(self, x):            # x: (배치, 32)
        return self.net(x.unsqueeze(1))


class LSTMNet(nn.Module):
    def __init__(self, n_class=6):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.fc = nn.Linear(32, n_class)

    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1))   # 32장을 순서대로 읽은 뒤 마지막 기억 상태
        return self.fc(h[-1])


def train(model, X_tr, y_tr, epochs=EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    X_t, y_t = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr)
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_t))
        total = 0.0
        for i in range(0, len(X_t), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = lossf(model(X_t[idx]), y_t[idx])
            loss.backward()                     # 역전파 (5장)
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(X_t))
    return history


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()


def evaluate(y_true, y_pred):
    abn = y_true != 0
    return ((y_true == y_pred).mean(), (DIRECTION[y_true] == DIRECTION[y_pred]).mean(),
            (y_pred[abn] != 0).mean(), (y_pred[~abn] != 0).mean())


data = np.load(os.path.join(HERE, "spc_data.npz"))
X, y = data["X"], data["y"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

models = {"1D-CNN": CNN1D(), "LSTM": LSTMNet()}
histories = {}
print(f"{'모델':8s} | 6종 정확도 | 방향 정확도 | 이상 감지율 | 오경보율 | 학습시간")
print("-" * 70)
for name, model in models.items():
    t0 = time.time()
    histories[name] = train(model, X_tr, y_tr)
    r = evaluate(y_te, predict(model, X_te))
    print(f"{name:8s} |   {r[0]:.3f}   |   {r[1]:.3f}    |   {r[2]:.3f}    |  {r[3]:.3f}  | {time.time()-t0:.0f}초")
    torch.save(model.state_dict(), os.path.join(HERE, f"model_{name}.pt"))

# 학습 곡선 (손실이 잘 줄어들었는지 = 학습이 제대로 됐는지 확인)
fig, ax = plt.subplots(figsize=(7, 4))
for name, h in histories.items():
    ax.plot(range(1, len(h) + 1), h, label=name)
ax.set_xlabel("에폭(전체 데이터 반복 학습 횟수)")
ax.set_ylabel("학습 손실")
ax.set_title("딥러닝 모델 학습 곡선")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig5_learning_curve.png"), dpi=150)

# 1D-CNN 오분류표
cm = confusion_matrix(y_te, predict(models["1D-CNN"], X_te))
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("AI 판정")
ax.set_ylabel("실제 패턴")
ax.set_title("오분류표 - 1D-CNN (측정값 32개만 입력)")
plt.xticks(rotation=30)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig6_confusion_cnn.png"), dpi=150)
print("저장: fig5_learning_curve.png, fig6_confusion_cnn.png, model_1D-CNN.pt, model_LSTM.pt")

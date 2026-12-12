"""
[3단계] 핵심 실험: 기존 관리도 규칙 vs AI — 이상을 "몇 웨이퍼 만에" 잡나

관리도 성능은 정확도가 아니라 ARL(평균 런 길이)로 평가함:
  - ARL0 : 공정이 정상인데 '오경보'가 울릴 때까지 평균 몇 장?  → 클수록 좋음 (라인을 괜히 안 세움)
  - ARL1 : 공정이 틀어진 뒤 '경보'가 울릴 때까지 평균 몇 장?   → 작을수록 좋음 (불량을 덜 만듦)

비교 대상
  1) 기존 규칙 - 3σ 규칙만 (점 하나가 관리한계 밖)
  2) 기존 규칙 - Western Electric 4개 규칙 (2장 전문가시스템처럼 IF-THEN 규칙)
       R1 점 1개가 3σ 밖 / R2 연속 3점 중 2점이 같은 쪽 2σ 밖
       R3 연속 5점 중 4점이 같은 쪽 1σ 밖 / R4 연속 8점이 중심선 같은 쪽
  3) AI(1D-CNN, LSTM) - 최근 32장을 보고 '정상이 아닐 확률'이 기준값(θ)을 넘으면 경보

공정한 비교를 위해: AI의 기준값 θ를 조정해서 오경보 수준(ARL0)을 Western Electric 규칙과 똑같이 맞춘 뒤,
같은 오경보 수준에서 누가 이상을 더 빨리 잡는지(ARL1) 비교함.
"""
import os
import platform
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = 32
SIGMA_A = 10.0          # 공정 표준편차 10Å (1단계 가정과 동일)
N_RUNS_ARL0 = 300       # 정상 공정 시뮬레이션 반복 횟수
LEN_ARL0 = 1500         # 정상 공정 한 번에 웨이퍼 몇 장까지 볼지
N_RUNS_ARL1 = 400       # 이상 공정 시뮬레이션 반복 횟수
LEN_AFTER = 150         # 이상 발생 후 웨이퍼 몇 장까지 볼지
SHIFTS = [0.5, 1.0, 1.5, 2.0, 2.5]      # 평균 이동 크기 (σ 단위)
TRENDS = [0.02, 0.05, 0.10]             # 추세 기울기 (웨이퍼당 σ)
rng = np.random.default_rng(2026)
torch.manual_seed(0)
if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


# ---------- 2-3단계와 같은 모델 구조 (저장한 가중치를 불러오기 위해 필요) ----------
class CNN1D(nn.Module):
    def __init__(self, n_class=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Linear(32 * 4, 64), nn.ReLU(), nn.Linear(64, n_class))

    def forward(self, x):
        return self.net(x.unsqueeze(1))


class LSTMNet(nn.Module):
    def __init__(self, n_class=6):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.fc = nn.Linear(32, n_class)

    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1))
        return self.fc(h[-1])


ai_models = {}
for name, cls in [("1D-CNN", CNN1D), ("LSTM", LSTMNet)]:
    m = cls()
    m.load_state_dict(torch.load(os.path.join(HERE, f"model_{name}.pt")))
    m.eval()
    ai_models[name] = m


# ---------- 경보 점수 계산 ----------
def ai_scores(model, streams):
    """각 시점 t(t>=31)에서 최근 32장을 보고 '정상이 아닐 확률'. 앞 31장은 판단 불가(0)."""
    n, L = streams.shape
    win = np.lib.stride_tricks.sliding_window_view(streams, WINDOW, axis=1)  # (n, L-31, 32)
    flat = torch.tensor(win.reshape(-1, WINDOW), dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(flat), 50000):
            out.append(1 - torch.softmax(model(flat[i:i + 50000]), 1)[:, 0])
    s = torch.cat(out).numpy().reshape(n, L - WINDOW + 1)
    return np.hstack([np.zeros((n, WINDOW - 1)), s])


def rule_alarms(z, rules="WE"):
    """각 시점에서 규칙 위반 여부 (True = 경보)"""
    n, L = z.shape
    alarm = np.abs(z) > 3                                     # R1
    if rules == "3sigma":
        return alarm
    for sign in (1, -1):
        s = sign * z
        for t in range(L):
            if t >= 2:
                alarm[:, t] |= (s[:, t - 2:t + 1] > 2).sum(1) >= 2     # R2
            if t >= 4:
                alarm[:, t] |= (s[:, t - 4:t + 1] > 1).sum(1) >= 4     # R3
            if t >= 7:
                alarm[:, t] |= (s[:, t - 7:t + 1] > 0).all(1)          # R4
    return alarm


def first_alarm(alarm, start):
    """start 시점 이후 첫 경보까지 걸린 웨이퍼 수 (끝까지 없으면 관측 길이)"""
    a = alarm[:, start:]
    hit = a.any(1)
    return np.where(hit, a.argmax(1) + 1, a.shape[1])


# ---------- 1) 정상 공정: 오경보 간격 ARL0 ----------
print("정상 공정 시뮬레이션 중...")
normal = rng.normal(0, 1, (N_RUNS_ARL0, LEN_ARL0))
START = WINDOW - 1        # 모든 방법을 32번째 웨이퍼부터 감시 시작 (공정한 비교)
arl0 = {
    "3σ 규칙": first_alarm(rule_alarms(normal, "3sigma"), START).mean(),
    "WE 4규칙": first_alarm(rule_alarms(normal, "WE"), START).mean(),
}
normal_scores = {name: ai_scores(m, normal) for name, m in ai_models.items()}

# AI 기준값 θ 조정: 처음엔 그대로(θ=0.5) 써 보고, 다음엔 WE 규칙과 오경보 수준을 맞춤
thetas = {}
for name, sc in normal_scores.items():
    arl0[f"{name} (θ=0.5 그대로)"] = first_alarm(sc > 0.5, START).mean()
    lo, hi = 0.0, 0.999999
    for _ in range(30):                        # 이분법으로 ARL0가 WE와 같아지는 θ 찾기
        mid = (lo + hi) / 2
        if first_alarm(sc > mid, START).mean() < arl0["WE 4규칙"]:
            lo = mid
        else:
            hi = mid
    thetas[name] = hi
    arl0[f"{name} (θ 조정)"] = first_alarm(sc > hi, START).mean()

# 혼합 방식: 큰 이동은 3σ 규칙이 빠르고 작은 변화는 AI가 빠를 것이라는 가설
# → "3σ 규칙 OR LSTM" 으로 경보. 역시 오경보 수준을 WE와 같게 맞춤
r1_normal = rule_alarms(normal, "3sigma")
sc = normal_scores["LSTM"]
lo, hi = 0.0, 0.999999
for _ in range(30):
    mid = (lo + hi) / 2
    if first_alarm(r1_normal | (sc > mid), START).mean() < arl0["WE 4규칙"]:
        lo = mid
    else:
        hi = mid
thetas["혼합(3σ+LSTM)"] = hi
arl0["혼합(3σ+LSTM)"] = first_alarm(r1_normal | (sc > hi), START).mean()

print("\n[정상 공정] 오경보까지 평균 웨이퍼 수 ARL0 (클수록 좋음)")
for k, v in arl0.items():
    print(f"  {k:22s}: {v:7.1f} 장")
for name, th in thetas.items():
    print(f"  → {name} 조정된 기준값 θ = {th:.6f}")


# ---------- 2) 이상 공정: 감지까지 걸린 웨이퍼 수 ARL1 ----------
def make_stream(kind, size):
    pre = rng.normal(0, 1, (N_RUNS_ARL1, WINDOW))                # 정상 32장
    post = rng.normal(0, 1, (N_RUNS_ARL1, LEN_AFTER))
    if kind == "shift":
        post += size * rng.choice([-1, 1], (N_RUNS_ARL1, 1))     # 위/아래 랜덤
    else:
        post += size * np.arange(1, LEN_AFTER + 1) * rng.choice([-1, 1], (N_RUNS_ARL1, 1))
    return np.hstack([pre, post])


def detect_delay(z):
    res = {
        "3σ 규칙": first_alarm(rule_alarms(z, "3sigma"), WINDOW).mean(),
        "WE 4규칙": first_alarm(rule_alarms(z, "WE"), WINDOW).mean(),
    }
    for name, m in ai_models.items():
        res[name] = first_alarm(ai_scores(m, z) > thetas[name], WINDOW).mean()
    hyb = rule_alarms(z, "3sigma") | (ai_scores(ai_models["LSTM"], z) > thetas["혼합(3σ+LSTM)"])
    res["혼합(3σ+LSTM)"] = first_alarm(hyb, WINDOW).mean()
    return res


print("\n[이상 공정] 이상 발생 후 경보까지 평균 웨이퍼 수 ARL1 (작을수록 좋음)")
table = {}
for kind, sizes, label in [("shift", SHIFTS, "평균 이동 {}σ"), ("trend", TRENDS, "추세 {}σ/장")]:
    for s in sizes:
        key = label.format(s)
        table[key] = detect_delay(make_stream(kind, s))
        r = table[key]
        print(f"  {key:12s} | " + " | ".join(f"{k} {v:5.1f}" for k, v in r.items()))

# ---------- 3) 그림 ----------
methods = ["3σ 규칙", "WE 4규칙", "1D-CNN", "LSTM", "혼합(3σ+LSTM)"]
keys = list(table)
fig, ax = plt.subplots(figsize=(11, 4.8))
w = 0.16
for i, m in enumerate(methods):
    vals = [table[k][m] for k in keys]
    ax.bar(np.arange(len(keys)) + (i - 2) * w, vals, w, label=m)
ax.set_xticks(np.arange(len(keys)))
ax.set_xticklabels([k.replace(" ", "\n", 1) for k in keys])
ax.set_ylabel("감지까지 걸린 웨이퍼 수 (평균)")
ax.set_yscale("log")
ax.set_title(f"이상 발생 후 몇 장 만에 잡나 (같은 오경보 수준: 정상일 때 평균 {arl0['WE 4규칙']:.0f}장에 1번)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig7_detection_speed.png"), dpi=150)

np.save(os.path.join(HERE, "detection_results.npy"),
        {"arl0": arl0, "thetas": thetas, "table": table}, allow_pickle=True)
print("\n저장: fig7_detection_speed.png, detection_results.npy")

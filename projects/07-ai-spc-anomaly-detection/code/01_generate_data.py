"""
[1단계] 반도체 CVD 박막 두께 관리도 데이터 시뮬레이션

상황: 반도체 CVD(화학기상증착) 공정에서 웨이퍼마다 박막 두께를 측정함.
  - 목표 두께 TARGET Å, 정상 공정의 표준편차 SIGMA Å (가정값)
  - 정상 공정: 목표값 주변에서 랜덤하게 흔들림
  - 이상 공정: 랜덤 흔들림 + 아래 이상 패턴

이상 패턴 6종 (관리도 이상패턴 인식 연구에서 많이 쓰는 분류)과 CVD 공정의 대표 원인:
  0 정상
  1 상향 이동 / 2 하향 이동 : 챔버 정기 세정(PM) 직후 조건 변화, 가스·원료 로트 변경
  3 상승 추세 / 4 하강 추세 : 챔버 벽에 증착물이 쌓이며 두께가 서서히 변함(챔버 드리프트)
  5 주기                    : 장비 온도 사이클, 여러 챔버를 번갈아 쓰며 생기는 편차

AI는 표준화 값 z = (두께 - 목표) / 표준편차 로 학습함
→ 공정 단위(Å)와 상관없이 같은 모델을 다른 공정에도 쓸 수 있음.
한 샘플 = 최근 WINDOW개 웨이퍼의 측정값 묶음. 이 묶음을 보고 어떤 패턴인지 맞히는 것이 AI의 일.
"""
import numpy as np
import matplotlib.pyplot as plt
import platform
import os

# 결과 파일을 이 코드 파일과 같은 폴더(기말프로젝트)에 저장
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- 설정값 (나중에 바꿔 보며 실험할 부분) ----------------
TARGET = 1000.0      # 목표 박막 두께 (Å) - 가정값
SIGMA = 10.0         # 정상 공정 표준편차 (Å) - 가정값
WINDOW = 32          # 한 번에 보는 웨이퍼 수
N_PER_CLASS = 2000   # 패턴별 샘플 수
SEED = 42
CLASS_NAMES = ["정상", "상향 이동", "하향 이동", "상승 추세", "하강 추세", "주기"]
CAUSES = ["", "PM 직후·로트 변경", "PM 직후·로트 변경",
          "챔버 드리프트", "챔버 드리프트", "온도 사이클·챔버 교대"]
# ------------------------------------------------------------------

if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


def make_pattern(label, rng, window=WINDOW):
    """패턴 1개(표준화 값 window개)를 만든다."""
    t = np.arange(window)
    noise = rng.normal(0, 1, window)            # 정상 공정의 랜덤 변동

    if label == 0:                               # 정상
        return noise
    if label in (1, 2):                          # 이동: 크기 1~2.5σ, 시작 시점 랜덤
        size = rng.uniform(1.0, 2.5)
        start = rng.integers(window // 4, window // 2)
        sign = 1 if label == 1 else -1
        return noise + sign * size * (t >= start)
    if label in (3, 4):                          # 추세: 웨이퍼당 0.05~0.1σ씩 변화
        slope = rng.uniform(0.05, 0.10)
        sign = 1 if label == 3 else -1
        return noise + sign * slope * t
    if label == 5:                               # 주기: 진폭 1~2.5σ, 주기 8장
        amp = rng.uniform(1.0, 2.5)
        return noise + amp * np.sin(2 * np.pi * t / 8)
    raise ValueError(label)


def to_angstrom(z):
    """표준화 값을 실제 두께(Å)로 변환"""
    return TARGET + z * SIGMA


def make_dataset(n_per_class=N_PER_CLASS, seed=SEED):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            X.append(make_pattern(label, rng))
            y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    X, y = make_dataset()
    np.savez(os.path.join(HERE, "spc_data.npz"), X=X, y=y)
    print(f"데이터 생성 완료: X {X.shape}, y {y.shape}")
    print("패턴별 개수:", np.bincount(y))

    # 패턴별 예시 그림 (발표 슬라이드용, 실제 두께 단위)
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for label, ax in enumerate(axes.flat):
        ax.plot(to_angstrom(make_pattern(label, rng)), marker="o", ms=3, lw=1)
        ax.axhline(TARGET, color="gray", lw=0.8)                          # 중심선
        for k in (3, -3):
            ax.axhline(TARGET + k * SIGMA, color="red", ls="--", lw=0.8)  # 관리한계
        title = f"{label}. {CLASS_NAMES[label]}"
        if CAUSES[label]:
            title += f"\n({CAUSES[label]})"
        ax.set_title(title, fontsize=11)
        ax.set_ylim(TARGET - 5 * SIGMA, TARGET + 5 * SIGMA)
        ax.set_xlabel("웨이퍼 순서")
    for ax in axes[:, 0]:
        ax.set_ylabel("박막 두께 (Å)")
    fig.suptitle(f"CVD 박막 두께 관리도 패턴 6종 (목표 {TARGET:.0f}Å, 빨간 점선 = ±3σ 관리한계)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_patterns.png"), dpi=150)
    print("그림 저장: fig1_patterns.png")

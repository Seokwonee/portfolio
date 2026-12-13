# 12. 고차원 9클래스 분류 — Adversarial Validation 기반 동적 블렌딩

> 2,048개 수치형 피처로 9개 클래스를 예측하는 분류 대회형 과제.
> train/test 분포 차이를 **adversarial validation**으로 측정하고, test와 닮은 정도(domain score) 구간별로 앙상블 비중을 다르게 주는 **동적 블렌딩**으로
> 리더보드 정확도 **0.8242** (조교 기준 모델 0.8201 초과, 74명 중 35위).

| 항목 | 내용 |
|---|---|
| 구분 | 머신러닝1 수업 **개인 프로젝트** |
| 기간 | 2026.06.02 ~ 06.15 |
| 사용 기술 | Python, LightGBM, XGBoost, Stacking, Adversarial Validation, 5-fold OOF, Nested Validation |
| 데이터 | train 10,000 × 2,048 피처, test 3,590, 클래스 0~8, 평가 지표 Accuracy |

---

![최종 파이프라인](ml_pipeline.png)

## 1. 접근 방법

### 1-1. 피처 보강
- 원본 2,048개 외에 샘플별 통계 특성을 만든 compact feature 추가: 행 단위 평균·표준편차·최소·최대·분위수, **FFT 주파수 영역 특성**, 자기상관, 구간별 통계.

### 1-2. 후보 모델 생성
| 전략 | 설명 |
|---|---|
| 5-fold OOF 예측 | fold 밖 예측 확률로 일반화 성능 추정 |
| Test 확률 평균 | 각 fold 모델의 test 예측 평균 |
| Domain-weighted training | test와 닮은 train 샘플에 큰 가중치 |
| Feature augmentation | scale·offset·drift 변형으로 데이터 다양성 증가 |
| Test-like holdout | test와 닮은 train 샘플에서 별도 성능 평가 |

### 1-3. Adversarial Validation
- train = 0, test = 1로 임시 라벨을 붙여 둘을 구분하는 이진 분류기를 학습 → 각 train 샘플의 **domain score**(test와 닮은 정도) 계산.
- test 정답 라벨은 전혀 쓰지 않고, test 피처 분포 정보만 사용.
- domain score 상위 샘플로 **test-like validation set** 구성 → "train 전체에서 잘하는 모델"이 아니라 "test 같은 영역에서 잘하는 모델"을 고름.

### 1-4. 동적 블렌딩
- base = stacking LightGBM(v4)과 specialist 모델(v5)의 확률 1:1 평균.
- domain score를 하위·중위·상위 3구간으로 나누고, 구간마다 후보 모델 비중 w ∈ {0, 0.05, …, 0.5}를 따로 선택:
  `blended = (1 − w) × base + w × candidate`
- **Nested validation:** fold별로 w를 고르고 다른 fold에 적용해 블렌딩 가중치 자체의 과적합을 막음.

## 2. 결과

![리더보드 결과](ml_result.png)

- 리더보드 **Accuracy 0.8242** (기준 0.8201 초과), 74명 중 35위.
- 제출 전 점검: 행 수 3,590, 라벨 범위 0~8, 클래스 분포 이상 여부 확인.

## 3. 한계
- test-like validation이 실제 리더보드를 완전히 보장하지 않음 (내부 검증과 리더보드 차이 발생).
- domain score를 과하게 반영하면 test 닮은 샘플에 과적합될 위험.
- 다단계 앙상블이라 해석 가능성이 낮음.

## 4. 배운 점
- 성능이 정체될 때 모델을 더 키우기보다 **"검증 데이터가 실제 평가 데이터를 대표하는가"**를 먼저 의심해야 함.
- 상위권과의 격차를 보며, 복잡한 앙상블보다 **피처 이해**가 더 중요했을 수 있다고 회고함.

> 코드: [`code/run_v6_domain_hierarchical.py`](code/run_v6_domain_hierarchical.py) — 최종 제출 파이프라인 (Adversarial Validation, 계층 분류, Stacking·동적 블렌딩)

[← 전체 포트폴리오](../../README.md)

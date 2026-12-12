# -*- coding: utf-8 -*-
"""
B 경보 7단계 — 동결 규칙의 FINAL 기간 1회 검증
================================================

목적
----
7-2. 2021-08-30 ~ 2021-09-14 FINAL 기간의 B 예측 생성
7-3. 동결된 Rule 1 + Rule 2 + 4단계 경보를 수정 없이 1회 검증
7-4. Selection 결과와 FINAL 결과 비교

중요
----
이 스크립트는 FINAL 기간을 본 뒤 규칙을 다시 튜닝하지 않도록 설계했다.
성공적으로 실행되면 결과 폴더에 LOCK 파일을 남기며,
같은 폴더에서 두 번째 실행은 기본적으로 차단한다.

동결된 B 모델
-------------
- 모델: LGB_PeakW_Q65
- 3-seed ensemble: [42, 7, 2024]
- quantile alpha = 0.65
- 실제 >=180kW 학습가중치 2
- 실제 >=185kW 학습가중치 3
- 복사일: 학습 제외 + 전력 이력 계산에서도 제외

동결된 B 피처
-------------
기본 14개
+ B_hour_cos
+ B_power_weekhour4_q75

동결된 경보
-----------
Rule 1:
    pred >= 177.5

Rule 2:
    pred < 177.5
    AND B_power_roll8_mean >= 178
    AND 16 <= hour <= 19

4단계:
    0 정상       : Rule1 X, Rule2 X
    1 주의       : Rule2
    2 위험       : 177.5 <= pred < 185
    3 매우 위험  : pred >= 185

평가 기준
---------
- 실제 peak: 최대15분 >= 180kW
- 실제 extreme peak: 최대15분 >= 185kW
- 주평가: 원본일
- 전체일 결과는 참고로만 저장
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError as e:
    raise SystemExit(
        "lightgbm이 없습니다. Colab에서 먼저 "
        "`!pip -q install lightgbm openpyxl` 을 실행하세요."
    ) from e


# ============================================================
# 0. 완전 동결 설정 — FINAL 결과를 보고 수정하지 말 것
# ============================================================

TARGET = "최대15분"

FINAL_START = pd.Timestamp("2021-08-30")
FINAL_END_INCLUSIVE = pd.Timestamp("2021-09-14")
FINAL_END_EXCLUSIVE = FINAL_END_INCLUSIVE + pd.Timedelta(days=1)

PEAK_TH = 180.0
EXT_TH = 185.0

SEEDS = [42, 7, 2024]

# LGB_PeakW_Q65
PEAK_SAMPLE_WEIGHT = 2.0
EXTREME_SAMPLE_WEIGHT = 3.0
QUANTILE_ALPHA = 0.65

LGB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    n_jobs=1,
    verbose=-1,
)

# 최신 동결 B 피처
FINAL_B = [
    "시간",
    "월",
    "생산량",
    "계획_전1h",
    "계획_후1h",
    "일계획합",
    "계획가동상태",
    "기온",
    "일최고기온",
    "습도",
    "풍속",
    "시간당강수량",
    "전력_1h전",
    "전력_2h전",
    "B_hour_cos",
    "B_power_weekhour4_q75",
]

# 경보 규칙 동결
RULE1_TAU = 177.5
RULE2_ROLL8_TH = 178.0
RULE2_HOUR_START = 16
RULE2_HOUR_END = 19
VERY_DANGER_PRED_TH = 185.0

# Selection 단계에서 이미 동결·확정한 기준값
# FINAL을 보고 이 숫자를 바꾸지 않는다.
SELECTION_REFERENCE = {
    "구간": "Selection 2021-07-05~2021-08-29 원본일",
    "TP": 206,
    "FN": 6,
    "FP": 86,
    "TN": 955,
    "Recall": 0.971698,
    "Precision": 0.705479,
    "F1": 0.817460,
    "ExtremeRecall": 0.970760,
}


# ============================================================
# 1. 유틸
# ============================================================

def safe_div(a, b):
    return np.nan if b == 0 else a / b


def f1_score(tp, fp, fn):
    return safe_div(2 * tp, 2 * tp + fp + fn)


def as_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float).ne(0)
    return (
        s.astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes", "y", "t"])
    )


def find_copy_days(df):
    """
    하루 24개 시간행의 15/30/45/60분 전력이
    다른 날과 완전히 같은 경우 가장 이른 날만 원본으로 두고
    나머지를 복사일로 분류.
    """
    q = ["15분", "30분", "45분", "60분"]
    missing = [c for c in q if c not in df.columns]
    if missing:
        raise ValueError(f"복사일 판정에 필요한 열이 없습니다: {missing}")

    groups = {}
    for day, g in df.groupby("date"):
        if len(g) == 24 and g[q].notna().all().all():
            key = tuple(g[q].to_numpy().flatten())
            groups.setdefault(key, []).append(day)

    return {
        d
        for days in groups.values()
        if len(days) > 1
        for d in sorted(days)[1:]
    }


# ============================================================
# 2. 데이터 및 동결 피처 생성
# ============================================================

def load_and_prepare(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"입력 파일이 없습니다: {path}")

    df = pd.read_excel(path, sheet_name="데이터")

    required = [
        "날짜", "시간", "생산량",
        "기온", "습도", "풍속", "시간당강수량",
        "15분", "30분", "45분", "60분",
        "최대15분", "최대15분_래그용",
        "시간단위_학습사용",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"입력 데이터에 필요한 열이 없습니다: {missing}")

    df["date"] = pd.to_datetime(
        df["날짜"].astype(int).astype(str),
        format="%Y%m%d",
        errors="raise",
    )
    df = df.sort_values(["date", "시간"]).reset_index(drop=True)
    df["ts"] = df["date"] + pd.to_timedelta(df["시간"], unit="h")

    if df["ts"].duplicated().any():
        raise ValueError("ts 중복이 있습니다.")
    if not df["ts"].is_monotonic_increasing:
        raise ValueError("ts 정렬에 문제가 있습니다.")

    # --------------------------------------------------------
    # 복사일 판정 및 전력 이력에서 마스킹
    # TARGET 최대15분 자체는 유지한다.
    # --------------------------------------------------------
    copy_days = find_copy_days(df)
    df["복사일"] = df["date"].isin(copy_days)

    for c in ["최대15분_래그용", "15분", "30분", "45분", "60분", "평균"]:
        if c in df.columns:
            df.loc[df["복사일"], c] = np.nan

    # --------------------------------------------------------
    # 기본 피처
    # --------------------------------------------------------
    df["월"] = df["date"].dt.month

    day_info = df.groupby("date").agg(
        일계획합=("생산량", lambda s: s.sum(min_count=1)),
        일최고기온=("기온", "max"),
    )
    day_info["계획가동상태"] = np.where(
        day_info["일계획합"].isna(),
        np.nan,
        (day_info["일계획합"] > 0).astype(float),
    )
    df = df.merge(day_info, left_on="date", right_index=True, how="left")

    df["계획_전1h"] = df["생산량"].shift(1)
    df["계획_후1h"] = df["생산량"].shift(-1)

    # 기존 동결 전처리와 동일:
    # 23시 행의 계획_후1h은 다음 날 0시이므로 결측 처리
    df.loc[df["시간"] == 23, "계획_후1h"] = np.nan

    # B 시점에서는 대상 시간 T 이전 완료값만 사용
    P = pd.to_numeric(df["최대15분_래그용"], errors="coerce")
    df["전력_1h전"] = P.shift(1)
    df["전력_2h전"] = P.shift(2)

    # B_hour_cos
    df["B_hour_cos"] = np.cos(2 * np.pi * df["시간"] / 24.0)

    # 최근 4주 같은 요일·같은 시각의 q75
    wk = pd.concat(
        [P.shift(24 * k) for k in (7, 14, 21, 28)],
        axis=1,
    )
    df["B_power_weekhour4_q75"] = wk.quantile(0.75, axis=1)

    # Rule 2 전용 — T 직전까지의 최근 8시간 실측 평균
    Ps = P.shift(1)
    df["B_power_roll8_mean"] = Ps.rolling(8, min_periods=1).mean()

    # 학습·평가 가능 행만
    usable = df[df["시간단위_학습사용"] == 1].copy()

    # 안전검사
    missing_feat = [c for c in FINAL_B if c not in usable.columns]
    if missing_feat:
        raise ValueError(f"동결 B 피처 생성 실패: {missing_feat}")

    if usable[TARGET].isna().any():
        # 결측 target이 있어도 해당 행만 제거
        usable = usable[usable[TARGET].notna()].copy()

    return df, usable, copy_days


# ============================================================
# 3. 동결 모델: LGB_PeakW_Q65, 3-seed ensemble
# ============================================================

def fit_predict_one_seed(train, test, seed):
    Xtr = train[FINAL_B]
    ytr = train[TARGET]
    Xte = test[FINAL_B]

    weight = np.ones(len(train), dtype=float)
    y = ytr.to_numpy(dtype=float)
    weight[y >= PEAK_TH] = PEAK_SAMPLE_WEIGHT
    weight[y >= EXT_TH] = EXTREME_SAMPLE_WEIGHT

    params = dict(LGB_PARAMS)
    params.update(
        objective="quantile",
        alpha=QUANTILE_ALPHA,
        random_state=seed,
    )

    model = lgb.LGBMRegressor(**params)
    model.fit(Xtr, ytr, sample_weight=weight)
    return model.predict(Xte)


def final_weeks():
    return [
        (pd.Timestamp("2021-08-30"), pd.Timestamp("2021-09-06")),
        (pd.Timestamp("2021-09-06"), FINAL_END_EXCLUSIVE),
    ]


def run_final_b_predictions(usable, copy_days):
    """
    매주 월요일 재학습:
      - 해당 주 시작 이전 데이터만 train
      - 복사일 train 제외
      - 3 seeds 예측 평균
    """
    parts = []

    for ws, we in final_weeks():
        train = usable[
            (usable["ts"] < ws)
            & (~usable["date"].isin(copy_days))
        ].copy()

        test = usable[
            (usable["ts"] >= ws)
            & (usable["ts"] < we)
        ].copy()

        if test.empty:
            continue
        if train.empty:
            raise ValueError(f"{ws.date()} 학습 데이터가 없습니다.")

        seed_preds = []
        for seed in SEEDS:
            seed_preds.append(fit_predict_one_seed(train, test, seed))

        test["pred"] = np.mean(seed_preds, axis=0)
        test["주시작"] = ws
        test["학습마지막시각"] = train["ts"].max()
        test["복사일"] = test["date"].isin(copy_days)

        if not np.isfinite(test["pred"]).all():
            raise ValueError(f"{ws.date()} 주차 예측값에 NaN/inf가 있습니다.")

        parts.append(test)

    if not parts:
        raise ValueError("FINAL 기간 예측 결과가 생성되지 않았습니다.")

    g = pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)

    # 범위 안전검사
    if g["ts"].min() < FINAL_START:
        raise AssertionError("FINAL 이전 행이 섞였습니다.")
    if g["ts"].max() >= FINAL_END_EXCLUSIVE:
        raise AssertionError("FINAL 이후 행이 섞였습니다.")

    return g


# ============================================================
# 4. 동결 경보 적용
# ============================================================

def apply_frozen_alarm(g):
    g = g.copy()

    g["실제피크_180"] = g[TARGET] >= PEAK_TH
    g["실제극단피크_185"] = g[TARGET] >= EXT_TH

    g["Rule1"] = g["pred"] >= RULE1_TAU
    g["Rule2"] = (
        (~g["Rule1"])
        & (g["B_power_roll8_mean"] >= RULE2_ROLL8_TH).fillna(False)
        & g["시간"].between(
            RULE2_HOUR_START,
            RULE2_HOUR_END,
            inclusive="both",
        )
    )

    g["최종경보"] = g["Rule1"] | g["Rule2"]

    # 4단계
    stage = np.zeros(len(g), dtype=int)
    stage[g["Rule2"].to_numpy()] = 1

    danger = (g["pred"] >= RULE1_TAU) & (g["pred"] < VERY_DANGER_PRED_TH)
    stage[danger.to_numpy()] = 2

    very_danger = g["pred"] >= VERY_DANGER_PRED_TH
    stage[very_danger.to_numpy()] = 3

    g["경보단계"] = stage
    g["경보등급"] = g["경보단계"].map({
        0: "정상",
        1: "주의",
        2: "위험",
        3: "매우 위험",
    })

    g["운영메시지"] = g["경보단계"].map({
        0: "현재 모델 및 보조규칙에서 추가 경보 신호 없음 — 기존 운영 유지 및 지속 모니터링",
        1: "최근 고전력 지속 패턴 감지 — 향후 1시간 고부하 작업 집중 여부 확인 및 조정 준비",
        2: "피크 가능성이 높음 — 지연 가능한 작업과 설비 기동시점 분산을 적극 검토",
        3: "극단 피크 가능성이 매우 높음 — 즉시 부하분산 모드로 전환하고 가능한 생산·설비 일정 재조정 검토",
    })

    return g


# ============================================================
# 5. 평가
# ============================================================

def confusion_metrics(g, alarm_col):
    alarm = g[alarm_col].astype(bool)
    actual = g["실제피크_180"].astype(bool)
    extreme = g["실제극단피크_185"].astype(bool)

    tp = int((alarm & actual).sum())
    fn = int((~alarm & actual).sum())
    fp = int((alarm & ~actual).sum())
    tn = int((~alarm & ~actual).sum())

    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "Recall": safe_div(tp, tp + fn),
        "Precision": safe_div(tp, tp + fp),
        "F1": f1_score(tp, fp, fn),
        "ExtremeRecall": safe_div(int((alarm & extreme).sum()), int(extreme.sum())),
        "실제피크수": int(actual.sum()),
        "실제극단피크수": int(extreme.sum()),
        "경보수": int(alarm.sum()),
    }


def stage_summary(g):
    rows = []
    for s, label in [(0, "정상"), (1, "주의"), (2, "위험"), (3, "매우 위험")]:
        z = g[g["경보단계"] == s]
        rows.append({
            "경보단계": s,
            "경보등급": label,
            "발생횟수": len(z),
            "발생비율": safe_div(len(z), len(g)),
            "실제전력_평균": z[TARGET].mean() if len(z) else np.nan,
            "실제전력_중앙값": z[TARGET].median() if len(z) else np.nan,
            "실제전력_최대": z[TARGET].max() if len(z) else np.nan,
            "실제180이상_건수": int(z["실제피크_180"].sum()),
            "실제180이상_비율": z["실제피크_180"].mean() if len(z) else np.nan,
            "실제185이상_건수": int(z["실제극단피크_185"].sum()),
            "실제185이상_비율": z["실제극단피크_185"].mean() if len(z) else np.nan,
            "예측값_평균": z["pred"].mean() if len(z) else np.nan,
        })
    return pd.DataFrame(rows)


def weekly_alarm_summary(g):
    rows = []
    for ws, z in g.groupby("주시작"):
        base = confusion_metrics(z, "Rule1")
        final = confusion_metrics(z, "최종경보")

        r2_add_tp = int((z["Rule2"] & z["실제피크_180"]).sum())
        r2_add_fp = int((z["Rule2"] & ~z["실제피크_180"]).sum())

        rows.append({
            "주시작": pd.Timestamp(ws).date().isoformat(),
            "시간수": len(z),
            "실제피크수": int(z["실제피크_180"].sum()),
            "Rule1_TP": base["TP"],
            "Rule1_FN": base["FN"],
            "Rule1_FP": base["FP"],
            "Rule1_Recall": base["Recall"],
            "최종_TP": final["TP"],
            "최종_FN": final["FN"],
            "최종_FP": final["FP"],
            "최종_Recall": final["Recall"],
            "최종_Precision": final["Precision"],
            "최종_F1": final["F1"],
            "최종_ExtremeRecall": final["ExtremeRecall"],
            "Rule2_추가Miss포착": r2_add_tp,
            "Rule2_추가FalseAlarm": r2_add_fp,
        })

    return pd.DataFrame(rows)


def monotone_check(stage_df):
    active = stage_df[stage_df["발생횟수"] > 0].copy()

    def non_decreasing(s):
        x = s.dropna().to_numpy(dtype=float)
        return True if len(x) <= 1 else bool(np.all(np.diff(x) >= -1e-12))

    return {
        "실제전력평균_단계상승": non_decreasing(active["실제전력_평균"]),
        "180이상비율_단계상승": non_decreasing(active["실제180이상_비율"]),
        "185이상비율_단계상승": non_decreasing(active["실제185이상_비율"]),
    }


# ============================================================
# 6. 결과 저장
# ============================================================

def save_results(g_all, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)

    # 주평가 = 원본일
    g = g_all.loc[~g_all["복사일"]].copy()

    # --------------------------------------------------------
    # A. Rule1 baseline vs 최종 Rule1+2
    # --------------------------------------------------------
    base = confusion_metrics(g, "Rule1")
    final = confusion_metrics(g, "최종경보")

    perf = pd.DataFrame([
        {"방식": "Rule1_only_pred>=177.5", **base},
        {"방식": "최종_Rule1+Rule2", **final},
    ])
    perf.to_csv(
        outdir / "02_final_alarm_performance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # B. Rule2의 추가 효과
    # --------------------------------------------------------
    r2 = g[g["Rule2"]].copy()
    r2_summary = pd.DataFrame([{
        "Rule2_발생횟수": len(r2),
        "Rule2_추가Miss포착": int((r2["실제피크_180"]).sum()),
        "Rule2_추가FalseAlarm": int((~r2["실제피크_180"]).sum()),
        "Rule2_실제피크율": r2["실제피크_180"].mean() if len(r2) else np.nan,
        "Rule2_실제극단피크수": int(r2["실제극단피크_185"].sum()),
        "Rule2_실제극단피크율": r2["실제극단피크_185"].mean() if len(r2) else np.nan,
    }])
    r2_summary.to_csv(
        outdir / "03_final_rule2_effect.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # C. 단계별 위험도
    # --------------------------------------------------------
    stages = stage_summary(g)
    stages.to_csv(
        outdir / "04_final_stage_risk.csv",
        index=False,
        encoding="utf-8-sig",
    )

    checks = monotone_check(stages)
    pd.DataFrame([checks]).to_csv(
        outdir / "05_final_stage_order.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # D. Selection vs Final
    # --------------------------------------------------------
    compare = pd.DataFrame([
        {
            "구간": "Selection",
            "TP": SELECTION_REFERENCE["TP"],
            "FN": SELECTION_REFERENCE["FN"],
            "FP": SELECTION_REFERENCE["FP"],
            "TN": SELECTION_REFERENCE["TN"],
            "Recall": SELECTION_REFERENCE["Recall"],
            "Precision": SELECTION_REFERENCE["Precision"],
            "F1": SELECTION_REFERENCE["F1"],
            "ExtremeRecall": SELECTION_REFERENCE["ExtremeRecall"],
        },
        {
            "구간": "Final",
            "TP": final["TP"],
            "FN": final["FN"],
            "FP": final["FP"],
            "TN": final["TN"],
            "Recall": final["Recall"],
            "Precision": final["Precision"],
            "F1": final["F1"],
            "ExtremeRecall": final["ExtremeRecall"],
        },
    ])
    compare["Recall_Selection대비"] = compare["Recall"] - SELECTION_REFERENCE["Recall"]
    compare["Precision_Selection대비"] = compare["Precision"] - SELECTION_REFERENCE["Precision"]
    compare["F1_Selection대비"] = compare["F1"] - SELECTION_REFERENCE["F1"]
    compare["ExtremeRecall_Selection대비"] = (
        compare["ExtremeRecall"] - SELECTION_REFERENCE["ExtremeRecall"]
    )
    compare.to_csv(
        outdir / "06_select_vs_final.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # E. Miss / Rule2 / 매우위험 상세
    # --------------------------------------------------------
    miss = g[(~g["최종경보"]) & g["실제피크_180"]].copy()
    miss.to_csv(
        outdir / "07_final_miss.csv",
        index=False,
        encoding="utf-8-sig",
    )

    r2.to_csv(
        outdir / "08_final_rule2_detail.csv",
        index=False,
        encoding="utf-8-sig",
    )

    very = g[g["경보단계"] == 3].copy()
    very.to_csv(
        outdir / "09_final_very_danger.csv",
        index=False,
        encoding="utf-8-sig",
    )

    weekly = weekly_alarm_summary(g)
    weekly.to_csv(
        outdir / "10_final_weekly.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # F. 전체 상세: 원본일/복사일 플래그 유지
    # --------------------------------------------------------
    detail_cols = [
        "ts", "주시작", "학습마지막시각", "date", "시간",
        TARGET, "pred",
        "B_power_roll8_mean",
        "Rule1", "Rule2", "최종경보",
        "경보단계", "경보등급", "운영메시지",
        "실제피크_180", "실제극단피크_185",
        "복사일",
    ]
    optional = [
        "생산량", "계획_전1h", "계획_후1h",
        "전력_1h전", "전력_2h전",
        "B_hour_cos", "B_power_weekhour4_q75",
    ]
    detail_cols += [c for c in optional if c in g_all.columns]

    g_all[detail_cols].to_csv(
        outdir / "01_final_pred_alarm_detail.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # G. 동결 설정 JSON
    # --------------------------------------------------------
    frozen_config = {
        "final_period": [
            FINAL_START.date().isoformat(),
            FINAL_END_INCLUSIVE.date().isoformat(),
        ],
        "model": "LGB_PeakW_Q65",
        "seeds": SEEDS,
        "features": FINAL_B,
        "quantile_alpha": QUANTILE_ALPHA,
        "peak_sample_weight": PEAK_SAMPLE_WEIGHT,
        "extreme_sample_weight": EXTREME_SAMPLE_WEIGHT,
        "copy_day_history_excluded": True,
        "rule1": f"pred >= {RULE1_TAU}",
        "rule2": (
            f"pred < {RULE1_TAU} AND "
            f"B_power_roll8_mean >= {RULE2_ROLL8_TH} AND "
            f"{RULE2_HOUR_START} <= hour <= {RULE2_HOUR_END}"
        ),
        "very_danger": f"pred >= {VERY_DANGER_PRED_TH}",
        "actual_peak_threshold": PEAK_TH,
        "actual_extreme_threshold": EXT_TH,
        "primary_scope": "원본일",
    }
    (outdir / "11_frozen_config.json").write_text(
        json.dumps(frozen_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # H. 사람이 바로 읽는 요약
    # --------------------------------------------------------
    lines = []
    lines.append("B 경보 7단계 — FINAL 기간 1회 검증 요약")
    lines.append("=" * 72)
    lines.append("")
    lines.append("[동결 상태]")
    lines.append("모델: LGB_PeakW_Q65, 3-seed ensemble [42, 7, 2024]")
    lines.append("Rule1: pred >= 177.5")
    lines.append("Rule2: pred < 177.5 AND B_power_roll8_mean >= 178 AND 16~19시")
    lines.append("4단계: 정상 / 주의 / 위험 / 매우 위험(pred>=185)")
    lines.append("")
    lines.append("[평가 구간]")
    lines.append("2021-08-30 ~ 2021-09-14, 원본일 주평가")
    lines.append(f"평가 시간수: {len(g)}")
    lines.append(f"실제 >=180 피크: {int(g['실제피크_180'].sum())}")
    lines.append(f"실제 >=185 극단피크: {int(g['실제극단피크_185'].sum())}")
    lines.append("")
    lines.append("[Rule1 only]")
    lines.append(
        f"TP={base['TP']}, FN={base['FN']}, FP={base['FP']}, TN={base['TN']}"
    )
    lines.append(
        f"Recall={base['Recall']:.4f}, Precision={base['Precision']:.4f}, "
        f"F1={base['F1']:.4f}, ExtremeRecall={base['ExtremeRecall']:.4f}"
    )
    lines.append("")
    lines.append("[최종 Rule1 + Rule2]")
    lines.append(
        f"TP={final['TP']}, FN={final['FN']}, FP={final['FP']}, TN={final['TN']}"
    )
    lines.append(
        f"Recall={final['Recall']:.4f}, Precision={final['Precision']:.4f}, "
        f"F1={final['F1']:.4f}, ExtremeRecall={final['ExtremeRecall']:.4f}"
    )
    lines.append(
        f"Rule2 추가 Miss 포착={int((r2['실제피크_180']).sum())}, "
        f"추가 False Alarm={int((~r2['실제피크_180']).sum())}"
    )
    lines.append("")
    lines.append("[Selection 대비]")
    lines.append(
        f"Recall 변화={final['Recall'] - SELECTION_REFERENCE['Recall']:+.4f}"
    )
    lines.append(
        f"Precision 변화={final['Precision'] - SELECTION_REFERENCE['Precision']:+.4f}"
    )
    lines.append(
        f"F1 변화={final['F1'] - SELECTION_REFERENCE['F1']:+.4f}"
    )
    lines.append(
        f"ExtremeRecall 변화={final['ExtremeRecall'] - SELECTION_REFERENCE['ExtremeRecall']:+.4f}"
    )
    lines.append("")
    lines.append("[단계형 경보]")
    for _, r in stages.iterrows():
        if r["발생횟수"] == 0:
            lines.append(f"- {r['경보등급']}: 발생 0회")
        else:
            lines.append(
                f"- {r['경보등급']}: n={int(r['발생횟수'])}, "
                f"actual mean={r['실제전력_평균']:.2f}kW, "
                f"P(actual>=180)={r['실제180이상_비율']:.3f}, "
                f"P(actual>=185)={r['실제185이상_비율']:.3f}"
            )

    lines.append("")
    lines.append("[단계 순서 타당성]")
    for k, v in checks.items():
        lines.append(f"- {k}: {v}")

    lines.append("")
    lines.append("[해석 원칙]")
    lines.append("- FINAL 결과가 나쁘더라도 177.5/178/16~19/185 또는 모델 피처를 다시 조정하지 않는다.")
    lines.append("- FINAL은 selection에서 동결한 체계의 일반화 성능을 보고하는 검증용이다.")
    lines.append("- 성능 차이는 그대로 보고하고, 원인은 Miss/False Alarm 상세에서 해석한다.")
    lines.append("- 이 검증이 끝나면 A+B 운영 통합 단계로 넘어간다.")

    (outdir / "00_final_summary.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return {
        "primary_n": len(g),
        "base": base,
        "final": final,
        "rule2_add_tp": int((r2["실제피크_180"]).sum()),
        "rule2_add_fp": int((~r2["실제피크_180"]).sum()),
        "stage_checks": checks,
    }


# ============================================================
# 7. 실행
# ============================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        required=True,
        help="okm_전처리완료_2021.xlsx 경로",
    )
    p.add_argument(
        "--outdir",
        default="../results/B_alarm_rerun",
    )
    p.add_argument(
        "--confirm",
        required=True,
        help='반드시 "FINAL_FROZEN" 입력',
    )
    args = p.parse_args()

    if args.confirm != "FINAL_FROZEN":
        raise SystemExit(
            '중단: 규칙·모델 동결 후 --confirm FINAL_FROZEN 으로 실행하세요.'
        )

    outdir = Path(args.outdir)
    lock_path = outdir / "FINAL_RUN_COMPLETED.lock"

    if lock_path.exists():
        raise SystemExit(
            "중단: 이 결과 폴더에는 이미 FINAL 1회 검증 완료 LOCK이 있습니다.\n"
            "FINAL 결과를 보고 재튜닝/재실행하지 마세요."
        )

    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("B 경보 FINAL 1회 검증을 시작합니다.")
    print("이 실행 이후 경보 규칙/threshold/피처를 수정하지 않습니다.")
    print("=" * 72)

    _, usable, copy_days = load_and_prepare(Path(args.input))

    print(f"복사일 수: {len(copy_days)}")
    print("FINAL B 예측 생성 중...")

    pred = run_final_b_predictions(usable, copy_days)
    pred = apply_frozen_alarm(pred)

    result = save_results(pred, outdir)

    # 성공한 뒤에만 LOCK 생성
    lock = {
        "status": "FINAL_RUN_COMPLETED",
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(Path(args.input)),
        "outdir": str(outdir),
        "frozen_model": "LGB_PeakW_Q65",
        "frozen_rule1_tau": RULE1_TAU,
        "frozen_rule2_roll8_threshold": RULE2_ROLL8_TH,
        "frozen_rule2_hours": [RULE2_HOUR_START, RULE2_HOUR_END],
        "frozen_very_danger_threshold": VERY_DANGER_PRED_TH,
    }
    lock_path.write_text(
        json.dumps(lock, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 업로드 편의를 위한 zip
    zip_base = outdir.parent / (outdir.name + "_zip")
    zip_path = shutil.make_archive(
        str(zip_base),
        "zip",
        root_dir=outdir,
    )

    print("")
    print("=" * 72)
    print("FINAL 1회 검증 완료")
    print("=" * 72)
    print(
        f"최종 Rule1+2: TP={result['final']['TP']}, "
        f"FN={result['final']['FN']}, "
        f"FP={result['final']['FP']}, "
        f"Recall={result['final']['Recall']:.4f}, "
        f"Precision={result['final']['Precision']:.4f}, "
        f"F1={result['final']['F1']:.4f}, "
        f"ExtremeRecall={result['final']['ExtremeRecall']:.4f}"
    )
    print(
        f"Rule2 추가포착={result['rule2_add_tp']}, "
        f"추가 False Alarm={result['rule2_add_fp']}"
    )
    print("")
    print("결과 폴더:", outdir.resolve())
    print("결과 ZIP:", Path(zip_path).resolve())
    print("")
    print("우선 확인할 파일:")
    print("  1) 00_final_summary.txt")
    print("  2) 02_final_alarm_performance.csv")
    print("  3) 04_final_stage_risk.csv")
    print("  4) 06_select_vs_final.csv")
    print("  5) 07_final_miss.csv")
    print("  6) 10_final_weekly.csv")
    print("")
    print("※ 이 결과를 보고 threshold를 다시 바꾸지 말고 A+B 통합으로 진행하세요.")


if __name__ == "__main__":
    main()

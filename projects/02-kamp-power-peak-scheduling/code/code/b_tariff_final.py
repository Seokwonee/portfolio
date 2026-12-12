# -*- coding: utf-8 -*-
"""
b_tariff_final.py
=================

B 모듈 요금연동 최종 후처리 코드.

핵심 원칙
---------
1) 기존 B 예측모델 / Rule1 / Rule2 / 4단계 경보는 변경하지 않는다.
2) delta_B = 0 으로 고정한다.
3) 기존 B 위에 아래 경제적 해석층만 추가한다.
   - T 초과위험 = (B 예측값 > 현재 관리상한 T)
   - R 갱신위험 = (B 예측값 > 현재 요금기준선 R)
4) T는 A 모듈이 사용하는 현재 관리상한을 입력받는다.
5) R은 A와 공통으로 사용하는 R_actual_daily.csv를 읽는다.

입력 예시
---------
A) Selection 예측에 적용
python b_tariff_final.py \
    --predictions "../results/B_tariff/select/B_select_predictions.csv" \
    --r-daily "R_actual_daily.csv" \
    --T 210 \
    --outdir "../results/B_tariff/select_rerun"

B) 공식 FINAL B 결과에 적용
python b_tariff_final.py \
    --predictions "../results/B_alarm/01_final_pred_alarm_detail.csv" \
    --r-daily "R_actual_daily.csv" \
    --T 210 \
    --outdir "../results/B_tariff/final_rerun"

C) 날짜별 T가 따로 정해져 있을 때
python b_tariff_final.py \
    --predictions "../results/B_alarm/01_final_pred_alarm_detail.csv" \
    --r-daily "R_actual_daily.csv" \
    --t-schedule "T_schedule.csv" \
    --outdir "../results/B_tariff/final_rerun"

T_schedule.csv 형식
-------------------
날짜,T
2021-08-30,215
2021-08-31,215
2021-09-01,210
...

주의
----
- 이 코드는 B 모델을 재학습하지 않는다.
- FINAL 결과를 보고 threshold를 다시 조정하지 않는다.
- T/R 위험은 '추가 해석층'이며 기존 B 경보 성능지표와 구분하여 보고한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# 0. 동결 B 경보 설정 — 수정하지 않음
# ============================================================

RULE1_TAU = 177.5
RULE2_ROLL8_TH = 178.0
RULE2_HOUR_START = 16
RULE2_HOUR_END = 19
VERY_DANGER_TH = 185.0

# 민감도 검증 결과에 따라 최종 고정
DELTA_B = 0.0


# ============================================================
# 1. 유틸
# ============================================================

def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float).ne(0)
    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y", "t"])
    )


def normalize_date(s: pd.Series) -> pd.Series:
    """YYYYMMDD / YYYY-MM-DD / Timestamp를 모두 YYYY-MM-DD로 통일."""
    raw = s.astype(str).str.strip()

    # 먼저 일반 파싱
    out = pd.to_datetime(raw, errors="coerce")

    # YYYYMMDD 숫자 문자열 보완
    bad = out.isna()
    if bad.any():
        out.loc[bad] = pd.to_datetime(
            raw.loc[bad].str.replace(r"\.0$", "", regex=True),
            format="%Y%m%d",
            errors="coerce",
        )

    if out.isna().any():
        ex = raw.loc[out.isna()].head(5).tolist()
        raise ValueError(f"날짜 파싱 실패 예시: {ex}")

    return out.dt.strftime("%Y-%m-%d")


def safe_div(a, b):
    return np.nan if b == 0 else a / b


# ============================================================
# 2. 기존 B 동결 경보 유지/복원
# ============================================================

def ensure_frozen_b_alarm(df: pd.DataFrame) -> pd.DataFrame:
    """
    공식 FINAL 상세처럼 이미 Rule1/Rule2/경보단계가 있으면 그대로 유지한다.
    Selection 예측처럼 없는 경우 동결 규칙으로 동일하게 복원한다.
    """
    out = df.copy()

    required = ["pred", "시간"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"예측 파일에 필요한 컬럼이 없습니다: {missing}")

    out["pred"] = pd.to_numeric(out["pred"], errors="coerce")
    out["시간"] = pd.to_numeric(out["시간"], errors="coerce")
    if out["pred"].isna().any():
        raise ValueError("pred에 숫자가 아닌 값/결측이 있습니다.")

    # 이미 공식 FINAL 경보가 있으면 경보단계 자체는 절대 다시 바꾸지 않음
    if {"Rule1", "Rule2", "경보단계", "경보등급"}.issubset(out.columns):
        out["Rule1"] = as_bool(out["Rule1"])
        out["Rule2"] = as_bool(out["Rule2"])
        out["경보단계"] = pd.to_numeric(out["경보단계"], errors="raise").astype(int)
        return out

    # Selection 예측 등: 동결된 Rule1/Rule2를 동일하게 복원
    if "B_power_roll8_mean" not in out.columns:
        raise ValueError(
            "기존 B 경보를 복원하려면 B_power_roll8_mean 컬럼이 필요합니다."
        )

    roll8 = pd.to_numeric(out["B_power_roll8_mean"], errors="coerce")
    pred = out["pred"]
    hour = out["시간"].astype(int)

    rule1 = pred >= RULE1_TAU
    rule2 = (
        (pred < RULE1_TAU)
        & (roll8 >= RULE2_ROLL8_TH)
        & (hour >= RULE2_HOUR_START)
        & (hour <= RULE2_HOUR_END)
    )

    stage = np.select(
        [
            pred >= VERY_DANGER_TH,
            pred >= RULE1_TAU,
            rule2,
        ],
        [3, 2, 1],
        default=0,
    ).astype(int)

    out["Rule1"] = rule1
    out["Rule2"] = rule2
    out["최종경보"] = rule1 | rule2
    out["경보단계"] = stage
    out["경보등급"] = pd.Series(stage, index=out.index).map(
        {0: "정상", 1: "주의", 2: "위험", 3: "매우 위험"}
    )

    return out


# ============================================================
# 3. 날짜 / R / T 결합
# ============================================================

def add_date_key(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "date" in out.columns:
        out["날짜_key"] = normalize_date(out["date"])
    elif "날짜" in out.columns:
        out["날짜_key"] = normalize_date(out["날짜"])
    elif "ts" in out.columns:
        out["날짜_key"] = normalize_date(out["ts"])
    else:
        raise ValueError("예측 파일에 date / 날짜 / ts 중 하나가 필요합니다.")

    if "ts" not in out.columns:
        out["ts"] = (
            pd.to_datetime(out["날짜_key"])
            + pd.to_timedelta(out["시간"].astype(int), unit="h")
        )
    else:
        out["ts"] = pd.to_datetime(out["ts"], errors="coerce")

    return out


def attach_R(df: pd.DataFrame, r_path: Path) -> pd.DataFrame:
    if not r_path.exists():
        raise FileNotFoundError(f"R 파일이 없습니다: {r_path}")

    r = pd.read_csv(r_path)
    required = ["날짜", "기준선R"]
    missing = [c for c in required if c not in r.columns]
    if missing:
        raise ValueError(f"R 파일에 필요한 컬럼이 없습니다: {missing}")

    r = r.copy()
    r["날짜_key"] = normalize_date(r["날짜"])
    r["기준선R"] = pd.to_numeric(r["기준선R"], errors="coerce")

    if r["날짜_key"].duplicated().any():
        dup = r.loc[r["날짜_key"].duplicated(), "날짜_key"].head().tolist()
        raise ValueError(f"R 파일에 날짜 중복이 있습니다: {dup}")

    mapping = r.set_index("날짜_key")["기준선R"]
    out = df.copy()
    out["현재_요금기준선_R"] = out["날짜_key"].map(mapping)

    miss = out["현재_요금기준선_R"].isna()
    if miss.any():
        dates = sorted(out.loc[miss, "날짜_key"].unique())[:10]
        raise ValueError(
            "예측 날짜 중 R이 없는 날짜가 있습니다. "
            f"예시: {dates}"
        )

    return out


def attach_T(
    df: pd.DataFrame,
    fixed_T: float | None,
    schedule_path: Path | None,
) -> pd.DataFrame:
    out = df.copy()

    if schedule_path is not None:
        if not schedule_path.exists():
            raise FileNotFoundError(f"T schedule 파일이 없습니다: {schedule_path}")

        t = pd.read_csv(schedule_path)
        required = ["날짜", "T"]
        missing = [c for c in required if c not in t.columns]
        if missing:
            raise ValueError(f"T schedule에 필요한 컬럼이 없습니다: {missing}")

        t["날짜_key"] = normalize_date(t["날짜"])
        t["T"] = pd.to_numeric(t["T"], errors="coerce")

        if t["날짜_key"].duplicated().any():
            raise ValueError("T schedule에 날짜 중복이 있습니다.")

        mapping = t.set_index("날짜_key")["T"]
        out["현재_관리상한_T"] = out["날짜_key"].map(mapping)

        if out["현재_관리상한_T"].isna().any():
            dates = sorted(
                out.loc[out["현재_관리상한_T"].isna(), "날짜_key"].unique()
            )[:10]
            raise ValueError(f"T schedule에 없는 예측 날짜가 있습니다: {dates}")

    elif fixed_T is not None:
        out["현재_관리상한_T"] = float(fixed_T)

    else:
        raise ValueError(
            "현재 관리상한 T를 지정해야 합니다. "
            "--T 210 또는 --t-schedule T_schedule.csv 를 사용하세요."
        )

    return out


# ============================================================
# 4. 최종 요금연동 해석층 — delta_B = 0
# ============================================================

def add_tariff_layer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    pred = out["pred"].astype(float)
    T = out["현재_관리상한_T"].astype(float)
    R = out["현재_요금기준선_R"].astype(float)

    # 최종 채택: delta_B = 0
    out["delta_B"] = DELTA_B

    out["T_초과위험"] = pred > T
    out["R_갱신위험"] = pred > R

    # 양수면 아직 기준선 아래, 음수면 초과 예측
    out["T_여유_kW"] = T - pred
    out["R_여유_kW"] = R - pred

    out["T_예상초과_kW"] = np.maximum(0.0, pred - T)
    out["R_예상초과_kW"] = np.maximum(0.0, pred - R)

    # 실제값이 있는 파일은 사후 검증용 열도 추가.
    # 운영 시 판단에는 사용하지 않는다.
    if "최대15분" in out.columns:
        actual = pd.to_numeric(out["최대15분"], errors="coerce")
        out["실제_T초과"] = actual > T
        out["실제_R갱신"] = actual > R

    # A 재최적화 연계용 우선순위
    # 3: R 갱신 위험 (경제적 최우선)
    # 2: T 초과 위험
    # 1: 기존 B 매우 위험
    # 0: 위 조건 없음
    stage = pd.to_numeric(out["경보단계"], errors="coerce").fillna(0).astype(int)
    priority = np.select(
        [
            out["R_갱신위험"],
            out["T_초과위험"],
            stage >= 3,
        ],
        [3, 2, 1],
        default=0,
    ).astype(int)

    out["재최적화_우선순위"] = priority
    out["A_재최적화_검토"] = priority > 0

    def message(row):
        stage_name = str(row.get("경보등급", ""))
        if bool(row["R_갱신위험"]):
            return (
                f"[{stage_name}] 요금기준선 R 갱신 위험: "
                f"예측 {row['pred']:.1f}kW > R {row['현재_요금기준선_R']:.1f}kW. "
                "잔여 생산계획 재최적화 최우선 검토."
            )
        if bool(row["T_초과위험"]):
            return (
                f"[{stage_name}] 관리상한 T 초과 위험: "
                f"예측 {row['pred']:.1f}kW > T {row['현재_관리상한_T']:.1f}kW. "
                "잔여 생산계획 재조정 검토."
            )
        if int(row["경보단계"]) >= 3:
            return (
                f"[{stage_name}] 운영상 매우 위험. "
                "현재 예측은 T/R 직접 초과는 아니지만 부하분산 및 재조정 준비."
            )
        if int(row["경보단계"]) == 2:
            return (
                f"[{stage_name}] 운영상 피크 위험. "
                "T/R 직접 초과 예측은 없음."
            )
        if int(row["경보단계"]) == 1:
            return (
                f"[{stage_name}] 지속 고전력 패턴 주의. "
                "T/R 직접 초과 예측은 없음."
            )
        return (
            f"[{stage_name}] 현재 B 경보 및 T/R 직접 초과 예측 없음. "
            "기존 운영 유지 및 모니터링."
        )

    out["통합_운영메시지"] = out.apply(message, axis=1)

    return out


# ============================================================
# 5. 요약
# ============================================================

def make_hourly_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "ts", "날짜_key", "시간",
        "최대15분", "pred",
        "경보단계", "경보등급",
        "Rule1", "Rule2",
        "현재_관리상한_T", "현재_요금기준선_R",
        "delta_B",
        "T_초과위험", "R_갱신위험",
        "T_여유_kW", "R_여유_kW",
        "T_예상초과_kW", "R_예상초과_kW",
        "재최적화_우선순위", "A_재최적화_검토",
        "통합_운영메시지",
    ]
    for c in ["실제_T초과", "실제_R갱신"]:
        if c in df.columns:
            cols.append(c)

    return df[[c for c in cols if c in df.columns]].copy()


def make_daily_summary(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "최대15분" in work.columns:
        work["최대15분"] = pd.to_numeric(work["최대15분"], errors="coerce")

    agg = {
        "pred": "max",
        "현재_관리상한_T": "first",
        "현재_요금기준선_R": "first",
        "T_초과위험": "max",
        "R_갱신위험": "max",
        "T_예상초과_kW": "max",
        "R_예상초과_kW": "max",
        "경보단계": "max",
        "A_재최적화_검토": "max",
    }
    if "최대15분" in work.columns:
        agg["최대15분"] = "max"
    if "실제_T초과" in work.columns:
        agg["실제_T초과"] = "max"
    if "실제_R갱신" in work.columns:
        agg["실제_R갱신"] = "max"

    out = work.groupby("날짜_key", as_index=False).agg(agg)
    out = out.rename(columns={
        "날짜_key": "날짜",
        "pred": "B_일최대예측",
        "최대15분": "실측_일최대",
        "경보단계": "일최고_경보단계",
    })
    return out


def confusion_summary(df: pd.DataFrame, pred_col: str, actual_col: str) -> dict:
    if actual_col not in df.columns:
        return {}

    y = as_bool(df[actual_col])
    p = as_bool(df[pred_col])

    tp = int((y & p).sum())
    fn = int((y & ~p).sum())
    fp = int((~y & p).sum())
    tn = int((~y & ~p).sum())

    recall = safe_div(tp, tp + fn)
    precision = safe_div(tp, tp + fp)
    f1 = (
        np.nan
        if pd.isna(recall) or pd.isna(precision) or recall + precision == 0
        else 2 * recall * precision / (recall + precision)
    )

    return {
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "Recall": recall, "Precision": precision, "F1": f1,
    }


def write_text_summary(df: pd.DataFrame, out_path: Path):
    lines = [
        "B 요금연동 최종 코드 실행 요약",
        "=" * 72,
        "",
        "[고정 원칙]",
        "- 기존 B 모델 / Rule1 / Rule2 / 4단계 경보: 변경 없음",
        f"- delta_B = {DELTA_B:.0f} kW",
        "- T 초과위험 = B_pred > T",
        "- R 갱신위험 = B_pred > R",
        "",
        "[입력 기준]",
        f"- 행 수: {len(df)}",
        f"- 기간: {df['날짜_key'].min()} ~ {df['날짜_key'].max()}",
        f"- T 값: {sorted(df['현재_관리상한_T'].dropna().unique().tolist())}",
        f"- R 범위: {df['현재_요금기준선_R'].min():.1f} ~ {df['현재_요금기준선_R'].max():.1f} kW",
        "",
        "[시간단위 위험 건수]",
        f"- 기존 B 매우 위험(단계 3): {(df['경보단계'] >= 3).sum()}건",
        f"- T 초과위험: {df['T_초과위험'].sum()}건",
        f"- R 갱신위험: {df['R_갱신위험'].sum()}건",
        f"- A 재최적화 검토: {df['A_재최적화_검토'].sum()}건",
    ]

    tperf = confusion_summary(df, "T_초과위험", "실제_T초과")
    if tperf:
        lines += [
            "",
            "[T 초과위험 사후 검증 — 실제값이 있는 경우]",
            f"- TP={tperf['TP']}, FN={tperf['FN']}, FP={tperf['FP']}, TN={tperf['TN']}",
            f"- Recall={tperf['Recall']:.4f}" if not pd.isna(tperf["Recall"]) else "- Recall=NA",
            f"- Precision={tperf['Precision']:.4f}" if not pd.isna(tperf["Precision"]) else "- Precision=NA",
            f"- F1={tperf['F1']:.4f}" if not pd.isna(tperf["F1"]) else "- F1=NA",
            "- 이 값은 경제층 자체의 참고 검증이며 기존 B 경보 성능과 혼동하지 않음.",
        ]

    rperf = confusion_summary(df, "R_갱신위험", "실제_R갱신")
    if rperf:
        lines += [
            "",
            "[R 갱신위험 사후 검증 — 실제값이 있는 경우]",
            f"- TP={rperf['TP']}, FN={rperf['FN']}, FP={rperf['FP']}, TN={rperf['TN']}",
        ]
        if int(as_bool(df["실제_R갱신"]).sum()) == 0:
            lines += [
                "- 실제 R 갱신 사례가 0건이므로 Recall/Precision으로 성능을 주장하지 않음."
            ]
        else:
            lines += [
                f"- Recall={rperf['Recall']:.4f}" if not pd.isna(rperf["Recall"]) else "- Recall=NA",
                f"- Precision={rperf['Precision']:.4f}" if not pd.isna(rperf["Precision"]) else "- Precision=NA",
                f"- F1={rperf['F1']:.4f}" if not pd.isna(rperf["F1"]) else "- F1=NA",
            ]

    lines += [
        "",
        "[해석]",
        "- 기존 B 4단계 경보 = 운영상 고피크 안전망",
        "- T 초과위험 = A가 정한 관리상한 직접 초과 여부",
        "- R 갱신위험 = 현재 요금적용전력 기준 갱신 가능성",
        "- R 갱신위험이 가장 높은 재최적화 우선순위로 설정됨.",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# 6. 실행
# ============================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--predictions",
        required=True,
        help="B 예측 CSV. Selection 예측 또는 공식 FINAL 상세 CSV",
    )
    p.add_argument(
        "--r-daily",
        required=True,
        help="A와 공통으로 사용하는 R_actual_daily.csv",
    )

    tg = p.add_mutually_exclusive_group(required=True)
    tg.add_argument(
        "--T",
        type=float,
        help="현재 고정 관리상한 T (예: 210)",
    )
    tg.add_argument(
        "--t-schedule",
        help="날짜별 T schedule CSV (컬럼: 날짜,T)",
    )

    p.add_argument(
        "--outdir",
        default="B_tariff_final",
        help="출력 폴더",
    )
    args = p.parse_args()

    pred_path = Path(args.predictions)
    r_path = Path(args.r_daily)
    t_schedule = Path(args.t_schedule) if args.t_schedule else None
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not pred_path.exists():
        raise FileNotFoundError(f"예측 파일이 없습니다: {pred_path}")

    df = pd.read_csv(pred_path)
    df = add_date_key(df)
    df = ensure_frozen_b_alarm(df)
    df = attach_R(df, r_path)
    df = attach_T(df, args.T, t_schedule)
    df = add_tariff_layer(df)

    # 전체 상세
    df.to_csv(
        outdir / "01_detail.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 보고/운영용 간결 상세
    hourly = make_hourly_summary(df)
    hourly.to_csv(
        outdir / "02_operation_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 일별 요약
    daily = make_daily_summary(df)
    daily.to_csv(
        outdir / "03_daily.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 우선순위 높은 행만
    action = hourly[hourly["A_재최적화_검토"]].copy()
    action.to_csv(
        outdir / "04_reopt_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    write_text_summary(df, outdir / "00_run_summary.txt")

    print((outdir / "00_run_summary.txt").read_text(encoding="utf-8"))
    print("\n생성 파일")
    for f in sorted(outdir.iterdir()):
        print(" -", f)


if __name__ == "__main__":
    main()

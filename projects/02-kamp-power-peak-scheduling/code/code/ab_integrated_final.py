# -*- coding: utf-8 -*-
"""
ab_integrated_final.py
======================
A+B 폐루프 통합 운영 최종본 (T=210kW, delta_A=20kW, delta_B=0kW)
[v3 수정] A 모델을 재호 v3 동결 모델(3시드 분위수 앙상블)로 통일, B 주차 모델을 선택·최종 전 주에 대해 생성,
           생산량 결측일(DayProblem 불가)은 건너뜀

핵심 운영정책
-------------
1) D-1 A 예방 최적화
   - A 관리상한 T_cap = 210 kW
   - A 안전마진 delta_A = 20 kW
   - 예측일 최대 + delta_A > T_cap 일 때만 Beam Search 실행
   - A 목적함수: 기존 peak+이동+인건비 + BIG*max(0, peak+delta_A-T_cap)

2) D-day B 감시
   - 기존 B 모델/Rule1/Rule2/4단계 경보는 그대로 유지
   - delta_B = 0
   - T 위험: B_pred > T_cap
   - R 위험: B_pred > 당일 요금기준선 R

3) 긴급 A 재최적화
   - 트리거 우선순위: R 위험 > T 위험 > B 매우위험
   - 하루 최대 1회 '시도' (후보가 거절되어도 당일 추가 시도 없음)
   - 이미 지난 시간은 고정하고 현재 시각 이후만 조정
   - 다음 3개 안전게이트를 모두 만족할 때만 적용
       a. A 잔여 최대예측피크 감소
       b. A 잔여 180kW 이상 시간 수 비증가
       c. 현재 시각 B 위험예측 비악화

주의
----
- A/B 통합 피크저감 결과는 실제 개입 실측이 아니라 모델 기반 반사실(counterfactual) 시뮬레이션이다.
- B의 독립 FINAL 경보성능과 A/B 반사실 저감효과는 서로 다른 성격의 결과다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
A_DIR = ROOT  # v3: 모든 모듈을 한 폴더(code/)에 둠
sys.path.insert(0, str(ROOT))

import sched_core as sc
import b_stage7_final_once as bf

# ------------------------------------------------------------------
# 최종 동결 운영설정
# ------------------------------------------------------------------
FINAL_START = pd.Timestamp("2021-08-30")
FINAL_END = pd.Timestamp("2021-09-14")

T_CAP = 210.0
DELTA_A = 20.0
DELTA_B = 0.0
BIG = 50.0

MAX_EMERGENCY_REOPT_ATTEMPTS_PER_DAY = 1
ACTION_DELAY_HOURS = 0  # 정각 경보 후 해당 시간부터 조정 가능하다는 운영 가정
HIGH_PEAK_TH = 180.0

A_CFG = sc.Config(
    W=2,
    budget=0.20,
    cap_q=0.95,
    max_new_active=2,
    max_off=2,
    lam_move=0.05,
    lam_labor=0.05,
)

R_PATH = ROOT / "R_actual_daily.csv"


# ------------------------------------------------------------------
# A: 팀 최종 요금연동 목적함수
# ------------------------------------------------------------------
class TariffDayProblem(sc.DayProblem):
    T_cap = T_CAP
    delta_a = DELTA_A

    def objective(self, peak, Y):
        base = super().objective(peak, Y)
        tariff_penalty = BIG * max(0.0, peak + self.delta_a - self.T_cap)
        return base + tariff_penalty


def beam_from(P, Y0, width=20, depth=8, start_hour=0):
    """기존 Beam Search를 현재 계획 Y0에서 시작하고, start_hour 이전은 완전히 고정."""
    Y0 = Y0.copy()
    (J0, p0), = P.evaluate([Y0])
    beam_ = [(J0, Y0, p0)]
    best = beam_[0]

    for _ in range(depth):
        cands, seen = [], set()
        for _, Y, p in beam_:
            q = P.q_of(Y)
            src_hours = [
                int(h) for h in np.argsort(-p)[:4]
                if q[h] > 1e-9 and h >= start_hour
            ]
            for t1 in src_hours:
                for s in np.nonzero(Y[:, t1] > 1e-9)[0]:
                    for t2 in np.nonzero(P.allowed[s])[0]:
                        if t2 == t1 or t2 < start_hour or p[t2] >= p[t1]:
                            continue
                        head = P.cap[t2] - q[t2]
                        if head <= 1:
                            continue
                        for f in (0.5, 1.0):
                            a = min(Y[s, t1] * f, head)
                            if a < 1:
                                continue
                            Z = Y.copy()
                            Z[s, t1] -= a
                            Z[s, t2] += a

                            # 이미 지난 시간은 절대 변경하지 않음
                            if start_hour > 0 and not np.allclose(
                                Z[:, :start_hour], Y[:, :start_hour], atol=1e-9
                            ):
                                continue

                            if P.feasible(Z):
                                key = tuple(np.round(P.q_of(Z), 3))
                                if key not in seen:
                                    seen.add(key)
                                    cands.append(Z)

        if not cands:
            break

        res = P.evaluate(cands)
        order = np.argsort([r[0] for r in res])[:width]
        beam_ = [(res[i][0], cands[i], res[i][1]) for i in order]
        if beam_[0][0] < best[0]:
            best = beam_[0]

    return best[1]


# ------------------------------------------------------------------
# B: 동결 모델 재학습(주차별) + 동결 경보
# ------------------------------------------------------------------
WEEKS = []


def get_b_models(usable, copy_days):
    models = {}
    for ws in WEEKS:
        tr = usable[(usable["ts"] < ws) & (~usable["date"].isin(copy_days))].copy()
        ensemble = []
        for seed in bf.SEEDS:
            yy = tr[bf.TARGET].to_numpy(float)
            weight = np.ones(len(tr), dtype=float)
            weight[yy >= bf.PEAK_TH] = bf.PEAK_SAMPLE_WEIGHT
            weight[yy >= bf.EXT_TH] = bf.EXTREME_SAMPLE_WEIGHT
            params = dict(bf.LGB_PARAMS)
            params.update(
                objective="quantile",
                alpha=bf.QUANTILE_ALPHA,
                random_state=seed,
            )
            model = lgb.LGBMRegressor(**params).fit(
                tr[bf.FINAL_B], tr[bf.TARGET], sample_weight=weight
            )
            ensemble.append(model)
        models[pd.Timestamp(ws)] = ensemble
    return models


def week_start(ts):
    """A와 같은 주 컷오프(선택·최종 채점 주 시작일, 9/13~14는 9/6 주)."""
    return pd.Timestamp(sc.cutoff(pd.Timestamp(ts).normalize()))


def b_row(static_row, q, h, power_hist, plan_hist, ts):
    ts = pd.Timestamp(ts)
    prev_ts = ts - pd.Timedelta(hours=1)
    prev_plan = plan_hist.get(prev_ts, np.nan) if h == 0 else q[h - 1]
    next_plan = np.nan if h == 23 else q[h + 1]
    total = float(np.nansum(q))
    p1 = power_hist.get(ts - pd.Timedelta(hours=1), np.nan)
    p2 = power_hist.get(ts - pd.Timedelta(hours=2), np.nan)

    same = [power_hist.get(ts - pd.Timedelta(days=d), np.nan) for d in (7, 14, 21, 28)]
    same_s = pd.Series(same, dtype=float)
    q75 = float(same_s.quantile(0.75)) if same_s.notna().any() else np.nan

    fmap = {
        "시간": h,
        "월": ts.month,
        "생산량": q[h],
        "계획_전1h": prev_plan,
        "계획_후1h": next_plan,
        "일계획합": total,
        "계획가동상태": float(total > 0),
        "기온": static_row["기온"],
        "일최고기온": static_row["일최고기온"],
        "습도": static_row["습도"],
        "풍속": static_row["풍속"],
        "시간당강수량": static_row["시간당강수량"],
        "전력_1h전": p1,
        "전력_2h전": p2,
        "B_hour_cos": np.cos(2 * np.pi * h / 24),
        "B_power_weekhour4_q75": q75,
    }
    return pd.DataFrame([[fmap[c] for c in bf.FINAL_B]], columns=bf.FINAL_B)


def alarm(pred, roll8, hour):
    r1 = pred >= bf.RULE1_TAU
    r2 = (
        (not r1)
        and (not pd.isna(roll8))
        and roll8 >= bf.RULE2_ROLL8_TH
        and bf.RULE2_HOUR_START <= hour <= bf.RULE2_HOUR_END
    )
    if pred >= bf.VERY_DANGER_PRED_TH:
        stage = 3
    elif pred >= bf.RULE1_TAU:
        stage = 2
    elif r2:
        stage = 1
    else:
        stage = 0
    return r1, r2, stage


# ------------------------------------------------------------------
# R 공통 기준선
# ------------------------------------------------------------------
def load_r_map(path=R_PATH):
    r = pd.read_csv(path)
    if not {"날짜", "기준선R"}.issubset(r.columns):
        raise ValueError("R_actual_daily.csv에는 '날짜', '기준선R' 컬럼이 필요합니다.")
    r["날짜"] = pd.to_datetime(r["날짜"])
    return dict(zip(r["날짜"], r["기준선R"].astype(float)))


# ------------------------------------------------------------------
# 통합 시뮬레이션
# ------------------------------------------------------------------
def main(out=None, start=FINAL_START, end=FINAL_END):
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if out is None:
        out = ROOT / "results_AB"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    r_map = load_r_map()

    # B 준비 데이터 + 주차별 동결 모델
    df, usable, copy_days = bf.load_and_prepare(ROOT / "okm_clean_2021.xlsx")
    days = [d for d in sorted(r_map) if start <= d <= end]
    WEEKS[:] = sorted({week_start(d) for d in days})
    bmodels = get_b_models(usable, copy_days)
    skipped = []
    static = df.set_index("ts")

    # 실제 운영이라면 개입 후 계측값이 입력된다.
    # 과거 데이터 시뮬레이션에서는 모델 기반 반사실 값을 그 대용으로 사용한다.
    power_hist = {
        pd.Timestamp(r.ts): (
            float(r.최대15분_래그용) if pd.notna(r.최대15분_래그용) else np.nan
        )
        for r in df.itertuples()
    }
    plan_hist = {
        pd.Timestamp(r.ts): (float(r.생산량) if pd.notna(r.생산량) else np.nan)
        for r in df.itertuples()
    }

    detail_rows = []
    day_rows = []
    attempt_rows = []

    for day in days:
        R_day = float(r_map[day])

        # ---------------- A 예방 최적화 ----------------
        try:
            P = TariffDayProblem(day, A_CFG)
        except (ValueError, AssertionError) as e:
            skipped.append((day.date(), str(e)))
            continue
        baseY = P.Y0.copy()
        base_pred = P.base_pred.copy()
        a_prevention_trigger = bool(base_pred.max() + DELTA_A > T_CAP)
        if a_prevention_trigger:
            YA = beam_from(P, baseY, start_hour=0)
        else:
            YA = baseY.copy()

        qA = P.q_of(YA)
        predA = P.predict_q(qA[None])[0]
        cfA = P.actual + (predA - base_pred)

        # 당일 B가 사용할 현재 계획
        Y = YA.copy()
        q = qA.copy()
        current_apred = predA.copy()

        reopt_attempts = 0
        reopt_accepted = 0
        blocked_signals = 0

        # ---------------- 당일 B 감시 ----------------
        for h in range(24):
            ts = day + pd.Timedelta(hours=h)
            if ts not in static.index:
                continue

            srow = static.loc[ts]
            is_usable = bool(srow["시간단위_학습사용"] == 1) and pd.notna(srow[bf.TARGET])

            recent = [power_hist.get(ts - pd.Timedelta(hours=k), np.nan) for k in range(1, 9)]
            recent_s = pd.Series(recent, dtype=float)
            roll8 = float(recent_s.mean()) if recent_s.notna().any() else np.nan

            pred_before = np.nan
            pred_after = np.nan
            r1 = r2 = False
            stage = 0
            t_risk = False
            r_risk = False
            priority = 0
            reason = "none"
            attempt = False
            accepted = False
            daily_lock = reopt_attempts >= MAX_EMERGENCY_REOPT_ATTEMPTS_PER_DAY
            candidate_b = np.nan
            old_peak = new_peak = np.nan
            old_exc = new_exc = np.nan
            reduction = np.nan
            gate_peak = gate_high = gate_b = False

            if is_usable:
                X = b_row(srow, q, h, power_hist, plan_hist, ts)
                models = bmodels[week_start(ts)]
                pred_before = float(np.mean([m.predict(X)[0] for m in models]))
                r1, r2, stage = alarm(pred_before, roll8, h)

                # delta_B=0: 직접 비교
                t_risk = bool(pred_before + DELTA_B > T_CAP)
                r_risk = bool(pred_before + DELTA_B > R_day)

                if r_risk:
                    priority, reason = 3, "R_risk"
                elif t_risk:
                    priority, reason = 2, "T_risk"
                elif stage == 3:
                    priority, reason = 1, "B_very_danger"

                has_signal = priority > 0
                start_h = h + ACTION_DELAY_HOURS

                if has_signal and reopt_attempts < MAX_EMERGENCY_REOPT_ATTEMPTS_PER_DAY and start_h <= 23:
                    attempt = True
                    reopt_attempts += 1  # 후보가 거절되어도 당일 1회 시도 소진

                    old_peak = float(current_apred[start_h:].max())
                    old_exc = int((current_apred[start_h:] >= HIGH_PEAK_TH).sum())

                    Z = beam_from(P, Y, start_hour=start_h)
                    newq = P.q_of(Z)
                    newpred = P.predict_q(newq[None])[0]

                    if not np.allclose(newq, q, atol=1e-9):
                        new_peak = float(newpred[start_h:].max())
                        new_exc = int((newpred[start_h:] >= HIGH_PEAK_TH).sum())

                        X2 = b_row(srow, newq, h, power_hist, plan_hist, ts)
                        candidate_b = float(np.mean([m.predict(X2)[0] for m in models]))

                        gate_peak = bool(new_peak < old_peak - 1e-9)
                        gate_high = bool(new_exc <= old_exc)
                        gate_b = bool(candidate_b <= pred_before + 1e-9)
                        accepted = bool(gate_peak and gate_high and gate_b)

                        if accepted:
                            Y = Z
                            q = newq
                            current_apred = newpred
                            reduction = old_peak - new_peak
                            reopt_accepted += 1
                            pred_after = candidate_b
                        else:
                            pred_after = pred_before
                    else:
                        pred_after = pred_before

                    attempt_rows.append({
                        "date": day.date(),
                        "hour": h,
                        "ts": ts,
                        "trigger_priority": priority,
                        "trigger_reason": reason,
                        "T_cap": T_CAP,
                        "R": R_day,
                        "delta_A": DELTA_A,
                        "delta_B": DELTA_B,
                        "B_pred_before": pred_before,
                        "B_pred_candidate": candidate_b,
                        "A_remaining_peak_before": old_peak,
                        "A_remaining_peak_candidate": new_peak,
                        "high180_hours_before": old_exc,
                        "high180_hours_candidate": new_exc,
                        "gate_peak_reduced": gate_peak,
                        "gate_high_count_nonincrease": gate_high,
                        "gate_B_nonworsening": gate_b,
                        "candidate_accepted": accepted,
                        "additional_expected_reduction_kW": reduction,
                        "candidate_total_moved_pct": 100 * P.moved(Z) / max(P.total, 1),
                    })

                elif has_signal and reopt_attempts >= MAX_EMERGENCY_REOPT_ATTEMPTS_PER_DAY:
                    blocked_signals += 1
                    pred_after = pred_before

                if pd.isna(pred_after):
                    pred_after = pred_before

            # 시간 h의 모델 기반 반사실 전력
            cf = float(P.actual[h] + (current_apred[h] - base_pred[h]))

            # 이후 B lag에 실제 운영 대용으로 반사실 값을 반영
            if day not in copy_days:
                power_hist[ts] = cf
            else:
                power_hist[ts] = np.nan
            plan_hist[ts] = float(q[h])

            detail_rows.append({
                "date": day.date(),
                "hour": h,
                "ts": ts,
                "T_cap": T_CAP,
                "R": R_day,
                "delta_A": DELTA_A,
                "delta_B": DELTA_B,
                "original_plan": P.q0[h],
                "A_preventive_plan": qA[h],
                "AB_current_plan": q[h],
                "A_base_pred": base_pred[h],
                "A_preventive_pred": predA[h],
                "AB_A_pred": current_apred[h],
                "actual_observed": P.actual[h],
                "A_counterfactual_actual": cfA[h],
                "AB_counterfactual_actual": cf,
                "B_pred_before_action": pred_before,
                "B_pred_after_action": pred_after,
                "B_roll8_mean": roll8,
                "Rule1": r1,
                "Rule2": r2,
                "alarm_stage": stage,
                "alarm_label": {0: "normal", 1: "caution", 2: "danger", 3: "very_danger"}[stage],
                "T_risk": t_risk,
                "R_risk": r_risk,
                "trigger_priority": priority,
                "trigger_reason": reason,
                "reopt_attempted": attempt,
                "reopt_accepted": accepted,
                "daily_reopt_locked_after_row": reopt_attempts >= MAX_EMERGENCY_REOPT_ATTEMPTS_PER_DAY,
                "copy_day": day in copy_days,
            })

        # ---------------- 하루 요약 ----------------
        final_q = P.q_of(Y)
        final_pred = P.predict_q(final_q[None])[0]
        cfAB = P.actual + (final_pred - base_pred)

        day_rows.append({
            "date": day.date(),
            "T_cap": T_CAP,
            "R": R_day,
            "A_prevention_trigger": a_prevention_trigger,
            "original_pred_peak": float(base_pred.max()),
            "A_pred_peak": float(predA.max()),
            "AB_pred_peak": float(final_pred.max()),
            "A_expected_reduction_kW": float(base_pred.max() - predA.max()),
            "AB_expected_reduction_kW": float(base_pred.max() - final_pred.max()),
            "B_link_additional_reduction_kW": float(predA.max() - final_pred.max()),
            "reopt_attempts": reopt_attempts,
            "reopt_accepted": reopt_accepted,
            "signals_blocked_by_daily_limit": blocked_signals,
            "total_moved_pct": 100 * P.moved(Y) / max(P.total, 1),
            "actual_observed_peak": float(np.nanmax(P.actual)),
            "A_counterfactual_peak": float(np.nanmax(cfA)),
            "AB_counterfactual_peak": float(np.nanmax(cfAB)),
            "pred_high180_hours_original": int((base_pred >= HIGH_PEAK_TH).sum()),
            "pred_high180_hours_A": int((predA >= HIGH_PEAK_TH).sum()),
            "pred_high180_hours_AB": int((final_pred >= HIGH_PEAK_TH).sum()),
            "pred_T_exceed_hours_original": int((base_pred > T_CAP).sum()),
            "pred_T_exceed_hours_A": int((predA > T_CAP).sum()),
            "pred_T_exceed_hours_AB": int((final_pred > T_CAP).sum()),
            "pred_R_exceed_hours_original": int((base_pred > R_day).sum()),
            "pred_R_exceed_hours_A": int((predA > R_day).sum()),
            "pred_R_exceed_hours_AB": int((final_pred > R_day).sum()),
        })

    D = pd.DataFrame(detail_rows)
    S = pd.DataFrame(day_rows)
    A = pd.DataFrame(attempt_rows)

    # 트리거 요약
    trigger_summary = pd.DataFrame([
        {
            "period": f"{start.date()}_to_{end.date()}",
            "B_very_danger_rows": int((D["alarm_stage"] == 3).sum()),
            "T_risk_rows": int(D["T_risk"].sum()),
            "R_risk_rows": int(D["R_risk"].sum()),
            "reopt_attempts": int(D["reopt_attempted"].sum()),
            "reopt_accepted": int(D["reopt_accepted"].sum()),
            "blocked_signals_after_daily_limit": int(S["signals_blocked_by_daily_limit"].sum()),
            "days_with_attempt": int((S["reopt_attempts"] > 0).sum()),
            "days_with_accepted_reopt": int((S["reopt_accepted"] > 0).sum()),
        }
    ])

    summary = {
        "period": f"{start.date()}~{end.date()}",
        "evaluation_type": "model_based_counterfactual_closed_loop_simulation",
        "T_cap_kW": T_CAP,
        "R_kW_range": [float(S["R"].min()), float(S["R"].max())],
        "delta_A_kW": DELTA_A,
        "delta_B_kW": DELTA_B,
        "daily_reopt_attempt_limit": MAX_EMERGENCY_REOPT_ATTEMPTS_PER_DAY,
        "action_delay_hours": ACTION_DELAY_HOURS,
        "A_prevention_trigger_days": int(S["A_prevention_trigger"].sum()),
        "A_mean_expected_peak_reduction_kW_per_day": float(S["A_expected_reduction_kW"].mean()),
        "AB_mean_expected_peak_reduction_kW_per_day": float(S["AB_expected_reduction_kW"].mean()),
        "B_link_additional_mean_reduction_kW_per_day": float(S["B_link_additional_reduction_kW"].mean()),
        "period_max_pred_original_kW": float(S["original_pred_peak"].max()),
        "period_max_pred_A_kW": float(S["A_pred_peak"].max()),
        "period_max_pred_AB_kW": float(S["AB_pred_peak"].max()),
        "pred_high180_hours_original": int(S["pred_high180_hours_original"].sum()),
        "pred_high180_hours_A": int(S["pred_high180_hours_A"].sum()),
        "pred_high180_hours_AB": int(S["pred_high180_hours_AB"].sum()),
        "B_very_danger_rows": int((D["alarm_stage"] == 3).sum()),
        "B_T_risk_rows": int(D["T_risk"].sum()),
        "B_R_risk_rows": int(D["R_risk"].sum()),
        "emergency_reopt_attempts": int(D["reopt_attempted"].sum()),
        "emergency_reopt_accepted": int(D["reopt_accepted"].sum()),
        "signals_blocked_by_daily_limit": int(S["signals_blocked_by_daily_limit"].sum()),
    }

    # 저장 — ASCII 파일명으로 Colab/Windows 압축 호환성 개선
    pd.DataFrame([summary]).to_csv(out / "00_summary.csv", index=False, encoding="utf-8-sig")
    (out / "00_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    D.to_csv(out / "01_hourly_log.csv", index=False, encoding="utf-8-sig")
    S.to_csv(out / "02_daily_summary.csv", index=False, encoding="utf-8-sig")
    A.to_csv(out / "03_reopt_attempts.csv", index=False, encoding="utf-8-sig")
    trigger_summary.to_csv(out / "04_trigger_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        "A+B CLOSED-LOOP FINAL — RESULT INTERPRETATION",
        "=" * 72,
        "",
        "[Frozen policy]",
        f"- T_cap = {T_CAP:.0f} kW",
        f"- delta_A = {DELTA_A:.0f} kW, delta_B = {DELTA_B:.0f} kW",
        f"- daily emergency reoptimization attempt limit = {MAX_EMERGENCY_REOPT_ATTEMPTS_PER_DAY}",
        f"- action delay = {ACTION_DELAY_HOURS} hour(s)",
        "- trigger priority: R risk > T risk > B very-danger",
        "- only current/future schedule can change",
        "- candidate accepted only when A remaining peak decreases, >=180h count does not increase, and B current prediction does not worsen",
        "",
        "[Important]",
        "- A+B peak reduction is NOT observed intervention outcome; it is model-based counterfactual simulation.",
        "- B independent FINAL alarm performance is a separate observed-data validation result.",
        "",
        "[Integrated result]",
        f"- A prevention trigger days: {summary['A_prevention_trigger_days']}",
        f"- A mean expected peak reduction: {summary['A_mean_expected_peak_reduction_kW_per_day']:.3f} kW/day",
        f"- A+B mean expected peak reduction: {summary['AB_mean_expected_peak_reduction_kW_per_day']:.3f} kW/day",
        f"- B-linked additional mean reduction: {summary['B_link_additional_mean_reduction_kW_per_day']:.3f} kW/day",
        f"- predicted >=180h: {summary['pred_high180_hours_original']} -> A {summary['pred_high180_hours_A']} -> A+B {summary['pred_high180_hours_AB']}",
        f"- B very-danger rows: {summary['B_very_danger_rows']}",
        f"- B T-risk rows: {summary['B_T_risk_rows']}",
        f"- B R-risk rows: {summary['B_R_risk_rows']}",
        f"- emergency reopt attempts: {summary['emergency_reopt_attempts']}",
        f"- emergency reopt accepted: {summary['emergency_reopt_accepted']}",
        f"- later signals blocked by daily limit: {summary['signals_blocked_by_daily_limit']}",
    ]
    (out / "README_results.txt").write_text("\n".join(lines), encoding="utf-8")

    if skipped:
        lines.append(f"- skipped days (no valid plan): {len(skipped)}")
    print("\n".join(lines))
    print("\nSaved to:", out)
    return D, S, A


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=str(FINAL_START.date()), help="simulation start date")
    parser.add_argument("--end", default=str(FINAL_END.date()), help="simulation end date")
    parser.add_argument("--out", default=str(ROOT / "results_AB"), help="output directory")
    args = parser.parse_args()
    main(out=args.out, start=args.start, end=args.end)

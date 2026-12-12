"""
KBO 라인업 결정 알고리즘 v2 — 롤링 호라이즌 Tabu Search + 마르코프 타순 최적화
=========================================================================

한 줄 요약
---------
매 이닝 "이번 이닝 ~ 9회"까지 전체 출전 계획표를 Tabu Search로 최적화하고 그 첫 줄(이번 이닝)만
제출한다(Rolling Horizon / MPC). 확정 단계에서 수비 위치는 전수탐색, 투수는 마르코프 한계비용으로,
타순은 24-상태 마르코프 체인 기대득점으로 다듬는다.

왜 이렇게 설계했나 (엔진 코드 분석 근거)
-------------------------------------
1) 체력 = 승부의 핵심 자원
   - 야수: 목표 스윙 8.4~12.6, 수비 1이닝 +3~5, 타석당 +약 1.5. 시그모이드가 가팔라 2~3이닝 수비에 절벽.
   - 회복 없음 + 팀 전체 공급 < 9이닝 수요 → "누구의 체력을 언제 태울지"가 곧 최적화 문제.
   - 엔진은 체력 배수를 [1/1.45, 1.45]로 자른다 → 완전히 지친 타자도 x0.69까지만 약해진다.
2) 타순은 매 이닝 가장 좋은 타자를 선두(시작 인덱스)에 세울 수 있다
   - 가치순 k번째 타자의 이닝당 기대 타석 = 약 [1.0, 1.0, 0.98, 0.69, 0.40, 0.21, 0.10, 0.05, 0.02]
3) DH는 수비 소모 0, 포수 자리는 엔진이 타구를 보내지 않아 실책·불일치 페널티 0.
4) 투수 목표 투구수 = 0.7 x NP/G (+-20%). 불펜 대부분 약 14구 → 이닝 도중 무너진다. 선발형(60구+)이 핵심 자원.
5) 득점은 비선형(주자가 쌓여야 점수) → 투수 비용과 타순은 24-상태 마르코프 체인(엔진 진루규칙 복제)으로 계산.
   - 엔진 직접 시뮬레이션 검증: 투수 비용 예측의 순위상관 0.98~0.998, 1순위 선택이 10개 상황 모두 진짜 최선과 일치.
   - 타순: "가치순 정렬"은 선형 모델에서만 최적(정렬 부등식). 실제 득점은 비선형이라 출루형·장타형 배치로
     더 나은 순서가 있다. 엔진으로 8개 타선 x 하프이닝 4만 번씩 돌린 결과 하프이닝당 +0.020런(±0.0024) 확인.

구성
----
[모델] 엔진 복제: 표본축소 사건확률, log5, 맞대결 블렌딩(PA/(PA+15)), 체력 배수·캡·타석 잡음(가우스-에르미트),
       번트 성향 페널티(번트 = -0.22런), 사건별 투구수·스윙수, 실책 모델(개인배수 평균 1.15, 불일치 1.5배).
[투수] 투수별 "k번째 추가 이닝의 기대실점" 체인(이닝 안 투구수 누적 포함, 마르코프 체인) → 남은 이닝 수만큼
       가장 싼 한계비용을 고름(체인이 증가함수라 그리디 = 최적) → 계획된 투수 중 이번 이닝 비용 최소를 등판.
[상대 투수] 누가 나올지 모르므로 체력·품질(softmax)·직전 투수 잔류율(관측)로 등판확률 분포를 추정해 기댓값.
[타자]  해 = 남은 이닝 x (수비 8 + DH 1) 계획표. 목적함수 = Σ 이닝 Σ_k (가치순 k번째 타자 가치 x 도달확률 k)
       - 수비 실책비용. 각 선수의 스윙 누적(홈/원정의 수비·타격 순서 차이 포함)을 이닝 순서대로 따라가며 평가.
       이웃 3종: (a) 이닝 i 출전↔벤치 교체 60%, (b) DH↔수비수 역할 교환 15%,
                 (c) 이닝 교차 이동 25% — 선수 a는 i→j, b는 j→i (출전 총량은 그대로, '언제 태울지'만 바꿈).
       Tabu: 방금 빠진 선수의 같은 이닝 복귀 / 역할 되돌리기 금지(tenure 7), 열망기준, 정체 40회 시 최고해로 복귀.
       다중시작(N_STARTS)·워터필링 초기해(선수별 u번째 출전 한계가치가 오목 → 완화문제 전역최적 배분)도 구현돼 있으나,
       실험상 계획가치 +0.01런 수준이라 시간 페널티를 고려해 기본은 1회 시작으로 둔다.
[확정]  수비 8명 → 내야4·외야3·포수1 배정을 전수탐색(280가지)해 실책비용 최소(가장 지친·불일치 선수는 포수 자리).
       타순: 가치순에서 출발해 '두 명 교환 36 + 끼워넣기 56' 이웃을 한 번에 벡터 평가하는 마르코프 언덕오르기.

제약 준수
--------
pandas/numpy/표준 라이브러리만, 전달받은 rng만 사용, 선수 번호 하드코딩 없음, 0과 결측 구분(_f),
빈 맞대결 표·None 이전명단 처리, 어떤 예외에도 규칙에 맞는 명단을 반환(_fallback).
"""
import math
import time

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# 엔진 복제 상수 (kbo_sim/data_pipeline, probability, fatigue, traits, defense, atbat)
# ------------------------------------------------------------------
EVENTS = ("BB", "HBP", "SO", "1B", "2B", "3B", "HR", "OUT")
FAV = np.array([1, 1, 0, 1, 1, 1, 1, 0], dtype=float)          # 타자 유리 사건
LG = np.array([0.0944, 0.0150, 0.1934, 0.1667, 0.0402, 0.0035, 0.0237, 0.4631])  # 리그 평균(0908)
BAT_SHRINK, PIT_SHRINK, MU_SHRINK = 60.0, 80.0, 15.0
BAT_STEEP, BAT_DROP = 16.0, 0.63
PIT_STEEP, PIT_DROP = 6.5, 0.73
ALPHA, CAP, JIT_SIG = 0.86, 1.45, 0.12

# 엔진 시뮬레이션 회귀로 얻은 사건별 득점가치 (하프이닝 득점 = Σ 사건수 x 가중치)
RUNW = np.array([0.539, 0.550, -0.175, 0.612, 0.906, 1.112, 1.540, -0.159])  # OUT은 실책 3% 반영
BUNT_RV = -0.224
BUNT_SITUATION = 0.28          # 타석 중 번트 가능 상황(주자 1·2루, 2아웃 미만) 비율 (실측)
PITCHES_EV = np.array([6.91, 1.45, 4.70, 2.49, 2.49, 2.49, 2.49, 2.49])
OUT_ERR, OUT_DP = 0.03, 0.043  # 인플레이 아웃 중 실책(0아웃), 병살(2아웃) 비율 (실측)

FIELD_SWINGS = 4.0             # 수비 1이닝 = U(3,5)
SWINGS_PER_PA = 1.5
PA_PER_MEMBER = 0.50           # 향후 이닝, 선발 1인당 기대 타석
CNT_STEP = 4                   # 스윙수 격자 해상도 (1/4 스윙)
CNT_MAX = 90.0
PM_FUTURE = 0.97               # 향후 이닝 상대 투수 체력배수 가정

# 실책 모델 (traits/defense): 슬롯별 타구 몫 x 이닝당 인플레이 타구 x 기본율 x 평균 개인배수 x 실책비용
BIP_PER_HALF = 2.2
ERR_RUN_COST = 0.62
BASE_ERR = {"내야수": 0.033, "외야수": 0.021, "포수": 0.015}
SHARE = {"내야수": 0.1115, "외야수": 0.1697, "포수": 0.0}
MEAN_ERR_MULT = 1.15

# 탐색 파라미터
TABU_ITERS = 140               # 시작점 1개당 반복 수
TABU_CANDS = 30                # 반복당 이웃 후보 수
TABU_TENURE = 7
N_STARTS = 1                   # 다중시작 수 (1=전진 그리디만, 2=+워터필링, 3+=+섭동 그리디). 실험상 2~3은 계획가치 +0.01런뿐이라 시간 대비 이득 없음
INTENSIFY_ITERS = 0            # 최고해 재탐색 반복 수 (N_STARTS>=2일 때 의미)
STAG_LIMIT = 40                # 정체 시 최고해로 복귀
P_SWAP, P_DH = 0.6, 0.15       # 이웃 비율: 교체 / DH교환 / (나머지) 이닝 교차 이동
USE_P9 = False                 # 홈팀 9회말 미진행 확률 반영
OPP_ENV_W = 0.0                # 향후 이닝 상대 투수 환경(좋은 투수부터 소진) 반영 강도, 0이면 끔
ORDER_MARKOV = True            # 이번 이닝 타순을 마르코프 기대득점으로 다듬기
ORDER_NPA = 14                 # 한 이닝 최대 타석 수(마르코프 평가 길이)
TIME_SAFETY = 3.0              # 이 시간(초) 넘으면 탐색 즉시 종료

# Gauss–Hermite (로그정규 잡음 기대값)
_GH_X = np.array([-2.0201828704560856, -0.9585724646138185, 0.0, 0.9585724646138185, 2.0201828704560856])
_GH_W = np.array([0.019953242059045913, 0.39361932315224116, 0.9453087204829419,
                  0.39361932315224116, 0.019953242059045913]) / math.sqrt(math.pi)
_JIT = np.exp(JIT_SIG * math.sqrt(2.0) * _GH_X)


def _f(v, d=0.0):
    try:
        if v is None:
            return d
        x = float(v)
        return d if math.isnan(x) else x
    except (TypeError, ValueError):
        return d


def _sig(x):
    if x > 40:
        return 1.0
    if x < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def bat_mult(count, target):
    t = target if target > 0 else 14.0
    return 1.0 - BAT_DROP * _sig(BAT_STEEP / t * (count - t))


def pit_mult(count, target):
    t = target if target > 0 else 100.0
    return 1.0 - PIT_DROP * _sig(PIT_STEEP / t * (count - t))


# ------------------------------------------------------------------
# 확률 모델
# ------------------------------------------------------------------
def batter_rate(r):
    pa = _f(r.get("PA"))
    ab, h = _f(r.get("AB")), _f(r.get("H"))
    d2, d3, hr = _f(r.get("2B")), _f(r.get("3B")), _f(r.get("HR"))
    bb, hbp, so = _f(r.get("BB")), _f(r.get("HBP")), _f(r.get("SO"))
    if pa <= 0:
        pa = ab + bb + hbp + _f(r.get("SF")) + _f(r.get("SAC"))
    one = max(h - d2 - d3 - hr, 0.0)
    out = max(pa - bb - hbp - h - so, 0.0)
    cnt = np.array([bb, hbp, so, one, d2, d3, hr, out])
    rate = (cnt + LG * BAT_SHRINK) / (pa + BAT_SHRINK)
    return rate / rate.sum()


def pitcher_rate(r):
    tbf = _f(r.get("TBF"))
    h, hr = _f(r.get("H")), _f(r.get("HR"))
    bb, hbp, so = _f(r.get("BB")), _f(r.get("HBP")), _f(r.get("SO"))
    d2, d3 = _f(r.get("2B")), _f(r.get("3B"))
    one = max(h - d2 - d3 - hr, 0.0)
    out = max(tbf - bb - hbp - h - so, 0.0)
    cnt = np.array([bb, hbp, so, one, d2, d3, hr, out])
    rate = (cnt + LG * PIT_SHRINK) / (tbf + PIT_SHRINK)
    return rate / rate.sum()


def log5(b, p):
    x = b * p / LG
    return x / x.sum(axis=-1, keepdims=True)


def mu_blend(model, row):
    """엔진 blend_with_matchup과 동일."""
    if row is None:
        return model
    pa = _f(row.get("PA"))
    if pa <= 0:
        return model
    h, d2, d3, hr = _f(row.get("H")), _f(row.get("2B")), _f(row.get("3B")), _f(row.get("HR"))
    bb, hbp, so = _f(row.get("BB")), _f(row.get("HBP")), _f(row.get("SO"))
    one = max(h - d2 - d3 - hr, 0.0)
    out = max(pa - bb - hbp - h - so, 0.0)
    emp = np.array([bb, hbp, so, one, d2, d3, hr, out]) / pa
    w = pa / (pa + MU_SHRINK)
    x = w * emp + (1 - w) * model
    return x / x.sum()


def outcome_stats(rates, s):
    """rates (...,8), 로그 기술배수 s (...) -> 잡음 기대값의 (타석당 득점가치, 아웃확률1, 아웃확률2, 투구수).
    s = ALPHA * ln(타자배수/투수배수)."""
    rates = np.asarray(rates, dtype=float)
    s = np.asarray(s, dtype=float)
    f = np.exp(s)[..., None] * _JIT                      # (..., Q)
    f = np.clip(f, 1.0 / CAP, CAP)
    mult = np.where(FAV[None, :] > 0, f[..., None], 1.0 / f[..., None])   # (..., Q, 8)
    p = rates[..., None, :] * mult
    p = p / p.sum(axis=-1, keepdims=True)
    p = (p * _GH_W[:, None]).sum(axis=-2)                 # (..., 8)
    rv = p @ RUNW
    q1 = p[..., 2] + p[..., 7] * (1 - OUT_ERR - OUT_DP)
    q2 = p[..., 7] * OUT_DP
    pit = p @ PITCHES_EV
    return rv, q1, q2, pit


def event_probs(rates, s):
    """잡음 기대값을 취한 최종 사건확률 (..., 8)."""
    rates = np.asarray(rates, dtype=float)
    f = np.clip(np.exp(np.asarray(s, dtype=float))[..., None] * _JIT, 1.0 / CAP, CAP)
    mult = np.where(FAV[None, :] > 0, f[..., None], 1.0 / f[..., None])
    p = rates[..., None, :] * mult
    p = p / p.sum(axis=-1, keepdims=True)
    return (p * _GH_W[:, None]).sum(axis=-2)


def bunt_prob(r):
    pa = _f(r.get("PA"))
    sac = _f(r.get("SAC"))
    real = min((sac / pa) * 12.0, 1.0) if pa > 0 else 0.0
    base = real * 0.8
    # E[clip(base + U(-.15,.15), 0, 1)]
    xs = [base - 0.15 + 0.3 * (k + 0.5) / 10 for k in range(10)]
    pref = sum(min(max(x, 0.0), 1.0) for x in xs) / 10
    return BUNT_SITUATION * 0.5 * pref


def reach_curve(q1, q2, n=18):
    """타석 순번별 도달확률 (아웃 3개 전)."""
    a0, a1, a2 = 1.0, 0.0, 0.0
    out = []
    for _ in range(n):
        out.append(a0 + a1 + a2)
        stay = 1 - q1 - q2
        a0, a1, a2 = a0 * stay, a0 * q1 + a1 * stay, a0 * q2 + a1 * q1 + a2 * stay
    return out


# ------------------------------------------------------------------
# 엔진 진루규칙 복제 24-상태(아웃 x 주자) 마르코프 체인 — 비선형 득점 계산
# ------------------------------------------------------------------
SPEED = 0.26                  # steal_pref ~ Beta(1.4,4) 평균 (주자 발 대용치)
P_R2_SCORE_1B = 0.55 + 0.30 * SPEED
P_R1_SCORE_2B = 0.40 + 0.30 * SPEED
GB, FB = 0.45, 0.34           # 인플레이 아웃 타구 비율 (LD 0.21)
ERR = 0.03                    # 인플레이 아웃 중 실책
DP_P = 0.42                   # 땅볼+1루주자+2아웃 미만 병살
SF_P = 0.55                   # 뜬공+3루주자+2아웃 미만 희생플라이
STEAL_ATT = SPEED * 0.16      # 1루 주자·2루 빔: 도루 시도
STEAL_SUC = 0.70 * 0.97
BUNT_SUC, SQUEEZE = 0.85, 0.35


def idx(outs, b1, b2, b3):
    return outs * 8 + (1 if b1 else 0) + (2 if b2 else 0) + (4 if b3 else 0)


def unpack(s):
    o, m = divmod(s, 8)
    return o, bool(m & 1), bool(m & 2), bool(m & 4)


END = 24


def _add(T, R, s, prob, outs, b1, b2, b3, runs):
    if outs >= 3:
        T[s, END] += prob
        R[s] += prob * runs          # 3아웃과 동시 득점은 경우에 따라 인정(근사)
    else:
        T[s, idx(outs, b1, b2, b3)] += prob
        R[s] += prob * runs


def build():
    """반환: T (8,24,25) 사건별 전이, R (8,24) 사건별 기대득점, S (24,25) 도루, SR, TB (24,25) 번트, RB (24)"""
    T = np.zeros((8, 24, 25))
    R = np.zeros((8, 24))
    for s in range(24):
        o, b1, b2, b3 = unpack(s)
        # BB, HBP: 강제진루
        for e in (0, 1):
            runs = 1 if (b1 and b2 and b3) else 0
            nb3 = b3 or (b1 and b2)
            nb2 = b2 or b1
            _add(T[e], R[e], s, 1.0, o, True, nb2, nb3, runs)
        # SO
        _add(T[2], R[2], s, 1.0, o + 1, b1, b2, b3, 0)
        # 1B: 3루 득점, 2루 주자 확률 득점/3루, 1루 주자 -> 2루
        for sc2, pr in ((True, P_R2_SCORE_1B), (False, 1 - P_R2_SCORE_1B)):
            if not b2 and not sc2:
                continue
            p = pr if b2 else 1.0
            runs = (1 if b3 else 0) + (1 if (b2 and sc2) else 0)
            nb3 = b2 and not sc2
            _add(T[3], R[3], s, p, o, True, b1, nb3, runs)
            if not b2:
                break
        # 2B
        for sc1, pr in ((True, P_R1_SCORE_2B), (False, 1 - P_R1_SCORE_2B)):
            p = pr if b1 else 1.0
            runs = (1 if b3 else 0) + (1 if b2 else 0) + (1 if (b1 and sc1) else 0)
            nb3 = b1 and not sc1
            _add(T[4], R[4], s, p, o, False, True, nb3, runs)
            if not b1:
                break
        # 3B
        _add(T[5], R[5], s, 1.0, o, False, False, True, int(b1) + int(b2) + int(b3))
        # HR
        _add(T[6], R[6], s, 1.0, o, False, False, False, 1 + int(b1) + int(b2) + int(b3))
        # OUT (인플레이): 실책 / 병살 / 희생플라이 / 일반 아웃(주자 그대로)
        e = 7
        runs = 1 if (b1 and b2 and b3) else 0
        _add(T[e], R[e], s, ERR, o, True, b2 or b1, b3 or (b1 and b2), runs)
        rest = 1 - ERR
        p_dp = GB * DP_P if (b1 and o < 2) else 0.0
        if p_dp:
            sc = 1 if (b3 and o + 2 < 3) else 0
            _add(T[e], R[e], s, rest * p_dp, o + 2, False, b2, b3 and not sc, sc)
        p_sf = FB * SF_P if (b3 and o < 2) else 0.0
        if p_sf:
            _add(T[e], R[e], s, rest * (1 - p_dp) * p_sf, o + 1, b1, b2, False, 1)
        _add(T[e], R[e], s, rest * (1 - p_dp) * (1 - p_sf), o + 1, b1, b2, b3, 0)
    # 도루 (타석 전)
    S = np.zeros((24, 25))
    for s in range(24):
        o, b1, b2, b3 = unpack(s)
        if b1 and not b2:
            S[s, idx(o, False, True, b3)] += STEAL_ATT * STEAL_SUC
            if o + 1 >= 3:
                S[s, END] += STEAL_ATT * (1 - STEAL_SUC)
            else:
                S[s, idx(o + 1, False, False, b3)] += STEAL_ATT * (1 - STEAL_SUC)
            S[s, s] += 1 - STEAL_ATT
        else:
            S[s, s] = 1.0
    # 번트 (가능 상태에서만)
    TB = np.zeros((24, 25))
    RB = np.zeros(24)
    ELIG = np.zeros(24)
    for s in range(24):
        o, b1, b2, b3 = unpack(s)
        if o < 2 and (b1 or b2):
            ELIG[s] = 1.0
            # 성공: 스퀴즈(3루 득점) 확률, 앞 베이스 비었을 때만 진루
            for sq, psq in ((True, SQUEEZE if b3 else 0.0), (False, 1 - (SQUEEZE if b3 else 0.0))):
                if psq <= 0:
                    continue
                r3 = b3 and not sq
                runs = 1 if (b3 and sq) else 0
                n3, n2, n1 = r3, b2, b1
                if n2 and not n3:
                    n3, n2 = True, False
                if n1 and not n2:
                    n2, n1 = True, False
                _add(TB, RB, s, BUNT_SUC * psq, o + 1, n1, n2, n3, runs)
            _add(TB, RB, s, 1 - BUNT_SUC, o + 1, b1, b2, b3, 0)
        else:
            TB[s, s] = 1.0
    return T, R, S, TB, RB, ELIG


T_EV, R_EV, S_ST, T_BU, R_BU, ELIG = build()


def inning_runs(p_seq, bunt_seq=None, start_state=0, n_pa=14):
    """p_seq: (n_pa, P, 8) 또는 (P,8) 고정. bunt_seq: (n_pa,P) 번트시도율. 반환 기대득점 (P,)"""
    p_seq = np.asarray(p_seq, dtype=float)
    fixed = p_seq.ndim == 2
    P = p_seq.shape[-2]
    x = np.zeros((P, 24))
    x[:, start_state] = 1.0
    runs = np.zeros(P)
    for t in range(n_pa):
        p = p_seq if fixed else p_seq[t]
        x = (x @ S_ST)[:, :24]
        if bunt_seq is not None:
            pb = bunt_seq if np.ndim(bunt_seq) == 1 else bunt_seq[t]
            xb = x * ELIG[None, :] * np.asarray(pb)[:, None]
            x = x - xb
            runs += xb @ R_BU
            nxt = (xb @ T_BU)[:, :24]
        else:
            nxt = np.zeros_like(x)
        # 사건별 전이: Σ_e p_e * (x @ T_e)
        runs += np.einsum("pe,ps,es->p", p, x, R_EV)
        nxt += np.einsum("pe,ps,esk->pk", p, x, T_EV[:, :, :24])
        x = nxt
    return runs


# ------------------------------------------------------------------
# 투수 이닝 비용 체인
# ------------------------------------------------------------------
def pitcher_chains(rates, counts, targets, n_innings, bat_mults=None, weights=None, bunt=0.03):
    """투수별 '다음 k번째 이닝'의 기대실점(마르코프 체인)과 기대투구수.
    rates (P,8) 또는 (P,N,8: 상대 타자별), bat_mults (N,), weights (N,) 타자별 타석 비중."""
    P = len(counts)
    rates = np.asarray(rates, dtype=float)
    per_b = rates.ndim == 3
    if per_b:
        N = rates.shape[1]
        bmv = np.asarray(bat_mults if bat_mults is not None else np.ones(N), dtype=float)
        wv = np.asarray(weights if weights is not None else np.ones(N), dtype=float)
        wv = wv / wv.sum()
    cost = np.zeros((P, n_innings))
    pits = np.zeros((P, n_innings))
    c = np.array(counts, dtype=float)
    T = np.maximum(np.array(targets, dtype=float), 1.0)
    pb = np.full(P, bunt)
    for k in range(n_innings):
        x = np.zeros((P, 24))
        x[:, 0] = 1.0
        cc = c.copy()
        runs = np.zeros(P)
        pitches = np.zeros(P)
        for _t in range(12):
            alive = x.sum(1)
            xz = PIT_STEEP / T * (cc - T)
            pm = 1.0 - PIT_DROP / (1.0 + np.exp(-np.clip(xz, -40, 40)))
            if per_b:
                p = event_probs(rates, ALPHA * np.log(bmv[None, :] / pm[:, None]))   # (P,N,8)
                p = np.einsum("pne,n->pe", p, wv)
            else:
                p = event_probs(rates, ALPHA * np.log(1.0 / pm))
            pit = p @ PITCHES_EV
            pitches += alive * pit
            cc = cc + pit
            x = (x @ S_ST)[:, :24]
            xb = x * ELIG[None, :] * pb[:, None]
            x = x - xb
            runs += xb @ R_BU
            nxt = (xb @ T_BU)[:, :24]
            runs += np.einsum("pe,ps,es->p", p, x, R_EV)
            nxt += np.einsum("pe,ps,esk->pk", p, x, T_EV[:, :, :24])
            x = nxt
        cost[:, k] = runs
        pits[:, k] = pitches
        c = c + pitches
    return cost, pits


# ------------------------------------------------------------------
# 메인
# ------------------------------------------------------------------
def _markov_order(ranked, dh, home, b_cnt, b_tgt, b_rate, b_codes, b_bunt, keep, wk,
                  op_rate, op_codes, op_cnt, op_tgt, has_opits, mu_off):
    """이번 이닝 타순을 마르코프 체인 기대득점으로 다듬는다.
    가치순 정렬(도달확률 x 선형가치에서는 최적)에서 출발해, 9명 중 두 명 자리 바꾸기 36가지를
    한 번에(벡터화) 평가하는 최급상승 언덕오르기. 출루형-장타형 배치처럼 선형가치가 못 보는
    '주자가 쌓여야 점수가 나는' 효과를 잡는다. 실패하면 가치순을 그대로 쓴다."""
    try:
        ev_p, pb = {}, {}
        for b in ranked:
            cnt = b_cnt[b] + (FIELD_SWINGS if (home and b != dh) else 0.0)
            bm = bat_mult(cnt, b_tgt[b])
            bc = b_codes[b]
            rts = np.array([mu_blend(log5(b_rate[b], op_rate[j]), mu_off.get((op_codes[j], bc))) for j in keep])
            ss = np.array([ALPHA * math.log(bm / max(pit_mult(op_cnt[j], op_tgt[j]) if has_opits else 1.0, 1e-3))
                           for j in keep])
            ev_p[b] = wk @ event_probs(rts, ss)
            pb[b] = min(float(b_bunt[b]) / BUNT_SITUATION, 1.0)

        def evaluate(orders):
            seq = np.array([[ev_p[o[t % 9]] for o in orders] for t in range(ORDER_NPA)])
            bs = np.array([[pb[o[t % 9]] for o in orders] for t in range(ORDER_NPA)])
            return inning_runs(seq, bs, n_pa=ORDER_NPA)

        cur = list(ranked)
        cur_v = float(evaluate([cur])[0])
        pairs = [(a, b) for a in range(9) for b in range(a + 1, 9)]
        for _ in range(6):
            cands = []
            for a, b in pairs:                      # 두 명 자리 맞바꾸기 (36)
                c2 = cur[:]
                c2[a], c2[b] = c2[b], c2[a]
                cands.append(c2)
            for a in range(9):                      # 한 명 빼서 다른 자리에 끼우기 (한 칸 이동은 교환과 같아 제외)
                for b in range(9):
                    if abs(a - b) > 1:
                        c2 = cur[:]
                        x = c2.pop(a)
                        c2.insert(b, x)
                        cands.append(c2)
            vs = evaluate(cands)
            k = int(np.argmax(vs))
            if vs[k] > cur_v + 1e-6:
                cur, cur_v = cands[k], float(vs[k])
            else:
                break
        return cur
    except Exception:  # noqa: BLE001
        return list(ranked)




def decide_lineup(my_team, opponent_team, matchups, context, rng):
    try:
        return _decide(my_team, opponent_team, matchups, context, rng)
    except Exception:  # noqa: BLE001 - 어떤 경우에도 유효 명단을 돌려준다
        return _fallback(my_team, context)


def _fallback(my_team, context):
    recs = my_team.to_dict("records")
    bats = [r for r in recs if r.get("role") == "타자"]
    pits = [r for r in recs if r.get("role") == "투수"]
    bats.sort(key=lambda r: -_f(r.get("health_pct"), 100) - 0.01 * _f(r.get("OPS")))
    chosen, used = [], set()
    for pos, n in (("내야수", 4), ("외야수", 3), ("포수", 1)):
        for r in bats:
            if len([x for x in chosen if x[1] == pos]) >= n:
                break
            if r["position"] == pos and int(r["pCode"]) not in used:
                chosen.append((int(r["pCode"]), pos)); used.add(int(r["pCode"]))
    for r in bats:
        if len(chosen) >= 9:
            break
        if int(r["pCode"]) not in used:
            chosen.append((int(r["pCode"]), "x")); used.add(int(r["pCode"]))
    ifs = [p for p, pos in chosen if pos == "내야수"]
    ofs = [p for p, pos in chosen if pos == "외야수"]
    cs = [p for p, pos in chosen if pos == "포수"]
    rest = [p for p, pos in chosen if pos == "x"]
    order = ifs + ofs + cs + rest
    order = (order[:4] + order[4:7] + order[7:8] + order[8:9])
    pits.sort(key=lambda r: -_f(r.get("health_pct"), 100))
    defense = order[:9] + [int(pits[0]["pCode"])]
    return {"defense": defense, "offense": list(defense[:9])}


def _decide(my_team, opponent_team, matchups, context, rng):
    t_start = time.perf_counter()
    inning = int(_f(context.get("inning"), 1))
    home = context.get("half") == "bottom"
    start = int(_f(context.get("batting_order_start_index"), 0)) % 9
    R = max(1, 10 - inning)                       # 이번 이닝 포함 남은 이닝 수

    my = my_team.to_dict("records")
    opp = opponent_team.to_dict("records")
    bats = [r for r in my if r.get("role") == "타자"]
    pits = [r for r in my if r.get("role") == "투수"]
    obats = [r for r in opp if r.get("role") == "타자"]
    opits = [r for r in opp if r.get("role") == "투수"]
    B, P = len(bats), len(pits)

    b_codes = [int(r["pCode"]) for r in bats]
    p_codes = [int(r["pCode"]) for r in pits]
    b_idx = {c: i for i, c in enumerate(b_codes)}
    p_set = set(p_codes)
    ob_codes = [int(r["pCode"]) for r in obats]
    op_codes = [int(r["pCode"]) for r in opits]
    ob_set, op_set = set(ob_codes), set(op_codes)

    # ---- 맞대결 (방향 분리) ----
    mu_off = {}   # (상대투수, 우리타자) -> row
    mu_def = {}   # (우리투수, 상대타자) -> row
    if matchups is not None and len(matchups) and "pitcherPCode" in matchups.columns:
        for row in matchups.to_dict("records"):
            try:
                pc, hc = int(row["pitcherPCode"]), int(row["hitterPCode"])
            except (TypeError, ValueError):
                continue
            if hc in b_idx and pc in op_set:
                mu_off[(pc, hc)] = row
            elif pc in p_set and hc in ob_set:
                mu_def[(pc, hc)] = row

    # ---- 선수 기본 정보 ----
    b_rate = np.array([batter_rate(r) for r in bats])                 # (B,8)
    b_cnt = [_f(r.get("swing_count"), 0.0) for r in bats]
    b_tgt = [_f(r.get("swing_target"), 14.0) or 14.0 for r in bats]
    b_pos = [r.get("position") for r in bats]
    b_bunt = np.array([bunt_prob(r) for r in bats])
    p_rate = np.array([pitcher_rate(r) for r in pits])
    p_cnt = [_f(r.get("pitch_count"), 0.0) for r in pits]
    p_tgt = []
    for r in pits:
        t = _f(r.get("pitch_target"), 0.0)
        if t <= 0:
            g = max(_f(r.get("G"), 1.0), 1.0)
            t = max(min(_f(r.get("NP"), 60.0) / g, 140.0), 15.0) * 0.7
        p_tgt.append(t)
    op_rate = np.array([pitcher_rate(r) for r in opits]) if opits else np.array([LG])
    op_cnt = [_f(r.get("pitch_count"), 0.0) for r in opits]
    op_tgt = [_f(r.get("pitch_target"), 0.0) or 60.0 for r in opits]
    ob_rate = {int(r["pCode"]): batter_rate(r) for r in obats}
    ob_cnt = {int(r["pCode"]): _f(r.get("swing_count"), 0.0) for r in obats}
    ob_tgt = {int(r["pCode"]): _f(r.get("swing_target"), 14.0) or 14.0 for r in obats}

    # =================================================================
    # 1) 우리 투수: 이닝별 한계비용 체인 + 배분
    # =================================================================
    opp_lineup = context.get("opp_prev_offense") or []
    opp_lineup = [int(x) for x in opp_lineup if int(x) in ob_rate]
    if len(opp_lineup) < 9:
        # 직전 명단이 없으면 상대 타자 중 기대가치 상위 9명을 가정
        cand = sorted(ob_rate.keys(), key=lambda c: -(ob_rate[c] @ RUNW))
        opp_lineup = (opp_lineup + [c for c in cand if c not in opp_lineup])[:9]
    # 상대도 좋은 타자를 선두에 세운다고 보고, 가치 순위별 기대 타석(도달확률)으로 가중
    rc_o = reach_curve(0.66 * 0.97, 0.66 * 0.03)
    reach_o = [rc_o[k] + rc_o[k + 9] for k in range(9)]
    if opp_lineup:
        bmv = [bat_mult(ob_cnt[c], ob_tgt[c]) for c in opp_lineup]
        ranked_o = sorted(range(len(opp_lineup)),
                          key=lambda k: -(ob_rate[opp_lineup[k]] @ RUNW) * (0.6 + 0.4 * bmv[k]))
        wts = [0.0] * len(opp_lineup)
        for r_, k in enumerate(ranked_o):
            wts[k] = reach_o[r_] if r_ < 9 else 0.0
        p_vs = np.array([[mu_blend(log5(ob_rate[hc], p_rate[pi]), mu_def.get((pc, hc))) for hc in opp_lineup]
                         for pi, pc in enumerate(p_codes)])
        cost, _pp = pitcher_chains(p_vs, p_cnt, p_tgt, R, bat_mults=bmv, weights=wts)
    else:
        cost, _pp = pitcher_chains(log5(LG[None, :], p_rate), p_cnt, p_tgt, R)
    # 한계비용이 싼 순으로 R개 (투수별 k번째 이닝은 k-1번째 이후에만)
    import heapq
    heap = [(cost[i, 0], i, 0) for i in range(P)]
    heapq.heapify(heap)
    alloc = [0] * P
    for _ in range(R):
        if not heap:
            break
        cst, i, k = heapq.heappop(heap)
        alloc[i] += 1
        if k + 1 < R:
            heapq.heappush(heap, (cost[i, k + 1], i, k + 1))
    planned = [i for i in range(P) if alloc[i] > 0]
    pitcher_i = min(planned, key=lambda i: cost[i, 0]) if planned else int(np.argmin(cost[:, 0]))
    pitcher_code = p_codes[pitcher_i]

    # =================================================================
    # 2) 상대 투수 등판확률 분포 (이번 이닝)
    # =================================================================
    prev_p = context.get("opp_pitcher_pcode")
    prev_p = int(prev_p) if prev_p is not None and not (isinstance(prev_p, float) and math.isnan(prev_p)) else None
    opp_cost, _ = pitcher_chains(log5(LG[None, :], op_rate), op_cnt, op_tgt, 1)
    oc = opp_cost[:, 0]
    tau = 0.12
    w = np.exp(-(oc - oc.min()) / tau)
    w = w / w.sum()
    used = sum(1 for c in op_cnt if c > 0)
    if prev_p is not None and prev_p in op_codes and inning > 1:
        j0 = op_codes.index(prev_p)
        # 상대가 지금까지 투수를 몇 명 썼는지로 잔류율 추정
        stay_rate = 1.0 - (used - 1) / max(inning - 1, 1)
        stay_rate = min(max(stay_rate, 0.1), 0.9)
        pm0 = pit_mult(op_cnt[j0], op_tgt[j0])
        p_stay = stay_rate * (0.3 + 0.7 * max(0.0, (pm0 - 0.4) / 0.6))
        w = (1 - p_stay) * w
        w[j0] += p_stay
    w = 0.85 * w + 0.15 / len(w)
    keep = [j for j in range(len(w)) if w[j] > 0.01]
    wk = np.array([w[j] for j in keep])
    wk = wk / wk.sum()

    # =================================================================
    # 3) 타자 가치표
    # =================================================================
    grid = np.arange(0, CNT_MAX + 1e-9, 1.0 / CNT_STEP)             # 스윙수 격자
    G = len(grid)
    T_arr = np.array(b_tgt)[:, None]
    bm_grid = 1.0 - BAT_DROP / (1.0 + np.exp(-np.clip(BAT_STEEP / T_arr * (grid[None, :] - T_arr), -40, 40)))
    # 향후 이닝의 상대 투수 환경: 상대 투수진의 한계비용 체인을 배분해 '좋은 투수부터 쓴다'고 보면
    # 이닝이 갈수록 더 약한(또는 지친) 투수를 만난다 → 이닝 i의 예상 투수 사건확률·체력배수.
    env = [None] * R
    if OPP_ENV_W > 0 and R > 1 and opits:
        import heapq as _hq
        oc_r, op_p = pitcher_chains(log5(LG[None, :], op_rate), op_cnt, op_tgt, R)
        hp = [(oc_r[j, 0], j, 0) for j in range(len(op_codes))]
        _hq.heapify(hp)
        inc = []
        for _ in range(R):
            if not hp:
                break
            cst, j, k = _hq.heappop(hp)
            inc.append((cst, j, k))
            if k + 1 < R:
                _hq.heappush(hp, (oc_r[j, k + 1], j, k + 1))
        inc.sort()
        for i in range(1, min(R, len(inc))):
            _c, j, k = inc[i]
            mid = op_cnt[j] + float(op_p[j, :k].sum()) + 0.5 * float(op_p[j, k])
            pm_i = pit_mult(mid, op_tgt[j])
            rate_i = (1 - OPP_ENV_W) * LG + OPP_ENV_W * op_rate[j]
            pm_i = (1 - OPP_ENV_W) * PM_FUTURE + OPP_ENV_W * pm_i
            env[i] = (rate_i / rate_i.sum(), pm_i)

    def future_values(rate_p, pm_p):
        rates_bg = log5(b_rate, rate_p) if rate_p is not None else b_rate
        s_g = ALPHA * np.log(bm_grid / pm_p)                             # (B,G)
        rv, _q1, _q2, _pt = outcome_stats(np.repeat(rates_bg[:, None, :], G, axis=1), s_g)
        return (1 - b_bunt[:, None]) * rv + b_bunt[:, None] * BUNT_RV    # (B,G)

    val_future = future_values(None, PM_FUTURE)
    # 향후 이닝의 스윙수 불확실성(수비 3~5, 타석 수 변동)을 가우시안으로 평활
    tables = [None]
    for i in range(1, R):
        vf = val_future if env[i] is None else future_values(env[i][0], env[i][1])
        sd = 1.1 * math.sqrt(i) * CNT_STEP
        half = int(3 * sd) + 1
        ker = np.exp(-0.5 * (np.arange(-half, half + 1) / sd) ** 2)
        ker /= ker.sum()
        padded = np.pad(vf, ((0, 0), (half, half)), mode="edge")
        sm = np.array([np.convolve(row, ker, mode="valid") for row in padded])
        tables.append(sm.tolist())

    # 이번 이닝: 상대 투수 분포 기대값, 수비 여부(홈이면 수비 후 타격)에 따른 카운트
    def cur_value(bi, count_list):
        vals = []
        bc = b_codes[bi]
        rates = []
        ss = []
        for c_at in count_list:
            bm = bat_mult(c_at, b_tgt[bi])
            for jj, j in enumerate(keep):
                model = log5(b_rate[bi], op_rate[j])
                rates.append(mu_blend(model, mu_off.get((op_codes[j], bc))))
                pmj = pit_mult(op_cnt[j], op_tgt[j]) if opits else 1.0
                ss.append(ALPHA * math.log(bm / max(pmj, 1e-3)))
        rv, _a, _b, _c = outcome_stats(np.array(rates), np.array(ss))
        rv = rv.reshape(len(count_list), len(keep)) @ wk
        return (1 - b_bunt[bi]) * rv + b_bunt[bi] * BUNT_RV

    v0 = []   # v0[b] = (DH/원정 수비일 때 값, 홈에서 수비 후 값)
    for bi in range(B):
        c = b_cnt[bi]
        if home:
            vv = cur_value(bi, [c, c + 3.0, c + 4.0, c + 5.0])
            v0.append((float(vv[0]), float((vv[1] + vv[2] + vv[3]) / 3)))
        else:
            vv = cur_value(bi, [c])
            v0.append((float(vv[0]), float(vv[0])))

    # 이번 이닝 타순 도달확률 (슬롯 0 = 선두)
    q_avg = 0.66
    rc = reach_curve(q_avg * 0.97, q_avg * 0.03)
    slot_reach = sorted([rc[k] + rc[k + 9] for k in range(9)], reverse=True)

    # =================================================================
    # 4) 타자 스케줄 Tabu Search — 이닝마다 '정렬된 타순 x 도달확률'로 정확히 평가
    # =================================================================
    # 매 이닝 가장 좋은 타자를 선두에 세우므로 타순 k번째(가치순)의 기대 타석은 REACH[k].
    # 상위 3~4명이 이닝마다 거의 1타석씩, 하위 3명은 0.1타석 안팎 → 타격가치·타격 피로 모두 순위 의존.
    REACH = slot_reach                       # 가치순 정렬된 슬롯별 기대 타석
    SWA = PA_PER_MEMBER * SWINGS_PER_PA
    step = CNT_STEP
    gmax = G - 1
    bm_tab = bm_grid.tolist()
    ERR_UNIT = 0.0054                        # 수비 1이닝 기본 실책비용(런)

    # 평가 가속용 사전계산: 선수별 (카운트 격자 -> 수비 실책비용), 포지션 코드
    err_tab = [[ERR_UNIT * (2.0 - x) for x in row] for row in bm_tab]
    pos_code = [1 if p == "내야수" else 2 if p == "외야수" else 0 for p in b_pos]
    half_f = FIELD_SWINGS * 0.5
    reach9 = list(REACH)
    swr = [r * SWINGS_PER_PA for r in reach9]
    v0dh = [v[0] for v in v0]
    v0fd = [v[1] for v in v0]

    # 홈팀 9회말은 9회초 뒤 우리가 앞서 있으면 열리지 않는다 → 마지막 행 공격가치에 진행확률을 곱한다
    p9 = 1.0
    if USE_P9 and home:
        dsc = int(_f(context.get("my_score"), 0)) - int(_f(context.get("opponent_score"), 0))
        n_h, n_a = 9 - inning, 10 - inning
        if n_h <= 0:
            tail = [1.0, 0.28, 0.14, 0.07]
            p9 = 1.0 if dsc <= 0 else (tail[dsc] if dsc < 4 else 0.07 * 0.5 ** (dsc - 3))
        else:
            mean = dsc - 0.40
            sd = math.sqrt((n_h + n_a) * 0.85)
            p9 = 0.5 * (1.0 + math.erf((0.5 - mean) / (sd * math.sqrt(2.0))))
    last_row = R - 1

    def sim_from(i0, lineups, dhs, c_start, want_snaps=True):
        """이닝 i0부터 끝까지 순차 평가. lineups[i]: 9명 idx, dhs[i]: DH idx.
        반환: (이닝별 가치 리스트, 이닝 시작 카운트 스냅샷 리스트)"""
        c = list(c_start)
        vals_out = []
        snaps = []
        fs = FIELD_SWINGS
        _step, _hf, _et, _pc, _r9, _swr = step, half_f, err_tab, pos_code, reach9, swr
        for i in range(i0, R):
            if want_snaps:
                snaps.append(c[:])
            lu = lineups[i]
            dh = dhs[i]
            tab = tables[i]
            vs = [0.0] * 9
            errc = 0.0
            worst = 0.0
            n_if = 0
            n_of = 0
            for k, b in enumerate(lu):
                cb = c[b]
                if b == dh:
                    vs[k] = v0dh[b] if i == 0 else tab[b][int(cb * _step)]
                else:
                    if i == 0:
                        vs[k] = v0fd[b]
                    else:
                        vs[k] = tab[b][int((cb + fs) * _step)] if home else tab[b][int(cb * _step)]
                    e = _et[b][int((cb + _hf) * _step)]
                    errc += e
                    if e > worst:
                        worst = e
                    pc = _pc[b]
                    if pc == 1:
                        n_if += 1
                    elif pc == 2:
                        n_of += 1
            mism = (4 - n_if if n_if < 4 else 0) + (3 - n_of if n_of < 3 else 0)
            if mism:
                errc += 0.0625 * errc * mism          # 0.5 x 평균비용(errc/8) x 불일치 수
            order = sorted(range(9), key=vs.__getitem__, reverse=True)
            tot = 0.0
            for k2 in range(9):
                kk = order[k2]
                tot += vs[kk] * _r9[k2]
                c[lu[kk]] += _swr[k2]
            for b in lu:
                if b != dh:
                    c[b] += fs
            if i == last_row:
                tot *= p9
            vals_out.append(tot - (errc - worst))   # 가장 비싼 1명은 포수 자리(타구 0)로 보낸다
        return vals_out, snaps

    # --- 초기해 생성기 ---
    def init_forward(noise=0.0):
        """전진 그리디(이닝 순서대로 그 시점 가치 상위 9명). noise>0이면 rng 섭동(다중시작 다변화)."""
        lineups_, dhs_ = [], []
        c = list(b_cnt)
        for i in range(R):
            score = []
            for bi in range(B):
                if i == 0:
                    vv = max(v0[bi])
                else:
                    vv = tables[i][bi][min(int(c[bi] * step), gmax)]
                head = b_tgt[bi] - c[bi]
                s_ = vv - (0.0 if head > 6 else 0.02 * (6 - head))
                if noise:
                    s_ += noise * (rng.random() - 0.5)
                score.append(s_)
            order = sorted(range(B), key=lambda b: -score[b])[:9]
            lineups_.append(order)
            dhs_.append(order[0])
            for k2, b in enumerate(order):
                c[b] += REACH[k2] * SWINGS_PER_PA + (FIELD_SWINGS if b != order[0] else 0.0)
        return lineups_, dhs_

    def init_waterfill():
        """워터필링: 선수별 'u번째 출전의 한계가치'가 체력 때문에 감소(오목) → 한계가치가 큰 순으로
        9R개의 출전권을 배분하면 (이닝 구분을 뺀) 완화문제의 전역최적. 그 배분량을 이닝에 펼친다."""
        per_use = FIELD_SWINGS + PA_PER_MEMBER * SWINGS_PER_PA
        tab_mid = tables[min(1, R - 1)] if R > 1 else None

        def mval(bi, u):
            cc = b_cnt[bi] + u * per_use + 0.5 * per_use
            if tab_mid is None:
                return v0fd[bi]
            return tab_mid[bi][min(int(cc * step), gmax)] * PA_PER_MEMBER - err_tab[bi][min(int(cc * step), gmax)]
        import heapq as _hq
        hp = [(-mval(bi, 0), bi, 0) for bi in range(B)]
        _hq.heapify(hp)
        quota = [0] * B
        for _ in range(9 * R):
            if not hp:
                break
            _v, bi, u = _hq.heappop(hp)
            quota[bi] += 1
            if u + 1 < R:
                _hq.heappush(hp, (-mval(bi, u + 1), bi, u + 1))
        lineups_, dhs_ = [], []
        c = list(b_cnt)
        for i in range(R):
            cand = sorted(range(B), key=lambda b: (-quota[b], -(v0dh[b] if i == 0 else
                                                               tables[i][b][min(int(c[b] * step), gmax)])))
            order = cand[:9]
            if any(quota[b] <= 0 for b in order):
                order = sorted(range(B), key=lambda b: -(max(v0[b]) if i == 0 else
                                                         tables[i][b][min(int(c[b] * step), gmax)]))[:9]
            for b in order:
                quota[b] -= 1
            vals_i = [(v0dh[b] if i == 0 else tables[i][b][min(int(c[b] * step), gmax)]) for b in order]
            dh_ = order[max(range(9), key=lambda k: vals_i[k])]
            ranked = sorted(order, key=lambda b: -(v0dh[b] if i == 0 else tables[i][b][min(int(c[b] * step), gmax)]))
            lineups_.append(ranked)
            dhs_.append(dh_)
            for k2, b in enumerate(ranked):
                c[b] += REACH[k2] * SWINGS_PER_PA + (FIELD_SWINGS if b != dh_ else 0.0)
        return lineups_, dhs_

    # --- Tabu Search 1회 (한 초기해에서) ---
    def tabu_run(lineups, dhs, iters):
        lineups = [l[:] for l in lineups]
        dhs = dhs[:]
        inn_vals, snaps = sim_from(0, lineups, dhs, b_cnt)
        cur_obj = sum(inn_vals)
        best_obj = cur_obj
        best_l = [l[:] for l in lineups]
        best_d = dhs[:]
        tabu = {}
        no_imp = 0
        it = 0
        while it < iters:
            it += 1
            if time.perf_counter() - t_start > TIME_SAFETY:
                break
            best_mv = None
            best_val = -1e18
            for _ in range(TABU_CANDS):
                i = int(R * (rng.random() ** 1.3))
                if i >= R:
                    i = R - 1
                lu = lineups[i]
                u = rng.random()
                if u < P_SWAP:
                    # (a) 이닝 i: 출전 a <-> 벤치 b
                    pos = int(rng.random() * 9)
                    a = lu[pos]
                    inset = set(lu)
                    bench = [x for x in range(B) if x not in inset]
                    if not bench:
                        continue
                    b = bench[int(rng.random() * len(bench))]
                    is_tabu = tabu.get((b, i), -1) >= it
                    nl = lu[:]
                    nl[pos] = b
                    nd = b if dhs[i] == a else dhs[i]
                    changes = ((i, nl, nd),)
                    attrs = ((a, i),)
                    i_min = i
                elif u < P_SWAP + P_DH:
                    # (b) 이닝 i: DH <-> 수비수 역할 교환
                    b = lu[int(rng.random() * 9)]
                    if b == dhs[i]:
                        continue
                    is_tabu = tabu.get((b, i, "d"), -1) >= it
                    changes = ((i, lu, b),)
                    attrs = ((dhs[i], i, "d"),)
                    i_min = i
                else:
                    # (c) 이닝 교차 이동: a는 i에서 j로, b는 j에서 i로 (선수별 출전 총량은 그대로, 시점만 바뀜)
                    if R < 2:
                        continue
                    j = int(rng.random() * R)
                    if j == i:
                        continue
                    lj = lineups[j]
                    si, sj = set(lu), set(lj)
                    only_i = [x for x in lu if x not in sj]
                    only_j = [x for x in lj if x not in si]
                    if not only_i or not only_j:
                        continue
                    a = only_i[int(rng.random() * len(only_i))]
                    b = only_j[int(rng.random() * len(only_j))]
                    is_tabu = tabu.get((a, i), -1) >= it or tabu.get((b, j), -1) >= it
                    nli = [b if x == a else x for x in lu]
                    nlj = [a if x == b else x for x in lj]
                    ndi = b if dhs[i] == a else dhs[i]
                    ndj = a if dhs[j] == b else dhs[j]
                    changes = ((i, nli, ndi), (j, nlj, ndj))
                    attrs = ((a, i), (b, j))
                    i_min = min(i, j)
                old = [(k, lineups[k], dhs[k]) for k, _l, _d in changes]
                for k, l_, d_ in changes:
                    lineups[k], dhs[k] = l_, d_
                nv, _s = sim_from(i_min, lineups, dhs, snaps[i_min], False)
                for k, l_, d_ in old:
                    lineups[k], dhs[k] = l_, d_
                new_obj = sum(inn_vals[:i_min]) + sum(nv)
                if is_tabu and new_obj <= best_obj + 1e-12:
                    continue
                if new_obj > best_val:
                    best_val = new_obj
                    best_mv = (changes, attrs, i_min)
            if best_mv is None:
                continue
            changes, attrs, i_min = best_mv
            for k, l_, d_ in changes:
                lineups[k], dhs[k] = l_, d_
            nv, ns = sim_from(i_min, lineups, dhs, snaps[i_min])
            inn_vals = inn_vals[:i_min] + nv
            snaps = snaps[:i_min] + ns
            cur_obj = sum(inn_vals)
            for at in attrs:
                tabu[at] = it + TABU_TENURE
            if cur_obj > best_obj + 1e-12:
                best_obj = cur_obj
                best_l = [l[:] for l in lineups]
                best_d = dhs[:]
                no_imp = 0
            else:
                no_imp += 1
                if no_imp > STAG_LIMIT:
                    lineups = [l[:] for l in best_l]
                    dhs = best_d[:]
                    inn_vals, snaps = sim_from(0, lineups, dhs, b_cnt)
                    cur_obj = sum(inn_vals)
                    no_imp = 0
        return best_obj, best_l, best_d

    # --- 다중시작: 서로 다른 초기해에서 독립 탐색 → 최고해 채택 ---
    iters = TABU_ITERS if R > 1 else 60
    starts = [init_forward()]
    if R > 1 and N_STARTS >= 2:
        starts.append(init_waterfill())
    while len(starts) < (N_STARTS if R > 1 else 1):
        starts.append(init_forward(noise=0.04))
    best_obj, best_l, best_d = -1e18, None, None
    for sl, sd in starts:
        o_, l_, d_ = tabu_run(sl, sd, iters)
        if o_ > best_obj:
            best_obj, best_l, best_d = o_, l_, d_
    # 최고해에서 한 번 더 집중 탐색(intensification)
    if R > 1 and INTENSIFY_ITERS > 0:
        o_, l_, d_ = tabu_run(best_l, best_d, INTENSIFY_ITERS)
        if o_ > best_obj:
            best_obj, best_l, best_d = o_, l_, d_

    best_rl = [[0] * R for _ in range(B)]
    for i in range(R):
        for b in best_l[i]:
            best_rl[b][i] = 2 if b == best_d[i] else 1

    # =================================================================
    # 5) 이번 이닝 명단 확정: 수비 위치 배정 + 타순
    # =================================================================
    lineup = [b for b in range(B) if best_rl[b][0]]
    dh_list = [b for b in lineup if best_rl[b][0] == 2]
    dh = dh_list[0]
    fielders = [b for b in lineup if b != dh]

    def err_cost(bi, grp):
        base = BASE_ERR[grp]
        mm = 1.5 if b_pos[bi] != grp else 1.0
        fm = bat_mult(b_cnt[bi] + FIELD_SWINGS * 0.5 + (0 if home else SWA), b_tgt[bi])
        return SHARE[grp] * BIP_PER_HALF * base * MEAN_ERR_MULT * mm * (1 + (1 - fm)) * ERR_RUN_COST

    ec = {(bi, g): err_cost(bi, g) for bi in fielders for g in ("내야수", "외야수")}
    best_assign, best_c = None, 1e18
    import itertools
    for ci in range(8):
        rest = [fielders[k] for k in range(8) if k != ci]
        for ifs in itertools.combinations(range(7), 4):
            s = 0.0
            ifset = set(ifs)
            for k in range(7):
                s += ec[(rest[k], "내야수" if k in ifset else "외야수")]
            if s < best_c - 1e-15:
                best_c = s
                best_assign = (fielders[ci], [rest[k] for k in ifs], [rest[k] for k in range(7) if k not in ifset])
    catcher, ifl, ofl = best_assign

    defense_b = ifl + ofl + [catcher, dh]
    defense = [b_codes[b] for b in defense_b] + [pitcher_code]

    vals = {b: (v0[b][1] if b != dh else v0[b][0]) for b in lineup}
    ranked = sorted(lineup, key=lambda b: -vals[b])
    if ORDER_MARKOV:
        ranked = _markov_order(ranked, dh, home, b_cnt, b_tgt, b_rate, b_codes, b_bunt, keep, wk,
                               op_rate, op_codes, op_cnt, op_tgt, bool(opits), mu_off)
    offense = [None] * 9
    for k, b in enumerate(ranked):
        offense[(start + k) % 9] = b_codes[b]

    # 최종 검사
    if (len(set(defense)) != 10 or set(offense) != set(defense[:9]) or defense[9] not in p_set):
        return _fallback(my_team, context)
    return {"defense": [int(x) for x in defense], "offense": [int(x) for x in offense]}

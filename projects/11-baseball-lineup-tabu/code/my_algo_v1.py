"""
my_algo_v1.py
=============
KBO 시뮬레이터 제출용 알고리즘 v1.

핵심 아이디어
-------------
이 문제는 "매 이닝 반복되는 자원배분 문제"다. 야수 체력은 회복되지 않고,
팀 전체 공급(약 28명 x 10.5스윙 = 294)이 9이닝 수요(약 352)보다 적다.
즉 아무도 안 지치게 하는 건 불가능하고, **누구의 체력을 어디에 쓸지**가 전부다.

문제를 3층으로 분해한다.

  [상위] 이번 이닝에 쓸 야수 9명 집합 S 선택  -> Tabu Search
         (C(28,9) ~ 690만 가지. 진짜 어려운 부분)
  [하위] S를 수비 슬롯 9칸 / 타순 9칸에 배정   -> 헝가리안 알고리즘
         (각각 9x9 할당문제라 O(9^3)에 전역최적이 나온다. 근사할 이유가 없다)
  [별도] 투수 1명                               -> 전수탐색 (후보 수십 명)

즉 메타휴리스틱은 정확법으로 못 푸는 '집합 선택'에만 쓴다.
(수업 분류: exact = 헝가리안/전수탐색, metaheuristic = Tabu Search)

수비 배정과 타순이 독립인 이유
------------------------------
엔진 규약상 defense의 인덱스는 '수비 포지션', offense의 인덱스는 '타순'이고
둘 사이에 아무 연결이 없다. 같은 9명이라는 것만 공유한다. 유일한 결합은
"DH 자리는 수비를 안 뛰므로 체력을 덜 쓴다"는 점뿐이라, 이것만 따로 처리하면
두 문제를 분리해서 각각 정확히 풀 수 있다.

엔진 상수는 kbo_sim/{fatigue,probability,traits,defense}.py에서 복제했다.
엔진이 바뀌면 여기도 맞춰야 한다.
"""
import math
import time

import pandas as pd

# =====================================================================
# 1. 엔진 복제 상수
# =====================================================================
BAT_STEEPNESS, BAT_MAX_DROP = 16.0, 0.63      # 야수: 목표치 근처에서 절벽처럼 떨어짐
PIT_STEEPNESS, PIT_MAX_DROP = 6.5, 0.73       # 투수: 완만하지만 더 깊게
FATIGUE_ALPHA = 0.86                           # 체력비 -> 사건확률 배수 지수

# traits.BASE_ERROR_RATE 현재값. (교수님 tabu 예제는 구버전 1/1.5배 값이 박혀 있다)
BASE_ERROR_RATE = {"포수": 0.015, "내야수": 0.033, "외야수": 0.021, "투수": 0.027}
MISMATCH_ERROR_MULT = 1.5
MEAN_ERROR_MULT = 1.15                         # 개인 실책성향 U(0.5,1.8)의 평균

FIELD_SWINGS_PER_INNING = 4.0                  # 수비 1이닝 = 스윙 3~5회의 평균
SWINGS_PER_PA = 1.555
PITCHES_PER_PA = 3.33
OUT_RATE_PER_PA = 0.66

# 세이버메트릭스 선형 가중치 (아웃 대비 득점가치)
RUN_VALUE = {"BB": 0.63, "HBP": 0.66, "1B": 0.78, "2B": 1.09,
             "3B": 1.40, "HR": 1.72, "SO": -0.02, "OUT": 0.0}
EVENTS = ("BB", "HBP", "1B", "2B", "3B", "HR", "SO", "OUT")
FAVORABLE = ("BB", "HBP", "1B", "2B", "3B", "HR")
PRIOR = {"BB": 0.090, "HBP": 0.015, "1B": 0.170, "2B": 0.045,
         "3B": 0.005, "HR": 0.025, "SO": 0.190, "OUT": 0.460}
PRIOR_PA, PRIOR_TBF = 60.0, 80.0
MATCHUP_SHRINK_PA = 15.0

# 타구가 각 수비 슬롯으로 갈 확률. defense._choose_fielder를 그대로 적분해서 구했다.
#   GB(0.45): 내야 4칸에 0.225씩 + 투수 0.10
#   FB(0.34): 12%는 내야(4칸 균등), 88%는 외야(3칸 균등)
#   LD(0.21): 외야 3칸 균등
# -> 내야 각 0.1115 / 외야 각 0.1697 / 포수 0.0 (엔진은 포수에게 타구를 안 보낸다)
CHANCE_SHARE = (0.1115, 0.1115, 0.1115, 0.1115, 0.1697, 0.1697, 0.1697, 0.0)
BALLS_IN_PLAY_PER_INNING = 2.2                 # 이닝당 인플레이 아웃 타구 수
ERROR_RUN_COST = 0.50                          # 실책 1개의 기대 실점

SLOT_POS = ["내야수", "내야수", "내야수", "내야수",
            "외야수", "외야수", "외야수", "포수", "DH"]
DH_SLOT = 8
LAST_INNING = 9

# =====================================================================
# 2. 탐색 파라미터
# =====================================================================
# 체력 기회비용 할인율. 잠재가격 모델에서는 이론상 1.0(스윙 1회는 1대1로 미래를 깎음)이
# 맞지만, 미래 사용이 불확실하고 경기가 먼저 끝날 수도 있어 약간 할인한다. 튜닝 대상.
FUTURE_COST_W = 0.85
REUSE_FRACTION = 0.45       # 남은 이닝 중 그 선수를 다시 쓸 법한 비율
REPLACEMENT_RANK = 12       # 대체선수 기준 순위 (매 이닝 9명 + 로테이션을 감안)
TS_ITERS = 90               # Tabu 반복
NEIGHBORS_PER_ITER = 24
TABU_TENURE = 7
STAGNATION_LIMIT = 20
SAFETY_MARGIN_SEC = 3.0     # fork 오버헤드까지 감안해 넉넉히


def _num(v, default):
    """None/NaN이면 default, 0.0 같은 유효 실측값이면 그대로. (0은 falsy라 `or`를 쓰면 안 된다)"""
    return default if v is None or pd.isna(v) else v


# =====================================================================
# 3. 헝가리안 알고리즘 (9x9 할당문제 전역최적, O(n^3))
# =====================================================================
def hungarian_max(value):
    """value[i][j] = 행 i를 열 j에 배정했을 때의 가치. 총합을 최대화하는 배정을 반환.
    반환: (assign, total)  assign[i] = 행 i에 배정된 열 번호.

    내부적으로는 비용 최소화(JV 스타일 O(n^3))로 풀고 부호만 뒤집는다."""
    n = len(value)
    cost = [[-value[i][j] for j in range(n)] for i in range(n)]
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)      # p[j] = 열 j에 배정된 행 (1-based, 0=미배정)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = -1
            row = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    assign = [0] * n
    total = 0.0
    for j in range(1, n + 1):
        assign[p[j] - 1] = j - 1
        total += value[p[j] - 1][j - 1]
    return assign, total


# =====================================================================
# 4. 체력 / 확률 모델 (엔진 재현)
# =====================================================================
def _sigmoid_mult(count, target, steepness, max_drop):
    """엔진 fatigue.performance_multiplier와 동일. 1.0=쌩쌩, (1-max_drop)=탈진."""
    target = target if target > 0 else 1.0
    x = (steepness / target) * (count - target)
    if x > 40:
        sig = 1.0
    elif x < -40:
        sig = 0.0
    else:
        sig = 1.0 / (1.0 + math.exp(-x))
    return 1.0 - max_drop * sig


def bat_mult(prof, extra_swings=0.0):
    """스윙을 extra_swings만큼 '더 했다고 치고' 계산. 선반영이 핵심 —
    현재 health_pct만 보면 절벽이 오는 걸 한 박자 늦게 안다."""
    return _sigmoid_mult(prof["swings"] + extra_swings, prof["swing_target"],
                         BAT_STEEPNESS, BAT_MAX_DROP)


def pit_mult(prof, extra_pitches=0.0):
    return _sigmoid_mult(prof["pitches"] + extra_pitches, prof["pitch_target"],
                         PIT_STEEPNESS, PIT_MAX_DROP)


def _target_from_health(health_pct, max_drop, count, steepness):
    """swing_target/pitch_target이 결측일 때 health_pct에서 역산."""
    mult = (1.0 - max_drop) + (max(0.0, min(100.0, health_pct)) / 100.0) * max_drop
    ratio = (1.0 - mult) / max_drop
    if ratio <= 1e-9 or ratio >= 1 - 1e-9 or count <= 0:
        return None
    logit = math.log(ratio / (1.0 - ratio))
    denom = steepness + logit
    return count * steepness / denom if denom > 1e-9 else None


def _event_rates(row, is_pitcher):
    """실측 사건 횟수 + 리그 사전분포(축소추정). 1타석 1안타짜리가 1위로 올라오는 걸 막는다."""
    n = float(_num(row.get("TBF_eff" if is_pitcher else "PA_eff"),
                   _num(row.get("TBF" if is_pitcher else "PA"), 0.0)))
    h = float(_num(row.get("H"), 0.0))
    d = float(_num(row.get("2B"), 0.0))
    t = float(_num(row.get("3B"), 0.0))
    hr = float(_num(row.get("HR"), 0.0))
    bb = float(_num(row.get("BB"), 0.0))
    hbp = float(_num(row.get("HBP"), 0.0))
    so = float(_num(row.get("SO"), 0.0))
    counts = {"BB": bb, "HBP": hbp, "1B": max(h - d - t - hr, 0.0), "2B": d, "3B": t,
              "HR": hr, "SO": so, "OUT": max(n - h - bb - hbp - so, 0.0)}
    k = PRIOR_TBF if is_pitcher else PRIOR_PA
    vals = {ev: max(counts[ev], 0.0) + k * PRIOR[ev] for ev in EVENTS}
    total = sum(vals.values())
    return {ev: v / total for ev, v in vals.items()}


def _blend_matchup(rate, mrow):
    """맞대결 실적을 표본크기 비례로 섞는다 (엔진과 동일한 축소상수)."""
    if mrow is None:
        return rate
    pa = float(_num(mrow.get("PA"), 0.0))
    if pa <= 0:
        return rate
    h = float(_num(mrow.get("H"), 0.0))
    d = float(_num(mrow.get("2B"), 0.0))
    t = float(_num(mrow.get("3B"), 0.0))
    hr = float(_num(mrow.get("HR"), 0.0))
    bb = float(_num(mrow.get("BB"), 0.0))
    hbp = float(_num(mrow.get("HBP"), 0.0))
    so = float(_num(mrow.get("SO"), 0.0))
    emp = {"BB": bb / pa, "HBP": hbp / pa, "1B": max(h - d - t - hr, 0.0) / pa,
           "2B": d / pa, "3B": t / pa, "HR": hr / pa, "SO": so / pa,
           "OUT": max(pa - h - bb - hbp - so, 0.0) / pa}
    w = pa / (pa + MATCHUP_SHRINK_PA)
    mixed = {ev: w * emp[ev] + (1 - w) * rate[ev] for ev in EVENTS}
    total = sum(mixed.values())
    return {ev: v / total for ev, v in mixed.items()}


def _runs_per_pa(rate, batter_mult, pitcher_mult):
    """체력을 엔진과 같은 방식으로 확률에 반영하고 기대 득점가치를 낸다.
    유리사건 x (타자배수/투수배수)^0.86, 불리사건은 그 역수, 이후 재정규화."""
    factor = (batter_mult / max(pitcher_mult, 1e-3)) ** FATIGUE_ALPHA
    inv = 1.0 / max(factor, 1e-3)
    adj = {ev: rate[ev] * (factor if ev in FAVORABLE else inv) for ev in EVENTS}
    total = sum(adj.values())
    return sum(RUN_VALUE[ev] * v / total for ev, v in adj.items())


def pa_probability_by_turn():
    """선두타자 기준 t번째 타자가 이번 이닝에 타석에 설 확률 = 앞 t타석의 아웃이 3개 미만일 확률.
    결과: [1.00, 1.00, 1.00, 0.71, 0.42, 0.22, 0.11, 0.05, 0.02]
    앞 3자리가 전체 타석의 66%를 먹는다."""
    q = OUT_RATE_PER_PA
    probs = []
    for t in range(9):
        p = 0.0
        for k in (0, 1, 2):
            if k > t:
                break
            comb = (1.0, float(t), t * (t - 1) / 2.0)[k]
            p += comb * (q ** k) * ((1 - q) ** (t - k))
        probs.append(min(1.0, p))
    return probs


TURN_PA = pa_probability_by_turn()
EXP_PA_PER_INNING = sum(TURN_PA)
AVG_PA_PER_SLOT = EXP_PA_PER_INNING / 9.0


# =====================================================================
# 5. 프로필 구축
# =====================================================================
def build_profiles(my_team):
    bat, pit = {}, {}
    for row in my_team.to_dict("records"):
        pcode = int(row["pCode"])
        health = float(_num(row.get("health_pct"), 100.0))
        if row["role"] == "타자":
            swings = float(_num(row.get("swing_count"), 0.0))
            target = _num(row.get("swing_target"), None)
            if target is None:
                target = _target_from_health(health, BAT_MAX_DROP, swings, BAT_STEEPNESS) or 10.5
            bat[pcode] = {"pos": row["position"], "rate": _event_rates(row, False),
                          "swings": swings, "swing_target": float(target)}
        else:
            pitches = float(_num(row.get("pitch_count"), 0.0))
            target = _num(row.get("pitch_target"), None)
            if target is None:
                npg = _num(row.get("NP_per_G"), None)
                if npg is None:
                    g = float(_num(row.get("G"), 1.0)) or 1.0
                    npg = float(_num(row.get("NP"), 20.0)) / max(g, 1.0)
                target = _target_from_health(health, PIT_MAX_DROP, pitches,
                                             PIT_STEEPNESS) or float(npg) * 0.70
            pit[pcode] = {"rate": _event_rates(row, True), "pitches": pitches,
                          "pitch_target": max(float(target), 10.0)}
    return bat, pit


def opponent_pitcher_mult(opponent_team, pcode):
    """이번 이닝 상대 투수(직전 이닝 기준)의 예상 체력배수. 1회엔 정보가 없으므로 1.0."""
    if pcode is None or opponent_team is None or opponent_team.empty:
        return 1.0
    rows = opponent_team[opponent_team["pCode"] == pcode]
    if rows.empty:
        return 1.0
    row = rows.iloc[0]
    pitches = float(_num(row.get("pitch_count"), 0.0))
    target = _num(row.get("pitch_target"), None)
    if target is None:
        target = float(_num(row.get("NP_per_G"), 20.0)) * 0.70
    half_inning = 0.5 * EXP_PA_PER_INNING * PITCHES_PER_PA
    return _sigmoid_mult(pitches + half_inning, max(float(target), 10.0),
                         PIT_STEEPNESS, PIT_MAX_DROP)


def build_matchup_index(matchups, pitcher_pcode):
    if matchups is None or matchups.empty or pitcher_pcode is None:
        return {}
    if "pitcherPCode" not in matchups.columns:
        return {}
    sub = matchups[matchups["pitcherPCode"] == pitcher_pcode]
    return {int(r["hitterPCode"]): r for r in sub.to_dict("records")}


# =====================================================================
# 6. 평가기 — 모든 값의 단위는 '기대 득점(런)'
# =====================================================================
class Evaluator:
    def __init__(self, bat, pit, opp_mult, mindex, inning):
        self.bat, self.pit = bat, pit
        self.opp_mult = opp_mult
        self.mindex = mindex
        self.inning = inning
        self.horizon = max(0, LAST_INNING - inning)
        # 남은 이닝이 많을수록 지금 체력을 태우는 게 비싸다. 9회엔 0 -> 전부 태운다.
        self.future_innings = self.horizon * REUSE_FRACTION
        self._rate = {}
        self._fresh = {}
        self._shadow = {}
        # 대체선수 수준: 매 이닝 9명을 쓰므로 '벤치에서 처음 올라올 선수' 근방이 기준이다.
        vals = sorted((self.fresh_value(p) for p in bat), reverse=True)
        idx = min(REPLACEMENT_RANK - 1, len(vals) - 1)
        self.replacement = vals[idx] if vals else 0.0

    def rate_vs_opp(self, p):
        r = self._rate.get(p)
        if r is None:
            r = _blend_matchup(self.bat[p]["rate"], self.mindex.get(p))
            self._rate[p] = r
        return r

    def fresh_value(self, p):
        v = self._fresh.get(p)
        if v is None:
            v = _runs_per_pa(self.rate_vs_opp(p), 1.0, 1.0)
            self._fresh[p] = v
        return v

    def offense_runs(self, p, exp_pa, extra_swings):
        """이번 이닝 그 선수의 기대 득점 기여. 체력은 이닝 중간 시점으로 평가."""
        mult = bat_mult(self.bat[p], extra_swings * 0.5)
        return exp_pa * _runs_per_pa(self.rate_vs_opp(p), mult, self.opp_mult)

    def waste_cost(self, p, waste_swings):
        """수비로 태우는 스윙의 기회비용. **타석 스윙은 여기 들어가지 않는다.**

        왜 타석 스윙은 비용이 아닌가:
        지금 1타석을 서면 1.555스윙을 쓰지만 그 대가로 1타석의 득점가치를 얻는다.
        그 스윙을 아꼈다면 나중에 1타석을 더 설 뿐이다 -- 순손실이 0인 시점 이동일 뿐.
        반면 수비 4스윙은 아무 득점도 만들지 않고 예산만 태운다. 이게 순수 낭비다.
        (이걸 구분하지 않으면 '좋은 타자일수록 비싸다'가 되어 오히려 기피하게 된다)

        [잠재가격(shadow price) 모델]
        체력은 회복되지 않으므로 선수 한 명의 잔여 스윙(target - count)은 유한한 예산이다.
        그 예산을 여기서 쓰면 나중에 못 쓴다. 따라서 스윙 1회의 가치는

            shadow(p) = max(0, 그 선수 타석가치 - 대체선수 타석가치) / 타석당 스윙수

        '대체선수 대비 잉여'인 이유: 그의 예산이 바닥나도 경기가 멈추는 게 아니라
        벤치의 다음 선수가 그 자리를 메운다. 진짜 손실은 그 차이뿐이다.

        이 모델이 자동으로 만들어내는 전략:
          - 하위 타자(잉여 ~0)는 아무리 굴려도 비용이 0  -> 초반에 태워버려도 공짜
          - 이미 예산이 바닥난 선수도 비용 0            -> 수비 자리에 무한 재투입 가능
          - 상위 타자는 스윙 하나가 비싸다              -> 수비 없는 DH로 피신시킴
          - 9회(horizon=0)에는 남은 예산이 무가치       -> 전부 태움

        앞의 시그모이드(bat_mult)는 '지금 이 선수가 얼마나 망가져 있나'를 담당하고,
        여기는 '지금 쓰면 나중에 뭘 잃나'를 담당한다. 두 효과는 서로 다르다."""
        if waste_swings <= 0.0:
            return 0.0
        sp = self.shadow_price(p)
        if sp <= 0.0:
            return 0.0                      # 대체선수급 -> 태워도 잃을 게 없다
        b = self.bat[p]
        budget = b["swing_target"] - b["swings"]
        if budget <= 0.0:
            return 0.0                      # 이미 바닥 -> 무한 재투입 가능
        usable = min(waste_swings, budget)  # 예산을 넘는 소모분은 비용이 아니다
        # 남은 이닝이 그 예산을 다 소화할 수 있을 때만 온전한 비용. 9회엔 0.
        future_use = self.future_innings * (AVG_PA_PER_SLOT * SWINGS_PER_PA
                                            + FIELD_SWINGS_PER_INNING)
        utilization = min(1.0, future_use / budget)
        return FUTURE_COST_W * usable * sp * utilization

    def shadow_price(self, p):
        """스윙 1회의 기회비용 = (그 선수 타석가치 - 대체선수 타석가치) / 타석당 스윙수."""
        v = self._shadow.get(p)
        if v is None:
            v = max(0.0, self.fresh_value(p) - self.replacement) / SWINGS_PER_PA
            self._shadow[p] = v
        return v

    def error_runs(self, p, slot, extra_swings):
        """수비 실책 기대실점. 계산해보면 이닝당 0.01런 수준이라 사실상 미미하다.
        -> 포지션 맞추려고 훨씬 나쁜 타자를 쓰는 건 손해라는 결론이 여기서 나온다."""
        if slot == DH_SLOT:
            return 0.0
        want = SLOT_POS[slot]
        b = self.bat[p]
        mult = bat_mult(b, extra_swings * 0.5)
        pe = BASE_ERROR_RATE[want] * MEAN_ERROR_MULT
        if b["pos"] != want:
            pe *= MISMATCH_ERROR_MULT
        pe *= (1.0 + (1.0 - mult))
        pe = max(0.001, min(pe, 0.35))
        return BALLS_IN_PLAY_PER_INNING * CHANCE_SHARE[slot] * pe * ERROR_RUN_COST

    # ---- 투수 -------------------------------------------------------
    def pitcher_value(self, p):
        """이닝을 1/6, 1/2, 5/6 지점으로 나눠 투구수 누적에 따른 실점 억제력을 적분.
        NP/G가 낮은 불펜(target ~14)은 한 이닝도 못 버티는 게 그대로 드러난다."""
        prof = self.pit[p]
        inning_pitches = EXP_PA_PER_INNING * PITCHES_PER_PA
        runs = 0.0
        for frac in (1.0 / 6.0, 0.5, 5.0 / 6.0):
            m = pit_mult(prof, inning_pitches * frac)
            runs += _runs_per_pa(prof["rate"], 1.0, m) * (EXP_PA_PER_INNING / 3.0)
        value = -runs
        if self.future_innings > 0.0:
            drop = pit_mult(prof, 0.0) - pit_mult(prof, inning_pitches)
            if drop > 0.0:
                strength = abs(_runs_per_pa(prof["rate"], 1.0, 1.0)) * EXP_PA_PER_INNING
                value -= FUTURE_COST_W * self.future_innings * drop * strength
        return value


# =====================================================================
# 7. 가치 행렬 사전계산
# =====================================================================
def build_matrices(bat, ev, start_index):
    """모든 선수에 대해 (타순 9칸) / (수비 9칸) 가치를 미리 계산한다.

    Tabu가 집합 S를 수천 번 평가하므로, 매번 다시 계산하면 시간을 다 먹는다.
    한 번 만들어두면 이후 집합 평가는 행렬 조회 + 헝가리안뿐이다.

    분리 방식 (이중계산 방지):
      ORD[p][turn] = 타격가치        (타석 스윙은 비용이 아니므로 순수 수익만)
      DEF[p][slot] = -실책비용 - 수비낭비비용   (slot 0~7)
      DEF[p][DH]   = 0               (수비를 안 뛰므로 낭비도 실책도 없다)

    DH 자리의 우위가 '수비 슬롯의 비용'으로 표현되므로, 낭비비용이 가장 비싼 선수
    (= 최고 타자)가 자동으로 DH로 간다.
    """
    players = list(bat)
    exp_pa_turn = [TURN_PA[(i - start_index) % 9] for i in range(9)]
    sw_field = AVG_PA_PER_SLOT * SWINGS_PER_PA + FIELD_SWINGS_PER_INNING

    ORD, DEF = {}, {}
    for p in players:
        ORD[p] = [ev.offense_runs(p, exp_pa_turn[i],
                                  exp_pa_turn[i] * SWINGS_PER_PA + FIELD_SWINGS_PER_INNING)
                  for i in range(9)]
        waste = ev.waste_cost(p, FIELD_SWINGS_PER_INNING)
        row_d = [-ev.error_runs(p, s, sw_field) - waste for s in range(8)]
        row_d.append(0.0)
        DEF[p] = row_d

    return ORD, DEF, exp_pa_turn


def score_set(S, ORD, DEF):
    """집합 S의 가치 = 최적 타순 배정 + 최적 수비 배정. 둘 다 헝가리안으로 전역최적."""
    _, v_ord = hungarian_max([ORD[p] for p in S])
    _, v_def = hungarian_max([DEF[p] for p in S])
    return v_ord + v_def


# =====================================================================
# 8. 상위 문제 — Tabu Search로 9명 집합 선택
# =====================================================================
def tabu_select_set(bat, ev, ORD, DEF, rng, deadline):
    players = list(bat)
    if len(players) <= 9:
        return list(players) + [players[0]] * (9 - len(players))

    # 초기해: 타순 가치 합이 큰 순으로 9명 (탐욕)
    ranked = sorted(players, key=lambda p: max(ORD[p]) + max(DEF[p]), reverse=True)
    cur = ranked[:9]
    cur_val = score_set(cur, ORD, DEF)
    best, best_val = list(cur), cur_val

    tabu = {}          # player -> 이 반복 전까지 재투입 금지
    stagnant = 0

    for it in range(TS_ITERS):
        if time.perf_counter() > deadline:
            break
        in_use = set(cur)
        bench = [p for p in players if p not in in_use]
        if not bench:
            break

        cand, cand_val, cand_out = None, float("-inf"), None
        for _ in range(NEIGHBORS_PER_ITER):
            i = rng.randrange(9)
            newp = bench[rng.randrange(len(bench))]
            out_p = cur[i]
            nxt = list(cur)
            nxt[i] = newp
            val = score_set(nxt, ORD, DEF)
            # 타부: 방금 뺀 선수를 곧바로 도로 넣는 걸 금지 (열망 기준으로 예외)
            if tabu.get(newp, -1) > it and val <= best_val:
                continue
            if val > cand_val:
                cand, cand_val, cand_out = nxt, val, out_p

        if cand is None:
            continue
        cur, cur_val = cand, cand_val
        tabu[cand_out] = it + TABU_TENURE

        if cand_val > best_val + 1e-12:
            best, best_val = list(cur), cand_val
            stagnant = 0
        else:
            stagnant += 1
            if stagnant >= STAGNATION_LIMIT:
                # 다변화: 최고해에서 재출발하되 3명을 벤치로 교체
                cur = list(best)
                bench2 = [p for p in players if p not in set(cur)]
                for _ in range(min(3, len(bench2))):
                    cur[rng.randrange(9)] = bench2.pop(rng.randrange(len(bench2)))
                cur_val = score_set(cur, ORD, DEF)
                tabu.clear()
                stagnant = 0

    return best


# =====================================================================
# 9. 하위 문제 — 확정된 9명의 수비/타순 정밀 배정
# =====================================================================
def finalize(S, ev, exp_pa_turn, ORD, DEF):
    """집합 탐색 때는 근사(DH 여부를 평균으로 처리)를 썼으므로,
    확정된 9명에 대해서만 두 할당문제를 교대로 한 번 더 정확히 푼다."""
    # 1차: 수비 슬롯 배정
    d_assign, _ = hungarian_max([DEF[p] for p in S])
    slot_of = {S[i]: d_assign[i] for i in range(9)}

    # 2차: 그 배정을 알고 타순을 다시 푼다 (DH는 필드 스윙 0이라 체력배수가 더 좋다)
    ord_mat = []
    for p in S:
        field = 0.0 if slot_of[p] == DH_SLOT else FIELD_SWINGS_PER_INNING
        ord_mat.append([ev.offense_runs(p, exp_pa_turn[i],
                                        exp_pa_turn[i] * SWINGS_PER_PA + field)
                        for i in range(9)])
    o_assign, _ = hungarian_max(ord_mat)
    turn_of = {S[i]: o_assign[i] for i in range(9)}

    # 3차: 타순이 정해졌으니 실제 기대타석으로 수비를 다시 푼다
    def_mat = []
    for p in S:
        epa = exp_pa_turn[turn_of[p]]
        row = []
        for s in range(9):
            field = 0.0 if s == DH_SLOT else FIELD_SWINGS_PER_INNING
            sw = epa * SWINGS_PER_PA + field
            val = (ev.offense_runs(p, epa, sw)
                   - ev.waste_cost(p, field)
                   - ev.error_runs(p, s, sw))
            row.append(val)
        def_mat.append(row)
    d_assign, _ = hungarian_max(def_mat)

    defense9 = [None] * 9
    for i in range(9):
        defense9[d_assign[i]] = S[i]
    offense = [None] * 9
    for i in range(9):
        offense[o_assign[i]] = S[i]
    return defense9, offense


# =====================================================================
# 10. 제출 함수
# =====================================================================
def decide_lineup(my_team: pd.DataFrame, opponent_team: pd.DataFrame,
                  matchups: pd.DataFrame, context: dict, rng):
    started = time.perf_counter()
    budget = float(_num(context.get("time_budget_sec"), 10.0))
    deadline = started + max(budget - SAFETY_MARGIN_SEC, 1.0)

    bat, pit = build_profiles(my_team)
    inning = int(_num(context.get("inning"), 1))
    start_index = int(_num(context.get("batting_order_start_index"), 0)) % 9
    opp_pitcher = context.get("opp_pitcher_pcode")

    ev = Evaluator(bat, pit,
                   opponent_pitcher_mult(opponent_team, opp_pitcher),
                   build_matchup_index(matchups, opp_pitcher),
                   inning)

    # 투수: 후보가 수십 명뿐이라 전수탐색으로 정확히
    pitcher = max(pit, key=ev.pitcher_value)

    ORD, DEF, exp_pa_turn = build_matrices(bat, ev, start_index)
    S = tabu_select_set(bat, ev, ORD, DEF, rng, deadline)
    defense9, offense = finalize(S, ev, exp_pa_turn, ORD, DEF)

    return {"defense": [int(x) for x in defense9] + [int(pitcher)],
            "offense": [int(x) for x in offense]}

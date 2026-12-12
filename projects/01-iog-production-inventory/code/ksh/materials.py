"""자재 발주 최적화 — 확률적 Wagner–Whitin (정적-동적 불확실성 전략).

문제
  매일 자재별로 '오늘 얼마를 발주할까'를 정한다. 비용은
    주문비(건당 100만/300만/200만) + 보관비(1·1·2원/개·일) + 긴급 할증(M2 +25원/개)
    + 결품 손실(자재가 없어 생산을 못 하면 판매·결품비 손실) + 라운드 끝에 남는 자재(산 값 그대로 폐기)

방법 (Bookbinder & Tan 1988 의 static-dynamic uncertainty 전략을 리드타임·긴급발주·라운드 끝에 맞게 확장)
  1) 소요량 시나리오 R[s, t] (생산계획 × BOM). 이미 입력된 주는 확정값, 아직 안 짠 주는 수요 시나리오로.
  2) 입고일 집합을 DP로 고른다 (정적): 구간 [a, b) 를 한 번의 입고로 덮는다.
  3) 구간마다 '누적 입고 목표 Y'를 시나리오 위에서 직접 최적화 (뉴스벤더):
       보관비 h·E[(Y − N_t)+]  vs  결품 π_t·E[그날 못 채운 양]   (+ 마지막 구간은 남는 양 = 폐기 → 단가 c)
  4) 오늘 넣을 발주만 실행하고, 내일 새 정보로 다시 푼다 (동적, rolling horizon).

결품 패널티 π_t 는 '사후 대응 가능성'을 반영한다 (recourse-aware):
  그날 소요가 확정되는 날(주간계획 입력일) 이후에 긴급발주(M2, 2일)나 일반발주가 제때 도착할 수 있으면
  결품까지 가지 않고 할증·주문비만 내면 된다 → π_t 를 그 비용으로 낮춘다. 못 메우는 날만 큰 패널티.
  그래서 안전재고가 '정말 필요한 날'에만 붙는다.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .calendar import add, to_date
from .costs import curves

LEVELS = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0])
MAX_SEGMENT = 14          # 한 번 입고로 덮는 최대 일수 (마지막 구간 제외)


def unrecoverable_penalty() -> dict:
    """자재 1개가 모자라 생산을 못 했을 때 잃는 돈 (판매가 + 결품비 − 아낀 한계 인건비).
    M2 는 P1 우선 배분 가정이라 부족분이 P2에서 먼저 깎인다 → P2 1개 손실의 절반(원두 2개/개)."""
    cv = curves()
    lose_p1 = C.PRICE["P1"] + C.STOCKOUT_COST - cv.marginal_unit_cost("P1", 280)
    lose_p2 = C.PRICE["P2"] + C.STOCKOUT_COST - cv.marginal_unit_cost("P2", 90)
    k = C.MAT_PENALTY_MULT
    return {"M1": lose_p1 * k["M1"], "M2": lose_p2 / 2 * k["M2"], "M3": lose_p2 * k["M3"]}


def kinds(material: str) -> list[str]:
    return [k for (m, k) in C.LEAD if m == material]


@dataclass
class MaterialPlan:
    material: str
    today: dt.date
    arrivals: list = field(default_factory=list)      # [(arrival, kind, order_date, qty, target_level)]
    expected_cost: float = 0.0
    stockout_prob: list = field(default_factory=list) # 날짜별 자재 부족 확률
    inv_p50: list = field(default_factory=list)
    inv_p05: list = field(default_factory=list)
    days: list = field(default_factory=list)

    def today_orders(self) -> dict:
        """오늘 입력할 값 {kind: qty}."""
        out = {}
        for a, k, o, q, _ in self.arrivals:
            if o == self.today and q > 0:
                out[k] = out.get(k, 0) + q
        return out


class _Sorted:
    """열마다 정렬 + 누적합 → E[(Y−X)+], E[(X−Y)+] 를 여러 Y에 대해 O(log S)로."""

    def __init__(self, X):
        self.x = np.sort(X, axis=0)
        self.cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(self.x, axis=0)])
        self.S = X.shape[0]

    def pos(self, t, Y):            # E[(Y − X_t)+]
        k = np.searchsorted(self.x[:, t], Y, side="left")
        return (k * Y - self.cs[k, t]) / self.S

    def neg(self, t, Y):            # E[(X_t − Y)+]
        k = np.searchsorted(self.x[:, t], Y, side="left")
        return ((self.cs[-1, t] - self.cs[k, t]) - (self.S - k) * Y) / self.S


def optimize(material: str, today, horizon: list, on_hand: float, fixed_arrivals: dict, R: np.ndarray,
             info_date: list, first_order_day=None, penalty: dict | None = None,
             first_arrival_day=None) -> MaterialPlan:
    """자재 하나의 발주계획.

    horizon        : [오늘, ..., 라운드 마지막 날] (오늘 운영 포함)
    on_hand        : 오늘 운영 전 재고 (= 어제 운영 후 재고)
    fixed_arrivals : {날짜: 수량} 이미 넣은 발주 (오늘 넣은 것 포함)
    R              : (S, T) 날짜별 소요량 시나리오
    info_date      : 날짜별 '그날 소요가 확정되는 날' (이미 입력된 주는 today)
    first_order_day: 발주 가능한 첫날 (라운드 시작 전 토요일 등)
    first_arrival_day: 라운드 시작일 (그 전 도착은 구매 안 됨)
    """
    today = to_date(today)
    T = len(horizon)
    S = R.shape[0]
    first_order_day = max(today, to_date(first_order_day or today))
    pen = penalty or unrecoverable_penalty()
    h = C.MAT_HOLD_COST[material]
    K = C.ORDER_COST[material]
    c_norm = C.UNIT_COST[(material, "normal")]

    fixed = np.array([fixed_arrivals.get(d, 0) for d in horizon], float)
    N = np.cumsum(R, axis=1) - on_hand - np.cumsum(fixed)[None, :]     # 새 입고 없을 때의 누적 부족량
    NP = N - R                                                          # 그날 소비 전
    sN, sNP = _Sorted(N), _Sorted(NP)

    # ---- 날짜별 결품 패널티 (사후 대응 가능성 반영)
    mean_daily = max(R.mean(), 1.0)
    q_ref = max(0.15 * mean_daily, 10_000)
    pi = np.full(T, pen[material])
    for t, d in enumerate(horizon):
        known = to_date(info_date[t])
        if known <= today:
            continue                                   # 이미 확정 → 지금 DP가 직접 맞춤
        for k in kinds(material):
            if add(d, -C.LEAD[(material, k)]) >= known:   # 확정된 뒤에 시켜도 제때 도착
                prem = C.UNIT_COST[(material, k)] - c_norm
                pi[t] = min(pi[t], prem + K / q_ref)

    # ---- 입고 가능 날짜와 종류
    cand = {}
    first_arrival_day = to_date(first_arrival_day) if first_arrival_day else None
    for t, d in enumerate(horizon):
        best = None
        if first_arrival_day and d < first_arrival_day:
            continue
        for k in kinds(material):
            o = add(d, -C.LEAD[(material, k)])
            if o >= first_order_day:
                prem = C.UNIT_COST[(material, k)] - c_norm
                if best is None or prem < best[1]:
                    best = (k, prem, o)
        if best:
            cand[t] = best

    def day_cost(t, Y):
        return h * sN.pos(t, Y) + pi[t] * (sN.neg(t, Y) - sNP.neg(t, Y))

    prefix = np.zeros(T + 1)
    for t in range(T):
        prefix[t + 1] = prefix[t] + day_cost(t, np.array([0.0]))[0]

    seg_cache = {}

    def seg(a, b):
        """[a, b) 를 a 입고 하나로 덮을 때 최소비용과 목표 누적입고 Y."""
        k, prem, o = cand[a]
        grid = np.unique(np.concatenate([np.quantile(N[:, b - 1], LEVELS), np.quantile(N[:, a], LEVELS[:6])]))
        grid = grid[grid > 0]
        if len(grid) == 0:
            return np.inf, 0.0
        cost = np.full(len(grid), float(K))
        for t in range(a, b):
            cost += day_cost(t, grid)
        if b == T:
            cost += c_norm * C.END_SALVAGE_MULT.get(material, 1.0) * grid   # 마지막 구간: 남는 양은 폐기 (산 값)
        if prem:
            base = NP[:, a].mean() if a > 0 else 0.0
            cost += prem * np.maximum(grid - max(base, 0.0), 0.0)
        i = int(np.argmin(cost))
        return float(cost[i]), float(grid[i])

    # ---- DP: F[a] = a에 입고가 있을 때 [0, a) 최소비용
    pts = sorted(cand)
    F = {a: prefix[a] for a in pts}
    back = {a: None for a in pts}
    for j, a in enumerate(pts):
        for a2 in pts[:j]:
            if a - a2 > MAX_SEGMENT:
                continue
            key = (a2, a)
            if key not in seg_cache:
                seg_cache[key] = seg(a2, a)
            v = F[a2] + seg_cache[key][0]
            if v < F[a]:
                F[a], back[a] = v, a2
    best_total, last = prefix[T], None                     # 아무것도 안 사는 경우
    for a in pts:
        sc, _ = seg(a, T)
        v = F[a] + sc
        if v < best_total:
            best_total, last = v, a

    # ---- 역추적
    chain, a = [], last
    while a is not None:
        chain.append(a)
        a = back[a]
    chain.reverse()
    levels = []
    for i, a in enumerate(chain):
        b = chain[i + 1] if i + 1 < len(chain) else T
        levels.append(seg(a, b)[1])
    levels = np.maximum.accumulate(levels) if levels else []
    plan = MaterialPlan(material, today, days=list(horizon), expected_cost=best_total)
    prev = 0.0
    for a, Y in zip(chain, levels):
        q = int(np.ceil(max(Y - prev, 0) / C.ORDER_STEP) * C.ORDER_STEP)
        prev = max(prev, Y)
        if q > 0:
            k, _, o = cand[a]
            plan.arrivals.append((horizon[a], k, o, q, Y))

    # ---- 진단: 계획대로 했을 때 재고 경로 (결품은 이월 없이)
    new = np.zeros(T)
    for d, k, o, q, _ in plan.arrivals:
        new[horizon.index(d)] += q
    inv = np.full(S, float(on_hand))
    p_out, p50, p05 = [], [], []
    for t in range(T):
        inv = inv + fixed[t] + new[t]
        short = R[:, t] > inv + 1e-9
        p_out.append(float(short.mean()))
        inv = np.maximum(inv - R[:, t], 0.0)
        p50.append(float(np.median(inv)))
        p05.append(float(np.quantile(inv, 0.05)))
    plan.stockout_prob, plan.inv_p50, plan.inv_p05 = p_out, p50, p05
    return plan

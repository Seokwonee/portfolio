"""통합 계획기: 생산(주간) ↔ 자재(일간) ↔ 할인(일간)을 같은 시나리오·같은 비용으로 묶는다.

  plan_week()      토요일: 다음 주 생산계획 (자재 제약·긴급 할증까지 보고 SAA로 최적화)
  plan_materials() 매일: 오늘 넣을 자재 발주 (확률적 Wagner–Whitin, 라운드 끝 폐기 반영)
  plan_discount()  매일: 할인율 (기본 0, 이득이 확실할 때만)

라운드 처리
  - 라운드 시작 C.PREROUND_ORDER_DAYS 일 전부터 발주 가능 (도착일은 라운드 시작일 이상이어야 구매됨)
  - 라운드 마지막 날 이후 수요·생산·입고는 없다 → 계획 기간을 자르고, 마지막 날 남는 완제품·자재 가치는 0
  - 첫 주 계획은 라운드 시작 1주일 전부터 입력 가능 [NOTICE] → 시작 전 토요일에 plan_week
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .calendar import add, can_produce, days, has_demand, next_week, round_bounds, to_date, week_of
from .forecast import point_forecast, scenarios
from .materials import MaterialPlan, optimize
from .production import WeekProblem, coverage, lot_size, material_view, terminal_value
from .sales import best_discount
from .simulator import State

DEFAULT_K = {"P1": 0.02, "P2": 0.0}     # 아직 안 짠 주의 자재 소요 추정 여유 (백테스트 튜닝 10/27: 6%·3% → 2%·0%, 6/6 승 +610만)


@dataclass
class WeekPlan:
    week: list
    jobs: dict                 # {p: {date: jobs}}
    forecast: dict             # {p: {date: 값}} 게임 Demand forecasting 입력값
    expected: dict             # 비용 분해
    candidates: list = field(default_factory=list)


def _locked_jobs(plans: dict, d) -> dict:
    return {p: int(plans.get(p, {}).get(d, 0)) for p in C.PRODUCTS}


# ================================================================== 주간 생산계획
def plan_week(state: State, history, info_date, round_name: str, plans: dict, n_scen: int = C.N_SCENARIOS,
              seed: int = 0, max_rounds: int = 30) -> WeekPlan:
    """info_date(보통 토요일)에 다음 주 생산계획을 만든다.
    state: info_date 운영 '전' 상태 (as_of = info_date − 1).  plans: 이미 입력된 생산 {p: {date: jobs}}."""
    info_date = to_date(info_date)
    r_start, r_end = round_bounds(round_name)
    week = [d for d in next_week(info_date) if r_start <= d <= r_end]
    if not week:
        raise ValueError("다음 주가 라운드 밖")
    sim_days = days(add(state.as_of, 1), week[-1])
    tail = days(add(week[-1], 1), add(week[-1], 3))
    sc = scenarios(history, info_date, sim_days + tail, n=n_scen, seed=seed)
    T = len(sim_days)
    D = {p: sc[p][:, :T].copy() for p in C.PRODUCTS}
    for t, d in enumerate(sim_days):                     # 라운드 전 날짜는 판매 없음
        if d < r_start:
            for p in C.PRODUCTS:
                D[p][:, t] = 0.0
    locked = {p: {d: plans.get(p, {}).get(d, 0) for d in sim_days if d not in week} for p in C.PRODUCTS}
    mv = material_view(sim_days, info_date, state.material, state.pipeline, first_order_day(round_name))
    terminal = {p: terminal_value(p, tail, [float(np.median(sc[p][:, T + i])) for i in range(len(tail))], r_end)
                for p in C.PRODUCTS}
    prob = WeekProblem(sim_days, D, week, locked, state.fg, mv, terminal, r_end)

    # 주 시작 완제품(중앙값) — 이번 주 남은 날을 이미 입력된 생산으로 굴려서
    fg_start = {}
    for p in C.PRODUCTS:
        fg = np.full(n_scen, float(state.fg[p]))
        for t, d in enumerate(sim_days):
            if d in week:
                break
            fg = np.maximum(fg + locked[p].get(d, 0) * C.JOB_SIZE - D[p][:, t], 0)
        fg_start[p] = float(np.median(fg))

    # 후보: 날짜별 수요 분위수(q)를 목표로 한 DP 계획들
    cands = []
    look = [d for d in tail if d <= r_end][:2]
    for q in (0.5, 0.65, 0.8, 0.9):
        x = {}
        for p in C.PRODUCTS:
            need = {d: float(np.quantile(D[p][:, sim_days.index(d)], q)) for d in week}
            for i, d in enumerate(look):
                need[d] = float(np.median(sc[p][:, T + i]))
            plan = lot_size(p, week + look, need, init_fg=fg_start[p])
            x[p] = {d: plan[d] for d in week if can_produce(p, d)}
        cands.append((prob.evaluate(x), q, x))
    cands.sort(key=lambda c: c[0])
    best_x, best_v = None, np.inf
    for v0, q, x in cands[:2]:
        x2, v2 = prob.improve(x, max_rounds=max_rounds)
        if v2 < best_v:
            best_x, best_v = x2, v2
    _, info = prob.evaluate(best_x, detail=True)
    fc = point_forecast(history, info_date, week)
    return WeekPlan(week, {p: {d: int(best_x[p].get(d, 0)) for d in week} for p in C.PRODUCTS}, fc, info,
                    [(round(v), q) for v, q, _ in cands])


# ================================================================== 자재
def requirement_scenarios(state: State, history, today, round_name: str, plans: dict, n_scen: int, seed: int,
                          locked_until=None):
    """오늘~라운드 끝 자재별 소요 시나리오와 '소요 확정일'.
    locked_until 까지는 입력된 생산(plans, 없으면 0)이 확정. 그 뒤 주들은 '계획 시점(직전 토요일) 수요 × (1+k)'를
    결정적 DP가 만든 생산 패턴(예: P2 금요일 몰아생산)대로 배치한다."""
    today = to_date(today)
    r_start, r_end = round_bounds(round_name)
    horizon = days(today, r_end)
    locked_until = to_date(locked_until or week_of(today)[-1])
    sc = scenarios(history, today, horizon, n=n_scen, seed=seed)
    idx = {d: i for i, d in enumerate(horizon)}
    S, T = n_scen, len(horizon)
    units = {p: np.zeros((S, T)) for p in C.PRODUCTS}
    info = []
    free = [d for d in horizon if d > locked_until]
    for d in horizon:
        info.append(today if d <= locked_until else max(today, add(week_of(d)[0], -1)))
    for p in C.PRODUCTS:
        for d in horizon:
            if d <= locked_until:
                units[p][:, idx[d]] = plans.get(p, {}).get(d, 0) * C.JOB_SIZE
        if not free:
            continue
        med = {d: float(np.median(sc[p][:, idx[d]])) * (1 + DEFAULT_K[p]) for d in free}
        pattern = lot_size(p, free, med)
        for prod_day, covered in coverage(pattern, free, p).items():
            I = info[idx[prod_day]]
            lev = sc["level"][p][:, idx[I]] if I in idx else sc["level"][p][:, 0]
            units[p][:, idx[prod_day]] = lev * (1 + DEFAULT_K[p]) * len(covered)
        # 확정 구간이 끝날 때 남아 있을 완제품(시나리오별)은 다음 주 생산을 그만큼 줄인다 → 자재 과발주 방지
        fg = np.full(S, float(state.fg[p]))
        for d in horizon:
            if d > locked_until:
                break
            fg = np.maximum(fg + units[p][:, idx[d]] - sc[p][:, idx[d]], 0.0)
        for d in free:
            if not fg.any():
                break
            take = np.minimum(fg, units[p][:, idx[d]])
            units[p][:, idx[d]] -= take
            fg -= take
    R = {m: sum(units[p] * C.BOM[p].get(m, 0) for p in C.PRODUCTS) for m in C.MATERIALS}
    return horizon, R, info


def plan_materials(state: State, history, today, round_name: str, plans: dict, n_scen: int = 1000, seed: int = 0,
                   locked_until=None) -> dict:
    """오늘 운영 전 상태(state.as_of = today−1)에서 자재별 발주계획. 반환 {m: MaterialPlan}."""
    today = to_date(today)
    r_start, _ = round_bounds(round_name)
    horizon, R, info = requirement_scenarios(state, history, today, round_name, plans, n_scen, seed, locked_until)
    out = {}
    for m in C.MATERIALS:
        fixed = {}
        for o in state.pipeline:
            if o.material == m and o.arrival >= today:
                fixed[o.arrival] = fixed.get(o.arrival, 0) + o.qty
        out[m] = optimize(m, today, horizon, state.material[m], fixed, R[m], info,
                          first_order_day=first_order_day(round_name), first_arrival_day=r_start)
    return out


def first_order_day(round_name: str):
    """발주를 넣을 수 있는 첫날 (라운드 시작 PREROUND_ORDER_DAYS 일 전)."""
    r_start, _ = round_bounds(round_name)
    return add(r_start, -C.PREROUND_ORDER_DAYS)


# ================================================================== 할인
def plan_discount(fg_available: dict, demand_today: dict, today, round_name: str) -> dict:
    """{p: (r, 이득)}. 오늘이 라운드 마지막 날이면 남는 재고 가치 0, 아니면 다음 날 생산을 줄이는 가치."""
    if C.DISCOUNT_TIMING != "same_day":
        return {p: (0.0, 0.0) for p in C.PRODUCTS}      # 적용 시점 미확인 → 할인 0 (기본값)
    _, r_end = round_bounds(round_name)
    last = to_date(today) >= r_end
    out = {}
    for p in C.PRODUCTS:
        value = 0.0 if last else 150.0
        out[p] = best_discount(p, fg_available[p], demand_today.get(p, 0), value)
    return out

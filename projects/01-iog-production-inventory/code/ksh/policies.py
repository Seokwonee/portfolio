"""리플레이에서 비교할 운영 정책들.

BaselinePolicy : 기존 iog-optimizer(영훈) 방식을 같은 엔진 위에 옮긴 것
                 생산 = naive × (1+k 고정: P1 6%, P2 2%)를 결품 없이 채우는 DP (+2일 미리보기)
                 자재 = MRP 규칙: 재고가 '소요 + 고정 안전재고(2만/6만/1.5만)' 아래로 가는 첫날에 맞춰
                        자재별 3/4/5 생산일치를 일반(안 되면 M2 긴급)으로 발주
KshPolicy      : 이 패키지 방식
                 생산 = SAA 국소탐색 (예측거리별 안전재고, 자재 제약·긴급 할증 동시 고려)
                 자재 = 확률적 Wagner–Whitin (사후 대응 반영 패널티, 라운드 끝 폐기)
                 할인 = 라운드 마지막 날 남는 재고가 클 때만
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C
from .calendar import add, can_produce, days, has_demand, next_week, round_bounds, to_date, week_of
from .data import series
from .forecast import last_known
from .planner import first_order_day, plan_discount, plan_materials, plan_week
from .production import lot_size
from .simulator import Order


class BaselinePolicy:
    name = "baseline(기존)"
    K = {"P1": 0.06, "P2": 0.02}
    COVER = {"M1": 3, "M2": 4, "M3": 5}
    SAFETY = {"M1": 20_000, "M2": 60_000, "M3": 15_000}

    def weekly(self, state, hist, info_date, rnd, plans):
        r_start, r_end = round_bounds(rnd)
        week = [d for d in next_week(info_date) if r_start <= d <= r_end]
        look = [d for d in days(add(week[-1], 1), add(week[-1], 2)) if d <= r_end]
        out = {}
        for p in C.PRODUCTS:
            _, lvl = last_known(hist, p, info_date)
            fg = float(state.fg[p])
            for d in days(add(state.as_of, 1), add(week[0], -1)):           # 이번 주 남은 날 굴리기
                fg = max(fg + plans.get(p, {}).get(d, 0) * C.JOB_SIZE - (lvl if has_demand(p, d) else 0), 0)
            need = {d: (math.ceil(lvl * (1 + self.K[p])) if has_demand(p, d) else 0) for d in week + look}
            plan = lot_size(p, week + look, need, init_fg=fg)
            out[p] = {d: plan[d] for d in week}
        return out

    def daily(self, state, hist, today, rnd, plans, locked_until):
        r_start, r_end = round_bounds(rnd)
        if today < r_start:
            return []
        horizon = [d for d in days(today, add(today, 13)) if d <= r_end]
        jobs = {p: {} for p in C.PRODUCTS}
        for p in C.PRODUCTS:
            _, lvl = last_known(hist, p, today)
            free = [d for d in horizon if d > locked_until]
            for d in horizon:
                if d <= locked_until:
                    jobs[p][d] = plans.get(p, {}).get(d, 0)
            if free:
                need = {d: (math.ceil(lvl * (1 + self.K[p])) if has_demand(p, d) else 0) for d in free}
                jobs[p].update(lot_size(p, free, need))
        req = {m: {d: sum(jobs[p][d] * C.JOB_SIZE * C.BOM[p].get(m, 0) for p in C.PRODUCTS) for d in horizon}
               for m in C.MATERIALS}
        orders = []
        for m in C.MATERIALS:
            inv = state.material[m]
            arr = {}
            for o in state.pipeline:
                if o.material == m:
                    arr[o.arrival] = arr.get(o.arrival, 0) + o.qty
            planned = []
            for d in horizon:                                   # 첫 부족일 찾기
                inv += arr.get(d, 0) + sum(q for a, q in planned if a == d)
                if req[m][d] > 0 and inv < req[m][d] + self.SAFETY[m]:
                    kind = None
                    if add(d, -C.LEAD[(m, "normal")]) >= today:
                        kind, od = "normal", add(d, -C.LEAD[(m, "normal")])
                    elif (m, "urgent") in C.LEAD and add(d, -C.LEAD[(m, "urgent")]) >= today:
                        kind, od = "urgent", add(d, -C.LEAD[(m, "urgent")])
                    if kind:
                        cov = [x for x in horizon if x >= d and req[m][x] > 0][: self.COVER[m]]
                        q = sum(req[m][x] for x in cov) + self.SAFETY[m] - inv
                        q = int(math.ceil(max(q, 1000) / 1000) * 1000)
                        planned.append((d, q))
                        inv += q
                        if od == today:
                            orders.append(Order(m, today, q, kind))
                inv -= min(inv, req[m][d])
        return orders

    def discount(self, *a, **k):
        return {}


class KshPolicy:
    name = "KSH(새 모듈)"

    def __init__(self, n_week: int = 1000, n_mat: int = 500, seed: int = 0):
        self.n_week, self.n_mat, self.seed = n_week, n_mat, seed

    def weekly(self, state, hist, info_date, rnd, plans):
        wp = plan_week(state, hist, info_date, rnd, plans, n_scen=self.n_week, seed=self.seed, max_rounds=15)
        return wp.jobs

    def daily(self, state, hist, today, rnd, plans, locked_until):
        if today < first_order_day(rnd):
            return []
        mp = plan_materials(state, hist, today, rnd, plans, n_scen=self.n_mat, seed=self.seed,
                            locked_until=locked_until)
        orders = []
        for m, pl in mp.items():
            for kind, q in pl.today_orders().items():
                orders.append(Order(m, today, q, kind))
        return orders

    def discount(self, state, made_today, demand_today, today, rnd):
        fg = {p: state.fg[p] + made_today.get(p, 0) for p in C.PRODUCTS}
        res = plan_discount(fg, demand_today, today, rnd)
        return {p: r for p, (r, g) in res.items() if r > 0}

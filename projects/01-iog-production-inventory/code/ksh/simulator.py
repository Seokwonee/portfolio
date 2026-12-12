"""하루 단위 게임 엔진 (계획 채점기).

하루 순서 [LEDGER]
  1) 자재 입고 (+ 구매비·주문비가 입고일에 과금)
  2) 생산 (자재가 모자라면 만들 수 있는 job 수까지만, P1 먼저)
  3) 판매·결품 (결품은 이월 없음)
  4) 운영 후 재고에 보관비 (완제품 30/개, 자재 1·1·2/개)
라운드 밖 날짜는 운영하지 않는다 [NOTICE]. 라운드 시작 전날 초기 자재가 무상 입고된다.
"""
from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .calendar import add, days, has_demand, to_date
from .costs import curves, production_cost


@dataclass
class Order:
    material: str
    order_date: dt.date
    qty: int
    kind: str = "normal"          # normal | urgent (M2만)

    @property
    def arrival(self) -> dt.date:
        return add(self.order_date, C.LEAD[(self.material, self.kind)])

    @property
    def unit_cost(self) -> int:
        return C.UNIT_COST[(self.material, self.kind)]

    def to_dict(self) -> dict:
        return {"material": self.material, "order_date": self.order_date.isoformat(), "qty": int(self.qty),
                "kind": self.kind, "arrival": self.arrival.isoformat()}

    @staticmethod
    def from_dict(d: dict) -> "Order":
        return Order(d["material"], to_date(d["order_date"]), int(d["qty"]), d.get("kind", "normal").lower())


@dataclass
class State:
    """운영 후 상태 (as_of 날짜의 20시 운영이 끝난 뒤)."""
    as_of: dt.date
    material: dict = field(default_factory=lambda: dict(C.INIT_MATERIAL))
    fg: dict = field(default_factory=lambda: {"P1": 0, "P2": 0})
    pipeline: list = field(default_factory=list)          # 아직 안 들어온 Order

    @staticmethod
    def round_start(round_start: dt.date) -> "State":
        """라운드 첫날 운영 전 상태 = 전날 운영 후 상태 (초기 자재 입고됨)."""
        return State(add(round_start, -1))

    def copy(self) -> "State":
        return copy.deepcopy(self)


@dataclass
class DayPlan:
    """그날 제품의 생산계획. seq(0-based)가 있으면 그 순서로, makespan 이 있으면 그 값으로 (장부 재현용)."""
    n_jobs: int = 0
    seq: np.ndarray | None = None
    makespan: int | None = None


def _makespan(product, d, plan: DayPlan, jobs: int) -> int:
    if jobs <= 0:
        return 0
    if isinstance(plan.makespan, dict) and jobs in plan.makespan:   # 장부 재현: {실제 생산 job 수: makespan}
        return int(plan.makespan[jobs])
    if isinstance(plan.makespan, (int, np.integer)) and jobs == plan.n_jobs:
        return int(plan.makespan)
    if plan.seq is not None:
        from .data import ptable_for
        from .schedule import makespan
        seq = [j for j in plan.seq if j < jobs][:jobs] if jobs < plan.n_jobs else plan.seq
        return makespan(ptable_for(product, d), seq)
    return curves().makespan(product, d, jobs)


def run(state: State, end, plans: dict, demand: dict, new_orders=(), discounts: dict | None = None,
        round_end=None, ledger: bool = True):
    """state.as_of 다음 날부터 end 까지 운영.

    plans[product][date] = DayPlan | int,  demand[product][date] = 그날 실수요(개),
    discounts[product][date] = 할인율 r (0~1). round_end 이후 날짜는 운영하지 않는다.
    반환: (ledger 행 목록, 일별 기록, 최종 State)
    """
    st = state.copy()
    st.pipeline = list(st.pipeline) + list(new_orders)
    discounts = discounts or {}
    end = to_date(end) if round_end is None else min(to_date(end), to_date(round_end))
    rows, log = [], []

    def put(d, action, rev=0, exp=0, desc=""):
        if ledger:
            rows.append({"date": d.isoformat(), "action": action, "revenue": rev, "expense": exp, "description": desc})

    for d in days(add(st.as_of, 1), end):
        # 1) 입고 + 과금
        for o in [o for o in st.pipeline if o.arrival == d]:
            st.material[o.material] += o.qty
            put(d, f"MATERIAL_PURCHASE_{o.material}_{o.kind.upper()}", 0, o.qty * o.unit_cost + C.ORDER_COST[o.material],
                f"{o.qty} items * ${o.unit_cost} + ${C.ORDER_COST[o.material]}")
        st.pipeline = [o for o in st.pipeline if o.arrival > d]
        # 2) 생산 (자재 한도, 우선순위)
        made = {}
        for p in C.MATERIAL_PRIORITY:
            plan = plans.get(p, {}).get(d, 0)
            plan = plan if isinstance(plan, DayPlan) else DayPlan(int(plan))
            cap = min(st.material[m] // r for m, r in C.BOM[p].items()) // C.JOB_SIZE
            jobs = int(min(plan.n_jobs, cap))
            ms = _makespan(p, d, plan, jobs)
            cost = production_cost(p, ms, jobs)
            for m, r in C.BOM[p].items():
                st.material[m] -= jobs * C.JOB_SIZE * r
            made[p] = jobs * C.JOB_SIZE
            if jobs > 0:
                put(d, f"PRODUCTION_{p}", 0, cost["total"],
                    f"{made[p]} items (labor: {cost['labor']}, ext: {cost['ext']}, setup: {cost['setup']})")
        if all(made[p] > 0 for p in C.PRODUCTS):
            put(d, "PRODUCTION_JOB_CHANGE", 0, C.JOB_CHANGE_COST, "1 job change cost")
        # 3) 판매
        sold, short = {}, {}
        for p in C.PRODUCTS:
            base = int(demand.get(p, {}).get(d, 0)) if has_demand(p, d) else 0
            r = float(discounts.get(p, {}).get(d, 0.0))
            dem = int(np.floor(base * (1 + C.DISCOUNT_ELASTICITY * r))) if r > 0 else base
            avail = st.fg[p] + made[p]
            sold[p], short[p] = min(dem, avail), max(dem - avail, 0)
            st.fg[p] = avail - sold[p]
            price = C.PRICE[p] * (1 - r)
            if sold[p] > 0:
                put(d, f"SALES_{p}", sold[p] * price, 0, f"{sold[p]} items * ${price:g}, dc {r:.2f}")
        for p in C.PRODUCTS:
            if short[p] > 0:
                put(d, f"STOCKOUT_{p}", 0, short[p] * C.STOCKOUT_COST, f"{short[p]} items * ${C.STOCKOUT_COST}")
        # 4) 보관비
        for p in C.PRODUCTS:
            put(d, f"SALES_INVENTORY_{p}", 0, st.fg[p] * C.FG_HOLD_COST, f"{st.fg[p]} items * ${C.FG_HOLD_COST}")
        for m in C.MATERIALS:
            put(d, f"MATERIAL_INVENTORY_{m}", 0, st.material[m] * C.MAT_HOLD_COST[m],
                f"{st.material[m]} items * ${C.MAT_HOLD_COST[m]}")
        log.append({"date": d, "made": made, "sold": sold, "short": short,
                    "fg": dict(st.fg), "material": dict(st.material)})
        st.as_of = d
    return rows, log, st


def summarize(rows: list) -> dict:
    """장부 → 항목별 합계와 순이익."""
    out = {"revenue": 0.0, "expense": 0.0}
    by = {}
    for r in rows:
        out["revenue"] += r["revenue"]
        out["expense"] += r["expense"]
        key = r["action"]
        for prefix in ("MATERIAL_PURCHASE", "PRODUCTION", "SALES_INVENTORY", "MATERIAL_INVENTORY", "STOCKOUT", "SALES"):
            if key.startswith(prefix):
                key = prefix
                break
        by[key] = by.get(key, 0.0) + r["revenue"] - r["expense"]
    out["net"] = out["revenue"] - out["expense"]
    out["by"] = by
    return out

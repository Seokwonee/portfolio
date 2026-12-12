"""자재 최적화: 라운드 규칙(시작 전 발주 금지·끝 이후 입고 없음), 확정 소요는 정확히, 급하면 긴급."""
import datetime as dt

import numpy as np

from ksh.calendar import days
from ksh.materials import optimize

D = dt.date


def test_deterministic_requirement_is_covered_without_waste():
    hz = days(D(2026, 11, 1), D(2026, 11, 20))
    R = np.tile(np.array([0 if d.weekday() >= 5 else 280_000 for d in hz], float), (50, 1))
    plan = optimize("M1", hz[0], hz, 300_000, {}, R, [hz[0]] * len(hz), first_order_day=hz[0])
    total = 300_000 + sum(a[3] for a in plan.arrivals)
    assert total >= R[0].sum()                      # 결품 없음
    assert total - R[0].sum() < 20_000              # 라운드 끝에 거의 안 남김
    assert all(a[2] >= hz[0] for a in plan.arrivals)
    assert all(a[0] <= hz[-1] for a in plan.arrivals)
    assert max(plan.stockout_prob[3:]) == 0.0       # 첫 입고(11/4) 이후로는 부족 없음


def test_no_orders_before_round_start():
    hz = days(D(2026, 10, 28), D(2026, 11, 20))
    R = np.tile(np.full(len(hz), 100_000.0), (30, 1))
    plan = optimize("M3", hz[0], hz, 0, {}, R, [hz[0]] * len(hz), first_order_day=D(2026, 11, 1))
    assert all(o >= D(2026, 11, 1) for _, _, o, _, _ in plan.arrivals)


def test_urgent_used_when_normal_too_late():
    hz = days(D(2026, 10, 3), D(2026, 10, 16))
    R = np.zeros((30, len(hz))); R[:, 4] = 500_000   # 10/7에 50만 필요, 일반(8일)은 못 맞춤
    plan = optimize("M2", hz[0], hz, 0, {}, R, [hz[0]] * len(hz), first_order_day=hz[0])
    kinds = {a[1] for a in plan.arrivals if a[0] <= D(2026, 10, 7)}
    assert kinds == {"urgent"}

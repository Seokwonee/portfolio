"""할인(판매계획). 기본은 0. '쓰면 확실히 이득인 날'만 쓴다.

할인 r 을 주면 그날 수요가 ×(1 + e·r)로 늘고 모든 판매가 P(1−r)이 된다 (e = DISCOUNT_ELASTICITY, 미검증 가정).
판매가 깎이는 손해가 크므로, 남는 완제품이 그날 수요에 비해 아주 많고 그 재고의 '다음 가치'가 낮을 때
(라운드 마지막 날 → 가치 0)만 이득이 난다. 계획 입력 시각(16~19:30)에는 그날 수요가 이미 확정이라
판단이 결정적이다.
"""
from __future__ import annotations

import numpy as np

from . import config as C

GRID = np.round(np.arange(0.0, 0.31, 0.01), 2)


def best_discount(product: str, fg_available: float, demand: float, leftover_value: float,
                  elasticity: float = C.DISCOUNT_ELASTICITY, min_gain: float = 200_000) -> tuple[float, float]:
    """그날 쓸 수 있는 완제품(운영 전 재고 + 오늘 생산)과 확정 수요로 최적 할인율. 반환 (r, 기대 이득).
    leftover_value: 남은 1개의 가치(다음 날 이후 쓸 수 있으면 > 0, 라운드 마지막 날이면 0)."""
    P = C.PRICE[product]

    def profit(r):
        dem = np.floor(demand * (1 + elasticity * r)) if r > 0 else demand
        sold = min(dem, fg_available)
        left = fg_available - sold
        short = max(dem - fg_available, 0)
        return P * (1 - r) * sold - C.FG_HOLD_COST * left + leftover_value * left - C.STOCKOUT_COST * short

    base = profit(0.0)
    vals = [(profit(r), r) for r in GRID]
    v, r = max(vals)
    gain = v - base
    return (float(r), float(gain)) if gain >= min_gain else (0.0, 0.0)

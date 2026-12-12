"""생산비 식과 요일별 비용곡선.

생산비 = 셋업비(그날 1 job 이상) + 인건비
인건비 = H × 100,000 + max(H − 70, 0) × 100,000,   H = floor(makespan / 100)
→ 9/27~10/2 장부와 원 단위로 일치 (tests/test_simulator.py)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .calendar import weekday_key
from .data import DATA


def hours(makespan: int) -> int:
    return int(makespan) // C.MAKESPAN_PER_HOUR


def production_cost(product: str, makespan: int, n_jobs: int) -> dict:
    """장부 PRODUCTION_Px 한 줄과 같은 구성."""
    if n_jobs <= 0:
        return {"hours": 0, "labor": 0, "ext": 0, "setup": 0, "total": 0}
    h = hours(makespan)
    labor = h * C.LABOR_PER_HOUR
    ext = int(max(h - C.REGULAR_HOURS, 0) * C.LABOR_PER_HOUR * C.OVERTIME_EXTRA)
    setup = C.SETUP_COST[product]
    return {"hours": h, "labor": labor, "ext": ext, "setup": setup, "total": labor + ext + setup}


class Curves:
    """cost(product, day, n) / makespan(product, day, n) 조회.

    data/cost_curves.csv 는 n=1..500 의 NEH makespan. 실제 생산일에는 IG로 더 줄이므로
    계획용 makespan = NEH × IG_GAIN (벤치마크 측정값) 으로 보정한다.
    """

    def __init__(self, path=DATA / "cost_curves.csv", gain: dict | None = None):
        df = pd.read_csv(path)
        gain = gain or C.IG_GAIN
        self.ms, self.cost = {}, {}
        for (p, w), g in df.groupby(["product", "weekday"]):
            ms = np.zeros(C.MAX_JOBS + 1, np.int64)
            ms[g["n_jobs"].to_numpy()] = np.round(g["makespan"].to_numpy() * gain[p]).astype(np.int64)
            self.ms[(p, w)] = ms
            self.cost[(p, w)] = np.array([production_cost(p, ms[n], n)["total"] for n in range(C.MAX_JOBS + 1)],
                                         dtype=np.float64)

    def array(self, product: str, d) -> np.ndarray:
        return self.cost[(product, weekday_key(d))]

    def of(self, product: str, d, n: int) -> float:
        return float(self.cost[(product, weekday_key(d))][int(n)]) if n > 0 else 0.0

    def makespan(self, product: str, d, n: int) -> int:
        return int(self.ms[(product, weekday_key(d))][int(n)]) if n > 0 else 0

    def marginal_unit_cost(self, product: str, n0: int) -> float:
        """일반적인 생산량(n0 jobs) 근처에서 1개 더 만드는 인건비 (요일 중앙값). 완제품 1개의 '다음 주 가치' 추정에 쓴다."""
        vals = []
        for w in C.WEEKDAYS:
            a = self.cost[(product, w)]
            lo, hi = max(1, n0 - 10), min(C.MAX_JOBS, n0 + 10)
            vals.append((a[hi] - a[lo]) / ((hi - lo) * C.JOB_SIZE))
        return float(np.median(vals))


@lru_cache(maxsize=1)
def curves() -> Curves:
    return Curves()

"""[11/11] 하한 규칙: 팀원 예측이 종가보다 낮으면 종가 중심, 높으면 그대로."""
import datetime as dt

import numpy as np
import pandas as pd

from ksh import config as C
from ksh import forecast as F


def _hist():
    days = pd.bdate_range("2026-06-01", "2026-11-06")
    rng = np.random.default_rng(0)
    v = 200_000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    p1 = pd.DataFrame({"date": [d.date() for d in days], "product": "P1", "demand": v})
    return pd.concat([p1, p1.assign(product="P2", demand=v * 0.4)], ignore_index=True)


def _median(ext_value, floor):
    old = dict(C.EXT_FLOOR), dict(C.EXT_WEIGHT)
    C.EXT_FLOOR, C.EXT_WEIGHT = {"P1": floor, "P2": False}, {"P1": 1.0, "P2": 1.0}
    try:
        h = _hist()
        d = dt.date(2026, 11, 9)
        sc = F.scenarios(h, dt.date(2026, 11, 7), [d], n=2000, seed=0, ext={"P1": {d: ext_value}})
        return float(np.median(sc["P1"][:, 0])), float(h[h["product"] == "P1"]["demand"].iloc[-1])
    finally:
        C.EXT_FLOOR, C.EXT_WEIGHT = old


def test_low_forecast_is_floored_at_last_close():
    last = _median(1.0, False)[1]
    m_off, _ = _median(last * 0.9, False)
    m_on, _ = _median(last * 0.9, True)
    assert m_off < last * 0.95 < m_on


def test_high_forecast_unchanged():
    last = _median(1.0, False)[1]
    assert abs(_median(last * 1.1, True)[0] - _median(last * 1.1, False)[0]) < 1.0

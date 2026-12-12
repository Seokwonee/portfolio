"""[11/8] 다음 주 일요일 P2 가치: 일요일 실제 생산비(셋업 포함)로 평가하면 예전(요일 중앙값 한계비용)보다 커야 한다."""
import datetime as dt

import numpy as np

from ksh import config as C
from ksh.production import terminal_value


def _value(flag):
    old = C.TERMINAL_SUNDAY_AVG
    C.TERMINAL_SUNDAY_AVG = flag
    try:
        sun, mon, tue = dt.date(2026, 11, 15), dt.date(2026, 11, 16), dt.date(2026, 11, 17)
        f = terminal_value("P2", [sun, mon, tue], [76000.0, 76000.0, 76000.0], dt.date(2026, 12, 4))
        return f(np.array([76000.0]))
    finally:
        C.TERMINAL_SUNDAY_AVG = old


def test_sunday_value_higher_than_old():
    assert _value(True) > _value(False) * 1.1


def test_flag_off_keeps_old_behaviour():
    assert _value(False) > 0


def test_no_value_after_round_end():
    C.TERMINAL_SUNDAY_AVG = True
    sun = dt.date(2026, 12, 6)                                 # 12/4(금) 라운드 종료 → 일요일분 가치 0
    f = terminal_value("P2", [sun], [76000.0], dt.date(2026, 12, 4))
    assert f(np.array([76000.0])) == 0

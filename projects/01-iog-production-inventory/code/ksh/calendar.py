"""날짜 규칙: 수요가 있는 날, 생산 가능한 날, 주간 범위, 라운드."""
from __future__ import annotations

import datetime as dt

from . import config as C


def to_date(x) -> dt.date:
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, dt.date):
        return x
    return dt.date.fromisoformat(str(x)[:10])


def days(start, end) -> list[dt.date]:
    """start ~ end (양끝 포함)."""
    s, e = to_date(start), to_date(end)
    return [s + dt.timedelta(i) for i in range((e - s).days + 1)]


def add(d, n: int) -> dt.date:
    return to_date(d) + dt.timedelta(n)


def is_trading_day(d) -> bool:
    d = to_date(d)
    return d.weekday() < 5 and d not in C.KRX_HOLIDAYS


def has_demand(product: str, d) -> bool:
    return is_trading_day(d) if product == "P1" else True


def can_produce(product: str, d) -> bool:
    d = to_date(d)
    if product == "P1" and not C.P1_WEEKEND_PRODUCTION:
        return d.weekday() < 5
    return True


def weekday_key(d) -> str:
    return C.WEEKDAYS[to_date(d).weekday()]


def week_of(d) -> list[dt.date]:
    """d가 속한 게임 주(일~토)."""
    d = to_date(d)
    sunday = d - dt.timedelta((d.weekday() + 1) % 7)
    return days(sunday, sunday + dt.timedelta(6))


def next_week(d) -> list[dt.date]:
    """d가 속한 주의 다음 주(일~토). 토요일에 짜는 주간계획의 대상."""
    return week_of(add(week_of(d)[-1], 1))


def round_of(d) -> str | None:
    d = to_date(d)
    for name, (s, e) in C.ROUNDS.items():
        if s <= d <= e:
            return name
    return None


def round_bounds(name: str) -> tuple[dt.date, dt.date]:
    return C.ROUNDS[name]

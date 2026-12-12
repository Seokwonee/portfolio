"""라운드 리플레이 하네스 — 정책을 과거 수요로 라운드 전체 운영해서 Balance로 채점한다.

규칙(게임과 동일)
  - 라운드 시작 전날: 초기 자재 무상 입고. 시작 전 토요일에 첫 주 생산계획 입력 [NOTICE]
  - 매일 16시: 그날 수요 공개 → 19:30까지 자재·할인 입력 → 20시 운영
  - 토요일: 다음 주 생산계획 입력 (그 주 동안 고정)
  - 라운드 밖 발주·생산은 무효, 끝에 남은 자재·완제품은 가치 0
정책은 각 시점에 그날까지의 정보만 본다 (미래 수요 차단).
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from . import config as C
from .calendar import add, days, has_demand, to_date, week_of
from .data import series
from .simulator import DayPlan, State, run, summarize


def register_round(start, end) -> str:
    name = f"REPLAY_{to_date(start)}"
    C.ROUNDS[name] = (to_date(start), to_date(end))
    return name


def replay(policy, history: pd.DataFrame, start, end, verbose: bool = False) -> dict:
    start, end = to_date(start), to_date(end)
    rnd = register_round(start, end)
    actual = {p: {d: v for d, v in series(history, p).items() if start <= d <= end} for p in C.PRODUCTS}
    state = State.round_start(start)
    plans = {p: {} for p in C.PRODUCTS}
    rows_all = []

    def info(d):
        return history[history["date"] <= d]

    # 시작 전 토요일: 첫 주 계획
    sat0 = add(week_of(start)[0], -1)
    for p, v in policy.weekly(state, info(sat0), sat0, rnd, plans).items():
        plans[p].update(v)
    # 라운드 전 발주 (정책이 허용하는 날만; 운영은 없음, 발주만 파이프라인에)
    for d in days(add(start, -C.PREROUND_ORDER_DAYS), add(start, -1)):
        pre = policy.daily(state, info(d), d, rnd, plans, week_of(start)[-1])
        state.pipeline = list(state.pipeline) + [o for o in pre if o.arrival >= start]
        s_pre = [(o.material, o.kind, o.qty) for o in pre]
        if verbose and s_pre:
            print("pre-round", d, s_pre)
    for d in days(start, end):
        hist = info(d)
        locked_until = week_of(d)[-1]
        if d.weekday() == 5 and add(d, 1) <= end:                 # 토요일 → 다음 주 계획
            for p, v in policy.weekly(state, hist, d, rnd, plans).items():
                plans[p].update(v)
            locked_until = add(d, 7)
        orders = policy.daily(state, hist, d, rnd, plans, locked_until)
        dem_today = {p: actual[p].get(d, 0) if has_demand(p, d) else 0 for p in C.PRODUCTS}
        disc = {}
        if hasattr(policy, "discount"):
            _, log, _ = run(state, d, plans, {p: {d: dem_today[p]} for p in C.PRODUCTS}, orders, ledger=False)
            made = log[0]["made"] if log else {}
            st_before = state
            dd = policy.discount(st_before, made, dem_today, d, rnd) or {}
            disc = {p: {d: r} for p, r in dd.items()}
        rows, log, state = run(state, d, plans, {p: {d: dem_today[p]} for p in C.PRODUCTS}, orders, disc,
                               round_end=end)
        rows_all += rows
        if verbose and log:
            print(d, {p: log[0]["made"][p] for p in C.PRODUCTS}, [(o.material, o.kind, o.qty) for o in orders])
    s = summarize(rows_all)
    s["end_material"] = dict(state.material)
    s["end_fg"] = dict(state.fg)
    s["rows"] = rows_all
    del C.ROUNDS[rnd]
    return s


def windows(history: pd.DataFrame, length: int = 34, first=None, last_end=None) -> list[tuple]:
    """R2602C 모양(일요일 시작, length일, 금요일 끝) 구간들 (한 주씩 밀면서)."""
    hmin = min(history["date"])
    last_end = to_date(last_end or max(history["date"]))
    s = to_date(first or add(hmin, 42))
    s = add(s, (6 - s.weekday()) % 7)                         # 다음 일요일
    out = []
    while add(s, length - 1) <= last_end:
        out.append((s, add(s, length - 1)))
        s = add(s, 7)
    return out

"""통합 계획과 리플레이가 돌아가고, 게임 규칙을 지키는지."""
import datetime as dt

from ksh import config as C
from ksh.data import load_history
from ksh.planner import plan_week
from ksh.policies import BaselinePolicy, KshPolicy
from ksh.replay import replay, windows
from ksh.sales import best_discount
from ksh.simulator import Order, State

D = dt.date


def test_week_plan_respects_rules():
    h = load_history()
    st = State(D(2026, 10, 2), {"M1": 52000, "M2": 570000, "M3": 558000}, {"P1": 27500, "P2": 0},
               [Order("M2", D(2026, 9, 28), 2_400_000)])
    wp = plan_week(st, h[h["date"] <= D(2026, 10, 3)], D(2026, 10, 3), "R2602B",
                   {"P1": {D(2026, 10, 3): 0}, "P2": {D(2026, 10, 3): 71}}, n_scen=300, max_rounds=5)
    assert [d.isoformat() for d in wp.week][0] == "2026-10-04"
    for d, n in wp.jobs["P1"].items():
        if d.weekday() >= 5:
            assert n == 0                            # P1 주말 생산 불가
    assert wp.forecast["P1"][D(2026, 10, 5)] == 0 and wp.forecast["P1"][D(2026, 10, 9)] == 0   # 휴장일
    assert all(0 <= n <= C.MAX_JOBS for p in wp.jobs for n in wp.jobs[p].values())


def test_replay_short_round_runs_and_ends_clean():
    h = load_history()
    s, e = windows(h, length=20)[-1]
    for pol in (BaselinePolicy(), KshPolicy(n_week=200, n_mat=100)):
        r = replay(pol, h, s, e)
        assert r["net"] > 0
        assert all(row["date"] <= e.isoformat() for row in r["rows"])   # 라운드 밖 운영 없음


def test_discount_only_when_clearly_profitable():
    assert best_discount("P1", 280_000, 275_000, leftover_value=150)[0] == 0.0
    r, gain = best_discount("P1", 400_000, 275_000, leftover_value=0.0)
    assert r > 0 and gain > 0

"""9/27~10/2 우리 팀 장부(게임 화면 원문)를 줄 단위·원 단위로 재현한다."""
import datetime as dt
from pathlib import Path

from ksh import config as C
from ksh.simulator import DayPlan, Order, State, run, summarize

D = dt.date
FIX = Path(__file__).parent / "fixtures" / "ledger_R2602B_0927_1002.txt"


def game_ledger():
    rows = {}
    for line in FIX.read_text().strip().splitlines():
        d, rev, exp, action, desc = line.split("\t")
        num = lambda s: float(s.replace("$", "").replace(",", ""))
        rows[(d, action)] = (num(rev), num(exp), desc)
    return rows


def replay():
    st = State(D(2026, 9, 26))
    st.pipeline = [Order("M1", D(2026, 9, 27), 300_000), Order("M3", D(2026, 9, 27), 500_000),
                   Order("M1", D(2026, 9, 28), 600_000), Order("M2", D(2026, 9, 28), 750_000, "urgent"),
                   Order("M2", D(2026, 9, 28), 2_400_000)]
    P = lambda n, ms: DayPlan(n, makespan=ms)
    plans = {
        "P1": {D(2026, 9, 28): P(259, 16729), D(2026, 9, 29): P(265, {41: 4280}), D(2026, 9, 30): P(280, 17711),
               D(2026, 10, 1): P(280, 17455), D(2026, 10, 2): P(288, 18113)},
        "P2": {D(2026, 9, 27): P(76, 11588), D(2026, 9, 28): P(75, 10028), D(2026, 9, 29): P(74, 8948),
               D(2026, 9, 30): P(73, 7953), D(2026, 10, 1): P(72, 6400), D(2026, 10, 2): P(72, 5989)},
    }
    demand = {
        "P1": {D(2026, 9, 28): 270000, D(2026, 9, 29): 275000, D(2026, 9, 30): 269500,
               D(2026, 10, 1): 276000, D(2026, 10, 2): 275000},
        "P2": {D(2026, 9, 27): 84856, D(2026, 9, 28): 83112, D(2026, 9, 29): 83976,
               D(2026, 9, 30): 83115, D(2026, 10, 1): 84121, D(2026, 10, 2): 85993},
    }
    return run(st, D(2026, 10, 2), plans, demand)


def test_every_ledger_line_matches():
    game = game_ledger()
    rows, log, st = replay()
    ours = {(r["date"], r["action"]): r for r in rows}
    for key, (rev, exp, desc) in game.items():
        assert key in ours, f"시뮬레이터에 없는 줄: {key}"
        assert ours[key]["revenue"] == rev and ours[key]["expense"] == exp, (key, ours[key], rev, exp)
        assert ours[key]["description"] == desc, (key, ours[key]["description"], desc)
    extra = [k for k, r in ours.items() if k not in game and (r["revenue"] or r["expense"])]
    assert not extra, extra


def test_final_state_and_net():
    rows, log, st = replay()
    assert st.material == {"M1": 52000, "M2": 570000, "M3": 558000}
    assert st.fg == {"P1": 27500, "P2": 0}
    assert [o.qty for o in st.pipeline] == [2_400_000]
    assert summarize(rows)["net"] == 18_345_750          # 대시보드 Net Profit (10/2 기준)

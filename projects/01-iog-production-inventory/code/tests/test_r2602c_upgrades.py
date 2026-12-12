"""R2602C 대비 개선 기능 테스트: 라운드 전 발주, 외부 예측 반영, 장부 텍스트 동기화, 완제품 이월 반영."""
import datetime as dt
from pathlib import Path

import numpy as np

from ksh import config as C
from ksh import forecast as F
from ksh import sync
from ksh.data import load_history
from ksh.planner import first_order_day, plan_materials
from ksh.simulator import State

FIX = Path(__file__).parent / "fixtures"


def test_first_order_day_respects_preround_days():
    assert first_order_day("R2602C") == dt.date(2026, 11, 1) - dt.timedelta(C.PREROUND_ORDER_DAYS)


def test_preround_orders_arrive_on_or_after_round_start():
    F.EXT_PATH = False
    hist = load_history()
    hist = hist[hist["date"] <= dt.date(2026, 9, 26)]
    st = State(dt.date(2026, 9, 25), dict(C.INIT_MATERIAL), {"P1": 0, "P2": 0}, [])
    plans = {"P1": {dt.date(2026, 9, 28) + dt.timedelta(i): 280 for i in range(5)},
             "P2": {dt.date(2026, 9, 27) + dt.timedelta(i): 85 for i in range(7)}}
    mp = plan_materials(st, hist, dt.date(2026, 9, 26), "R2602B", plans, n_scen=200, locked_until=dt.date(2026, 10, 3))
    today = {m: pl.today_orders() for m, pl in mp.items()}
    assert today["M1"].get("normal", 0) > 0                       # 9/29 도착 M1 선발주
    for m, pl in mp.items():
        for arr, *_ in pl.arrivals:
            assert arr >= dt.date(2026, 9, 27)


def test_external_forecast_shifts_scenario_center(tmp_path):
    hist = load_history()
    info = dt.date(2026, 10, 10)
    d = dt.date(2026, 10, 13)
    p = tmp_path / "ext.csv"
    p.write_text(f"date,product,value,submitted\n{d},P1,200000,{info}\n", encoding="utf-8")
    F.EXT_PATH = p
    floor = dict(C.EXT_FLOOR)
    C.EXT_FLOOR = {"P1": False, "P2": False}                      # 섞기 자체를 확인 (하한 규칙은 test_ext_floor.py)
    try:
        a = F.scenarios(hist, info, [d], n=400, ext={})            # 외부 예측 없음
        b = F.scenarios(hist, info, [d], n=400)                    # 파일에서 읽음
        assert np.median(b["P1"]) < np.median(a["P1"])
        assert F.point_forecast(hist, info, [d])["P1"][d] == 200000
    finally:
        F.EXT_PATH = False
        C.EXT_FLOOR = floor


def test_parse_ledger_text_matches_fixture_state():
    led = sync.parse_ledger_text((FIX / "ledger_R2602B_0927_1002.txt").read_text(encoding="utf-8"))
    s = sync.state_from_ledger(led)
    assert s["as_of"] == "2026-10-02"
    assert s["fg"]["P1"] == 27500
    assert ("M3", "normal", 500000) in [(m, k, q) for _, m, k, q in sync.purchases(led)]


def test_sync_warns_on_plan_and_discount_mismatch(tmp_path, monkeypatch, capsys):
    import json
    import run as R
    from ksh import data as Dm
    st = {"round": "R2602B", "as_of": "2026-09-30", "material": {"M1": 0, "M2": 0, "M3": 0}, "fg": {"P1": 0, "P2": 0},
          "pipeline": [{"material": "M1", "order_date": "2026-09-28", "qty": 600000, "kind": "normal"},
                       {"material": "M3", "order_date": "2026-09-27", "qty": 500000, "kind": "normal"}],
          "plans": {"P1": {"2026-10-02": 300}, "P2": {"2026-10-02": 72}},
          "discounts": {"P1": {"2026-10-02": 0.02}}}
    saved = {}
    monkeypatch.setattr(R, "save_state", lambda raw: saved.update(raw))
    monkeypatch.setattr(R, "add_demand", lambda rows: None)
    R.sync_from_text(st, (FIX / "ledger_R2602B_0927_1002.txt").read_text(encoding="utf-8"))
    out = capsys.readouterr().out
    assert "P1 생산 288 jobs ≠ 계획 300" in out
    assert "할인 장부 dc 0.00 ≠ 기록 0.02" in out
    assert "P2 생산" not in out

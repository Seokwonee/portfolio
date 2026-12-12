"""대시보드 HTML 파싱 (9/28 저장본)."""
from pathlib import Path

from ksh import sync

FIX = Path(__file__).parent / "fixtures"


def test_parse_saved_pages():
    led = sync.parse_ledger((FIX / "plans_ledger_2026-09-28.html").read_text(encoding="utf-8"))
    s = sync.state_from_ledger(led)
    assert s["as_of"] == "2026-09-27"
    assert s["material"] == {"M1": 300000, "M2": 2848000, "M3": 424000}
    dem = dict(((d.isoformat(), p), v) for d, p, v in sync.demand_from_ledger(led))
    assert dem[("2026-09-27", "P2")] == 84856
    plans = sync.parse_production((FIX / "plans_production_2026-09-28.html").read_text(encoding="utf-8"))
    assert plans["P2"]["2026-10-03"] == 71
    pipe = sync.parse_pipeline((FIX / "plans_material_2026-09-28.html").read_text(encoding="utf-8"), "2026-09-27")
    assert {(o["material"], o["qty"], o["kind"]) for o in pipe} >= {("M2", 2400000, "normal"), ("M1", 600000, "normal")}

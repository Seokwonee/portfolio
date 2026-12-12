"""게임 대시보드 → state.json / 수요 이력 동기화.

공개 페이지(로그인 없이 GET): 장부(Ledger), 생산(Production), 자재(Material) 화면.
  - 장부 마지막 날의 MATERIAL_INVENTORY / SALES_INVENTORY 줄 → 운영 후 재고 (as_of)
  - 장부 SALES + STOCKOUT → 그날 실수요 (할인 없는 날만)
  - 생산 화면 'Planned' 행 → 이미 입력된 생산 job 수
  - 'Material plans'(입고 예정 발주)는 로그인해야 보인다 → 로그인한 브라우저에서 자재 화면을
    '페이지 저장'해서 --html-dir 로 넘기면 읽는다. 없으면 state.json 의 pipeline 을 그대로 둔다.
비밀번호는 다루지 않는다. 게임에 아무것도 제출하지 않는다.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from . import config as C
from .calendar import to_date

BASE = "http://play.ioground.kr:5005"
PAGES = {"ledger": "plans_ledger", "production": "plans_production", "material": "plans_material"}


def fetch(page: str, univ: str = "DGU", team: str = "26_DGU_KSH", round_name: str = "R2602B") -> str:
    import requests
    url = f"{BASE}/{PAGES[page]}/board/{univ}/{team}/{round_name}"
    r = requests.get(url, timeout=20, headers={"User-Agent": "ksh-iog (team dashboard read-only)"})
    r.raise_for_status()
    return r.text


def _tables(html: str) -> list[pd.DataFrame]:
    try:
        return pd.read_html(io.StringIO(html))
    except ValueError:
        return []


def _money(x) -> float:
    return float(str(x).replace("$", "").replace(",", "")) if pd.notna(x) else 0.0


def _qty(desc: str) -> int:
    m = re.match(r"\s*(\d+)\s+items", str(desc))
    return int(m.group(1)) if m else 0


def parse_ledger(html: str) -> pd.DataFrame:
    for t in _tables(html):
        if {"Date", "Action", "Description"} <= set(t.columns):
            t = t.copy()
            t["Date"] = pd.to_datetime(t["Date"]).dt.date
            t["qty"] = t["Description"].map(_qty)
            t["Revenue"] = t["Revenue"].map(_money)
            t["Expense"] = t["Expense"].map(_money)
            return t
    raise ValueError("장부 표를 찾지 못함")


_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+\$?([\d,\.]+)\s+\$?([\d,\.]+)\s+([A-Z0-9_]+)\s+(.*)$")


def parse_ledger_text(text: str) -> pd.DataFrame:
    """장부 화면을 '전체 선택 → 복사'한 텍스트(또는 탭 구분 줄)를 표로. 날짜로 시작하는 줄만 읽는다."""
    rows = []
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if m:
            d, rev, exp, act, desc = m.groups()
            rows.append({"Date": to_date(d), "Revenue": _money(rev), "Expense": _money(exp),
                         "Action": act, "Description": desc.strip()})
    if not rows:
        raise ValueError("장부 줄을 하나도 못 읽음 (날짜로 시작하는 줄이 있어야 함)")
    t = pd.DataFrame(rows).drop_duplicates()
    t["qty"] = t["Description"].map(_qty)
    return t


def purchases(led: pd.DataFrame) -> list[tuple]:
    """(입고일, 자재, 종류, 수량) — 장부 MATERIAL_PURCHASE 줄 = 그날 도착한 발주."""
    out = []
    for r in led[led["Action"].str.startswith("MATERIAL_PURCHASE")].itertuples(index=False):
        _, _, m, kind = r.Action.split("_")
        out.append((r.Date, m, kind.lower(), int(r.qty)))
    return out


def state_from_ledger(led: pd.DataFrame) -> dict:
    last = max(led.loc[led["Action"].str.startswith("MATERIAL_INVENTORY"), "Date"])
    day = led[led["Date"] == last]
    get = lambda a: int(day.loc[day["Action"] == a, "qty"].sum())
    return {"as_of": last.isoformat(),
            "material": {m: get(f"MATERIAL_INVENTORY_{m}") for m in C.MATERIALS},
            "fg": {p: get(f"SALES_INVENTORY_{p}") for p in C.PRODUCTS}}


def demand_from_ledger(led: pd.DataFrame) -> list[tuple]:
    """(date, product, demand). 할인한 날(dc > 0)은 건너뛴다."""
    out = []
    for d, g in led.groupby("Date"):
        for p in C.PRODUCTS:
            s = g[g["Action"] == f"SALES_{p}"]
            if len(s) and "dc 0.00" not in str(s["Description"].iloc[0]):
                continue
            sold = int(s["qty"].sum())
            short = int(g.loc[g["Action"] == f"STOCKOUT_{p}", "qty"].sum())
            if sold + short > 0:
                out.append((d, p, sold + short))
    return out


def parse_production(html: str) -> dict:
    """{p: {date: planned jobs}} — Planned 상태(아직 운영 전) 행."""
    plans = {p: {} for p in C.PRODUCTS}
    for t in _tables(html):
        if {"Date", "Status", "Product", "Planned #Jobs"} <= set(t.columns):
            for r in t.itertuples(index=False):
                row = dict(zip(t.columns, r))
                if str(row["Status"]).strip().lower() == "planned":
                    plans[row["Product"]][to_date(row["Date"]).isoformat()] = int(row["Planned #Jobs"])
    return plans


def parse_pipeline(html: str, as_of) -> list[dict] | None:
    """로그인 상태로 저장한 자재 화면에서 아직 안 들어온 발주. 표가 없으면 None."""
    as_of = to_date(as_of)
    for t in _tables(html):
        if {"Material type", "Order date", "Scheduled arrival date", "Qty"} <= set(t.columns):
            out = []
            for r in t.itertuples(index=False):
                row = dict(zip(t.columns, r))
                arr = to_date(row["Scheduled arrival date"])
                delivered = str(row.get("Delivered date", "None"))
                if arr > as_of and delivered in ("None", "nan", "NaT", ""):
                    out.append({"material": row["Material type"], "order_date": to_date(row["Order date"]).isoformat(),
                                "qty": int(row["Qty"]), "kind": str(row["Order type"]).lower()})
            return out
    return None

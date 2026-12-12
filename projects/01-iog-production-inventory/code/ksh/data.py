"""데이터 읽기·쓰기: 처리시간표, 수요 이력, 팀 상태(state.json)."""
from __future__ import annotations

import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .calendar import to_date, weekday_key

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


# ------------------------------------------------------------------ 처리시간표
@lru_cache(maxsize=None)
def ptable(product: str, weekday: str) -> np.ndarray:
    """(500, 20) int64. 행 i = JobID i+1. 그날 n개 생산하면 앞 n행만 쓴다 (공식 코드가 nrows=n으로 읽음)."""
    name = f"{C.PTIME_PREFIX[product]}{weekday}.csv"
    with zipfile.ZipFile(DATA / "ProcessingTimeTable_P1_P2.zip") as z:
        df = pd.read_csv(io.BytesIO(z.read(name)), index_col="JobID").sort_index()
    arr = df.to_numpy(dtype=np.int64)
    assert arr.shape == (C.MAX_JOBS, C.N_MACHINES), (name, arr.shape)
    return arr


def ptable_for(product: str, d, n: int | None = None) -> np.ndarray:
    P = ptable(product, weekday_key(d))
    return P if n is None else P[:n]


# ------------------------------------------------------------------ 수요 이력
def load_history(path: Path = DATA / "demand_history.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.sort_values(["product", "date"]).reset_index(drop=True)


def series(history: pd.DataFrame, product: str, until=None) -> pd.Series:
    """제품별 실수요 시계열 (index=date). until 이 있으면 그날까지만 (미래 정보 차단)."""
    s = history[history["product"] == product].set_index("date")["demand"].astype(float).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if until is not None:
        s = s[s.index <= to_date(until)]
    return s


def add_demand(rows: list[tuple], path: Path = DATA / "demand_history.csv") -> pd.DataFrame:
    """rows = [(date, product, demand), ...] 를 이력에 추가(같은 날짜는 덮어씀)."""
    df = load_history(path)
    new = pd.DataFrame([(to_date(d), p, int(v)) for d, p, v in rows], columns=["date", "product", "demand"])
    df = pd.concat([df, new]).drop_duplicates(["date", "product"], keep="last")
    df = df.sort_values(["product", "date"])
    df.to_csv(path, index=False)
    return df


# ------------------------------------------------------------------ 상태
def load_state(path: Path = DATA / "state.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_state(state: dict, path: Path = DATA / "state.json") -> None:
    Path(path).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

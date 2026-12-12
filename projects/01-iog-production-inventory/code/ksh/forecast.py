"""수요 예측과 시나리오.

수요 = 주가(삼성전자·BTC 종가)라서 사실상 랜덤워크다. 그래서
  점예측  = naive (마지막으로 확정된 값). 백테스트에서 이동평균·SES·drift보다 나았다.
  불확실성 = 최근 일별 로그수익률을 부트스트랩해서 만든 경로(시나리오).
            예측 거리 h가 길수록 퍼짐이 커지는 것(≈√h)이 자동으로 반영된다.
P1은 '거래일' 단위로 움직이고(휴장일·주말엔 가격이 안 변함), P2는 매일 움직인다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .calendar import add, days, has_demand, is_trading_day, to_date
from .data import series


def last_known(history: pd.DataFrame, product: str, info_date):
    """info_date 16시 기준으로 확정된 마지막 (날짜, 값)."""
    s = series(history, product, until=info_date)
    return s.index[-1], float(s.iloc[-1])


def steps_ahead(product: str, last_date, d) -> int:
    """last_date 이후 d까지 가격이 몇 번 움직이나 (P1: 거래일 수, P2: 달력일 수)."""
    last_date, d = to_date(last_date), to_date(d)
    if d <= last_date:
        return 0
    if product == "P2":
        return (d - last_date).days
    return sum(is_trading_day(x) for x in days(add(last_date, 1), d))


def log_returns(history: pd.DataFrame, product: str, until, window: int | None = None) -> np.ndarray:
    window = window or C.RETURN_WINDOW
    s = series(history, product, until=until)
    r = np.diff(np.log(s.to_numpy()))
    return r[-window:]


def scenarios(history: pd.DataFrame, info_date, dates, n: int = C.N_SCENARIOS, seed: int = 0,
              demean: bool | None = None, ext: dict | None = None, jump: dict | None = None) -> dict:
    """dates 각각의 수요 시나리오 (n × len(dates)). 수요 없는 날은 0, 이미 확정된 날은 실제값.

    반환 {"P1": array, "P2": array, "level": {p: (n × len(dates)) 그날 기준 '최신 확정값' 경로}}
    level 은 '그 날짜에 계획을 짠다면 보게 될 naive 값' (자재 소요 추정에 사용).
    """
    rng = np.random.default_rng(seed)
    dates = [to_date(d) for d in dates]
    ext = ext if ext is not None else load_external(info_date)
    jp = jump if jump is not None else C.JUMP_PROB
    demean = C.DEMEAN if demean is None else demean
    out, level = {}, {}
    for p in C.PRODUCTS:
        s = series(history, p)
        known = {d: float(v) for d, v in s.items()}
        last_d, last_v = last_known(history, p, info_date)
        r = log_returns(history, p, info_date)
        if demean:
            r = r - r.mean()
        H = max([steps_ahead(p, last_d, d) for d in dates] + [1])
        steps = rng.choice(r, size=(n, H))
        if jp.get(p, 0) > 0:                                                         # 사고 시나리오
            hit = rng.random((n, H)) < jp[p]
            steps = steps + hit * rng.normal(0.0, C.JUMP_SIZE[p], size=(n, H))
        paths = last_v * np.exp(np.cumsum(steps, axis=1))                           # paths[:, h-1] = h스텝 뒤 값
        paths = np.concatenate([np.full((n, 1), last_v), paths], axis=1)            # h=0 → 마지막 확정값
        dem = np.zeros((n, len(dates)))
        lev = np.zeros((n, len(dates)))
        ext_p = (ext or {}).get(p, {})
        w = ext_weight().get(p, 0.0)
        for i, d in enumerate(dates):
            h = steps_ahead(p, last_d, d)
            f = 1.0
            if h > 0 and ext_p.get(d) and w > 0:                                     # 외부 예측으로 중심 이동
                f = ((1 - w) * last_v + w * float(ext_p[d])) / last_v
                if C.EXT_FLOOR.get(p, False):
                    f = max(f, 1.0)      # [11/11] 예측이 종가보다 낮으면 종가를 쓴다: 낮게 잡아 결품 나는 쪽이 높게 잡아 재고 남는 쪽보다 훨씬 비쌈
            f *= 1 + C.SCEN_BIAS.get(p, 0.0) * (h > 0)
            lev[:, i] = paths[:, h] * f
            if d <= to_date(info_date) and d in known:
                dem[:, i] = known[d]
            elif has_demand(p, d):
                dem[:, i] = paths[:, h] * f
        out[p], level[p] = dem, lev
    out["level"] = level
    return out


def point_forecast(history: pd.DataFrame, info_date, dates) -> dict:
    """게임 Demand forecasting 화면에 넣을 값. 팀원 예측이 있으면 그 값 그대로, 없으면 naive. 수요 없는 날 0."""
    ext = load_external(info_date)
    res = {}
    for p in C.PRODUCTS:
        _, v = last_known(history, p, info_date)
        e = ext.get(p, {})
        res[p] = {to_date(d): (int(round(e.get(to_date(d), v))) if has_demand(p, d) else 0) for d in dates}
    return res


# ------------------------------------------------------------------ 외부(팀원) 예측
EXT_PATH = None          # 테스트·리플레이에서 끄려면 False


def _ext_path():
    from .data import DATA
    return DATA / "external_forecast.csv"


def ext_weight() -> dict:
    """반영 비율: data/ext_weight.json (run.py accuracy 가 정확도로 계산) 이 있으면 그 값, 없으면 config 기본값."""
    import json
    if EXT_PATH is False:
        return dict(C.EXT_WEIGHT)
    try:
        w = json.loads((_ext_path().parent / "ext_weight.json").read_text(encoding="utf-8"))
        return {**C.EXT_WEIGHT, **w}
    except (FileNotFoundError, ValueError):
        return dict(C.EXT_WEIGHT)


def load_external(info_date=None) -> dict:
    """data/external_forecast.csv (date,product,value,submitted) → {p: {date: value}}.
    info_date 이후에 제출된 건 안 본다 (리플레이에서 미래 정보 차단). 같은 날짜는 마지막 제출이 우선."""
    if EXT_PATH is False:
        return {}
    path = _ext_path() if EXT_PATH is None else EXT_PATH
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return {}
    if df.empty:
        return {}
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["submitted"] = pd.to_datetime(df["submitted"]).dt.date
    if info_date is not None:
        df = df[df["submitted"] <= to_date(info_date)]
    df = df.sort_values("submitted")
    out = {}
    for _, r in df.iterrows():
        out.setdefault(r["product"], {})[r["date"]] = float(r["value"])
    return out

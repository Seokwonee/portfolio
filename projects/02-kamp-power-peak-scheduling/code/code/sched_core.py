# -*- coding: utf-8 -*-
"""sched_core.py — 스케줄링 기법 비교용 공통 부품
- DayProblem: 하루 문제(원래 계획, 상한, 이동창, 예산, 인건비, 빠른 배치 예측, 목적함수)
- 표현: 흐름행렬 Y[s,t] = 원래 s시 생산량 중 t시에 배치된 양 (|s-t|<=W 일 때만 허용)
  q_t = sum_s Y[s,t],  행합 = 원래 q0_s (총생산량 보존)
"""
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import sys, json
from pathlib import Path
JH = Path(__file__).resolve().parent
sys.path.insert(0, str(JH))
import jh_core as jc
import backtest_v2 as bt

_CFG = json.loads((JH / "frozen_config.json").read_text(encoding="utf-8"))
FINAL_A = list(_CFG["A"]["피처"])                       # 재호 v3 동결 A 피처
SEEDS_ENS = list(_CFG["seeds"])                        # 3시드 평균 앙상블
Q_PARAMS = dict(bt.LGB_PARAMS, objective="quantile", alpha=0.65)
CUTOFF_SHIFT = pd.Timedelta(hours=1)
IQ, IPREV, INEXT, ILEAD = (FINAL_A.index(c) for c in ["생산량", "계획_전1h", "계획_후1h", "A_plan_lead_max"])

_D = {}


def data():
    if not _D:
        df, u, cd = jc.prepare(jc.add_candidates)      # 복사본 날 전력 이력 마스킹 포함 (재호 v3)
        _D.update(df=df, u=u, cd=cd)
    return _D["df"], _D["u"], _D["cd"]


def cutoff(day):
    """백테스트와 동일한 학습 컷오프(채점 주 시작일). 9/13~14는 9/6 주에 합쳐져 있음."""
    day = pd.Timestamp(day)
    for ws, we in bt.weeks("select") + bt.weeks("final"):
        if ws <= day < we:
            return ws
    return day - pd.Timedelta(days=day.dayofweek)


_M = {}


class _Ens:
    """3시드 LightGBM 분위수(0.65) 모델의 평균 예측"""
    def __init__(self, ms): self.ms = ms
    def predict(self, X): return np.mean([m.predict(X) for m in self.ms], axis=0)


def model(day, seed=None):
    """seed=None → 동결 3시드 앙상블. seed 지정 → 그 시드 단일 모델 (강건성 확인용)"""
    ws = cutoff(day)
    key = (ws, seed)
    if key not in _M:
        _, u, cd = data()
        tr = u[(u["ts"] < ws - CUTOFF_SHIFT) & (~u["date"].isin(cd))]
        seeds = SEEDS_ENS if seed is None else [seed]
        _M[key] = _Ens([lgb.LGBMRegressor(random_state=s, **Q_PARAMS).fit(tr[FINAL_A].values, tr[bt.TARGET].values) for s in seeds])
    return _M[key]


class Config:
    def __init__(self, W=4, budget=0.20, cap_q=0.95, max_new_active=2, lam_move=0.05, lam_labor=0.05,
                 min_active_rate=0.10, max_off=99):
        self.max_off = max_off   # 원래 가동하던 시간을 0으로 만드는(멈추는) 시간 수 상한
        self.W, self.budget, self.cap_q, self.max_new_active = W, budget, cap_q, max_new_active
        self.lam_move, self.lam_labor, self.min_active_rate = lam_move, lam_labor, min_active_rate

    def __repr__(self):
        return f"W={self.W}, budget={self.budget}, capQ={self.cap_q}, maxOff={self.max_off}, λm={self.lam_move}, λl={self.lam_labor}"


class DayProblem:
    def __init__(self, day, cfg: Config, seed=None):
        df, _, cd = data()
        self.day = pd.Timestamp(day)
        self.cfg = cfg
        d = df[df["date"] == self.day].sort_values("시간")
        assert len(d) == 24
        self.X0 = d[FINAL_A].values.astype(float)
        self.actual = d[bt.TARGET].values.astype(float)
        self.q0 = d["생산량"].values.astype(float)
        if np.isnan(self.q0).any():
            raise ValueError("생산량 결측일")
        self.total = self.q0.sum()
        self.prev23 = self.X0[0, IPREV]
        self.labor = d["인건비"].values.astype(float)                 # 09~17시 1.0, 그 외 1.5
        hist = df[(df["date"] < self.day) & (~df["date"].isin(cd)) & df["생산량"].notna()]
        cap = np.zeros(24); rate = np.zeros(24)
        for h in range(24):
            s = hist.loc[hist["시간"] == h, "생산량"]
            rate[h] = (s > 0).mean() if len(s) else 0
            pos = s[s > 0]
            cap[h] = pos.quantile(cfg.cap_q) if len(pos) else 0
        self.cap = np.maximum(cap, self.q0)
        self.receive = (rate >= cfg.min_active_rate) | (self.q0 > 0)
        self.cap = np.where(self.receive, self.cap, 0.0)
        idx = np.arange(24)
        self.allowed = (np.abs(idx[:, None] - idx[None, :]) <= cfg.W) & self.receive[None, :]
        np.fill_diagonal(self.allowed, True)
        self.model = model(self.day, seed)
        self.n_eval = 0
        self.Y0 = np.diag(self.q0)
        self.base_pred = self.predict_q(self.q0[None, :])[0]
        self.n_eval = 0

    # ---------- 예측 ----------
    def build(self, Q):
        """Q: (N,24) → 피처 (N*24, 14). 생산량 의존 피처만 재계산 (schedule_predictor와 동일 정의)"""
        N = Q.shape[0]
        X = np.repeat(self.X0[None, :, :], N, axis=0)
        X[:, :, IQ] = Q
        X[:, 0, IPREV] = self.prev23
        X[:, 1:, IPREV] = Q[:, :-1]
        X[:, :-1, INEXT] = Q[:, 1:]
        X[:, 23, INEXT] = np.nan
        cm = np.maximum.accumulate(Q, axis=1)
        X[:, :, ILEAD] = cm if np.isnan(self.prev23) else np.maximum(cm, self.prev23)
        return X.reshape(N * 24, -1)

    def predict_q(self, Q, mdl=None):
        Q = np.atleast_2d(Q)
        self.n_eval += Q.shape[0]
        return (mdl or self.model).predict(self.build(Q)).reshape(Q.shape[0], 24)

    # ---------- 제약·지표 ----------
    def q_of(self, Y):
        return Y.sum(axis=0)

    def moved(self, Y):
        return self.total - np.trace(Y)

    def labor_premium(self, Y):
        off = Y.copy(); np.fill_diagonal(off, 0)
        return float((off * (self.labor[None, :] - self.labor[:, None])).sum())

    def feasible(self, Y, tol=1e-6):
        if (Y < -tol).any() or (Y[~self.allowed] > tol).any():
            return False
        if np.abs(Y.sum(axis=1) - self.q0).max() > 1e-6 * max(1, self.total):
            return False
        q = self.q_of(Y)
        if (q > self.cap + tol).any():
            return False
        if self.moved(Y) > self.cfg.budget * self.total + tol:
            return False
        if ((q > tol) & (self.q0 <= tol)).sum() > self.cfg.max_new_active:
            return False
        if ((q <= tol) & (self.q0 > tol)).sum() > self.cfg.max_off:
            return False
        return True

    def objective(self, peak, Y):
        t = max(self.total, 1)
        return peak + self.cfg.lam_move * 100 * self.moved(Y) / t + self.cfg.lam_labor * 100 * self.labor_premium(Y) / t

    def evaluate(self, Ys):
        Q = np.stack([self.q_of(Y) for Y in Ys])
        P = self.predict_q(Q)
        return [(self.objective(p.max(), Y), p) for Y, p in zip(Ys, P)]

    # ---------- 이웃 생성 (모든 기법 공통) ----------
    def neighbor_moves(self, Y, pred, top_src=6, fracs=(0.25, 0.5, 1.0)):
        """예측이 높은 시간 t1에 배치된 생산(원래 s시 몫)을 창 안의 다른 시간 t2로 옮기는 후보"""
        q = self.q_of(Y)
        src_hours = [int(h) for h in np.argsort(-pred)[:top_src] if q[h] > 1e-9]
        out = []
        for t1 in src_hours:
            for s in np.nonzero(Y[:, t1] > 1e-9)[0]:
                for t2 in np.nonzero(self.allowed[s])[0]:
                    if t2 == t1 or pred[t2] >= pred[t1]:
                        continue
                    head = self.cap[t2] - q[t2]
                    if head <= 1:
                        continue
                    for f in fracs:
                        a = min(Y[s, t1] * f, head)
                        if a < 1:
                            continue
                        Z = Y.copy(); Z[s, t1] -= a; Z[s, t2] += a
                        if self.feasible(Z):
                            out.append(Z)
        return out

    def random_neighbor(self, Y, pred, rng, tries=30):
        q = self.q_of(Y)
        order = np.argsort(-pred)
        for _ in range(tries):
            if rng.random() < 0.7:          # 70%: 상위 6개 피크 시간에서 빼기, 30%: 아무 시간
                t1 = int(order[rng.integers(0, 6)])
            else:
                t1 = int(rng.integers(0, 24))
            srcs = np.nonzero(Y[:, t1] > 1e-9)[0]
            if len(srcs) == 0:
                continue
            s = int(rng.choice(srcs))
            t2s = [t for t in np.nonzero(self.allowed[s])[0] if t != t1 and self.cap[t] - q[t] > 1]
            if not t2s:
                continue
            t2 = int(rng.choice(t2s))
            a = min(Y[s, t1] * rng.choice([0.1, 0.25, 0.5, 1.0]), self.cap[t2] - q[t2])
            if a < 1:
                continue
            Z = Y.copy(); Z[s, t1] -= a; Z[s, t2] += a
            if self.feasible(Z):
                return Z
        return None

    # ---------- 결과 요약 ----------
    def summary(self, Y, method, secs, seeds=(1, 123, 999)):
        q = self.q_of(Y)
        p = self.predict_q(q[None, :])[0]
        rob = []
        for sd in seeds:          # 시드 강건성: 다른 시드 모델에서도 같은 계획이 피크를 낮추나
            m = model(self.day, sd)
            b, a = self.predict_q(np.stack([self.q0, q]), m)
            rob.append(b.max() - a.max())
        cf_actual = self.actual + (p - self.base_pred)       # 실측 보정 반사실
        return {"날짜": self.day.date(), "기법": method, "이전피크": self.base_pred.max(), "이후피크": p.max(),
                "감소_kW": self.base_pred.max() - p.max(), "이동비율_%": 100 * self.moved(Y) / max(self.total, 1),
                "인건비할증_%": 100 * self.labor_premium(Y) / max(self.total, 1),
                "목적함수": self.objective(p.max(), Y), "평가횟수": self.n_eval, "시간_s": secs,
                "시드강건_감소_kW": float(np.mean(rob)),
                "실측_이전최대": np.nanmax(self.actual), "실측보정_이후최대": np.nanmax(cf_actual),
                "180초과시간_이전": int((self.base_pred >= 180).sum()), "180초과시간_이후": int((p >= 180).sum()),
                "멈춘시간수": int(((q <= 1e-6) & (self.q0 > 1e-6)).sum()), "점심12시_유입": float(max(q[12] - self.q0[12], 0))}

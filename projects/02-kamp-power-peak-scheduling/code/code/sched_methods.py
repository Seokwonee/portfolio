# -*- coding: utf-8 -*-
"""sched_methods.py — 비교 대상 스케줄링 기법 (모두 같은 DayProblem·목적함수·제약 사용)
1. greedy  : 최급강하 지역탐색 (매 단계 모든 이웃 평가 → 가장 좋은 것 채택)
2. beam    : 빔 서치 (헌조 v1 구조를 공통 목적함수로 재구현)
3. sa      : 담금질 기법 (Simulated Annealing)
4. ga      : 유전 알고리즘 (행 단위 교차 + 이웃 변이 + 엘리트 보존)
5. cpsat   : 대리모형(시간별 부하표) + OR-Tools CP-SAT 정수계획 → 실제 모델로 검증 → greedy 다듬기
"""
import time
import numpy as np
from ortools.sat.python import cp_model

BUDGET = 3000   # 메타휴리스틱(SA, GA) 평가 예산 — 공정 비교용


def greedy(P, Y=None, max_iter=60):
    Y = P.Y0.copy() if Y is None else Y.copy()
    (J, p), = P.evaluate([Y])
    for _ in range(max_iter):
        cands = P.neighbor_moves(Y, p)
        if not cands:
            break
        res = P.evaluate(cands)
        k = int(np.argmin([r[0] for r in res]))
        if res[k][0] < J - 1e-6:
            Y, (J, p) = cands[k], res[k]
        else:
            break
    return Y


def beam(P, width=20, depth=8):
    (J0, p0), = P.evaluate([P.Y0])
    beam_ = [(J0, P.Y0, p0)]
    best = beam_[0]
    for _ in range(depth):
        cands, seen = [], set()
        for _, Y, p in beam_:
            for Z in P.neighbor_moves(Y, p, top_src=4, fracs=(0.5, 1.0)):
                key = tuple(np.round(P.q_of(Z), 3))
                if key not in seen:
                    seen.add(key); cands.append(Z)
        if not cands:
            break
        res = P.evaluate(cands)
        order = np.argsort([r[0] for r in res])[:width]
        beam_ = [(res[i][0], cands[i], res[i][1]) for i in order]
        if beam_[0][0] < best[0]:
            best = beam_[0]
    return best[1]


def sa(P, budget=BUDGET, T0=2.0, T1=0.02, seed=0):
    rng = np.random.default_rng(seed)
    Y = P.Y0.copy(); (J, p), = P.evaluate([Y])
    best = (J, Y)
    for i in range(budget):
        T = T0 * (T1 / T0) ** (i / budget)
        Z = P.random_neighbor(Y, p, rng)
        if Z is None:
            continue
        (Jz, pz), = P.evaluate([Z])
        if Jz < J or rng.random() < np.exp(-(Jz - J) / T):
            Y, J, p = Z, Jz, pz
            if J < best[0]:
                best = (J, Y)
    return best[1]


def ga(P, pop=40, gens=None, budget=BUDGET, seed=0, elite=2, pmut=0.9):
    rng = np.random.default_rng(seed)
    gens = gens or budget // pop - 1
    (J0, p0), = P.evaluate([P.Y0])
    popu = [P.Y0.copy()]
    while len(popu) < pop:                      # 초기해: 원래 계획에서 무작위 이웃 1~4번
        Y, p = P.Y0.copy(), p0
        for _ in range(rng.integers(1, 5)):
            Z = P.random_neighbor(Y, p, rng)
            if Z is not None:
                Y = Z
        popu.append(Y)
    fit = [r[0] for r in P.evaluate(popu)]
    preds = [r[1] for r in P.evaluate(popu)]
    for _ in range(gens):
        order = np.argsort(fit)
        new = [popu[i] for i in order[:elite]]
        newp = [preds[i] for i in order[:elite]]
        while len(new) < pop:
            a, b = (min(rng.choice(pop, 3, replace=False), key=lambda i: fit[i]) for _ in range(2))
            mask = rng.random(24) < 0.5                       # 행(원래 시간) 단위 교차
            C = np.where(mask[:, None], popu[a], popu[b])
            if not P.feasible(C):
                C = popu[a].copy()
            pc = preds[a]
            if rng.random() < pmut:
                for _ in range(rng.integers(1, 3)):
                    Z = P.random_neighbor(C, pc, rng)
                    if Z is not None:
                        C = Z
            new.append(C); newp.append(pc)
        res = P.evaluate(new)
        popu, fit, preds = new, [r[0] for r in res], [r[1] for r in res]
    return popu[int(np.argmin(fit))]


def cpsat(P, unit=10, time_limit=10.0, polish=True):
    """대리모형: 시간 t의 부하 = (t시 생산량만 v로 바꾸고 나머지는 원래일 때) t시 예측값.
    q_t를 unit 단위 정수로, 이동량 m[s,t]도 unit 단위 정수로 둔 정수계획을 CP-SAT으로 품.
    이웃 시간 피처(계획 전/후 1h, A_plan_lead_max) 효과는 무시하므로 실제 모델로 다시 검증."""
    cfg = P.cfg
    q0u = np.round(P.q0 / unit).astype(int)
    capu = np.floor(P.cap / unit + 1e-9).astype(int)
    capu = np.maximum(capu, q0u)
    # 부하표 L_t[v], v = 0..capu_t
    rows, owners = [], []
    for t in range(24):
        for v in range(capu[t] + 1):
            q = P.q0.copy(); q[t] = v * unit
            rows.append(q); owners.append((t, v))
    preds = P.predict_q(np.stack(rows))
    table = [np.zeros(capu[t] + 1, dtype=int) for t in range(24)]
    for (t, v), pr in zip(owners, preds):
        table[t][v] = int(round(pr[t] * 100))           # kW*100 정수
    m = cp_model.CpModel()
    mv = {}
    for s in range(24):
        for t in range(24):
            if s != t and P.allowed[s, t]:
                mv[s, t] = m.NewIntVar(0, int(q0u[s]), f"m{s}_{t}")
    qv, load = [], []
    for t in range(24):
        inflow = sum(mv[s, t] for s in range(24) if (s, t) in mv)
        outflow = sum(mv[t, u] for u in range(24) if (t, u) in mv)
        qt = m.NewIntVar(0, int(capu[t]), f"q{t}")
        m.Add(qt == int(q0u[t]) + inflow - outflow)
        lt = m.NewIntVar(0, 100000, f"l{t}")
        m.AddElement(qt, table[t].tolist(), lt)
        qv.append(qt); load.append(lt)
    for s in range(24):
        m.Add(sum(mv[s, t] for t in range(24) if (s, t) in mv) <= int(q0u[s]))
    moved = sum(mv.values())
    m.Add(moved <= int(cfg.budget * q0u.sum()))
    newb = []
    for t in range(24):
        if q0u[t] == 0:
            b = m.NewBoolVar(f"n{t}"); m.Add(qv[t] >= 1).OnlyEnforceIf(b); m.Add(qv[t] == 0).OnlyEnforceIf(b.Not())
            newb.append(b)
    if newb:
        m.Add(sum(newb) <= cfg.max_new_active)
    M = m.NewIntVar(0, 100000, "M")
    for lt in load:
        m.Add(M >= lt)
    tot = max(q0u.sum(), 1)
    prem = sum(int(round((P.labor[t] - P.labor[s]) * 100)) * v for (s, t), v in mv.items())
    # 목적: 100*M(kW*100) + λm*100*moved/tot*100 + λl*100*prem/tot  → 모두 kW*100 스케일로 정수화
    scale = 1000
    m.Minimize(scale * M + int(round(cfg.lam_move * 100 * 100 * scale / tot)) * moved
               + int(round(cfg.lam_labor * 100 * scale / tot)) * prem)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 2
    st = solver.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return P.Y0.copy(), "실패"
    Y = np.diag(P.q0.astype(float))
    for (s, t), v in mv.items():
        a = solver.Value(v) * unit
        if a > 0:
            a = min(a, Y[s, s])
            Y[s, s] -= a; Y[s, t] += a
    if not P.feasible(Y):            # 반올림으로 상한을 살짝 넘는 경우 원래 계획으로
        return P.Y0.copy(), "반올림 불가"
    if polish:
        Y = greedy(P, Y)
    return Y, solver.StatusName(st)


METHODS = {
    "Greedy(지역탐색)": lambda P: greedy(P),
    "Beam Search": lambda P: beam(P),
    "Simulated Annealing": lambda P: sa(P),
    "Genetic Algorithm": lambda P: ga(P),
    "CP-SAT(대리모형)+다듬기": lambda P: cpsat(P)[0],
}

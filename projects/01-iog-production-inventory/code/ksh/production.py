"""생산계획: 다음 주(일~토) 날짜별 job 수를 정한다.

토요일에 한 번 정하면 그 주 동안 못 고친다 [NOTICE]. 그래서 '평균에 맞춘 계획'이 아니라
'수요가 어떻게 움직여도 기대비용이 가장 작은 계획'이 필요하다.

1) lot_size()      결정적 DP (요일별 비용곡선 + 보관비). 후보 계획을 만든다.
2) improve()       SAA(Sample Average Approximation) 국소탐색. 수요 시나리오 수천 개 위에서
                   생산비 + 보관비 + 결품비 + 못 판 매출 + 자재 제약(긴급 할증·생산 차단)을 한꺼번에 평가한다.
                   → 요일별·예측거리별 안전재고가 따로 정해지고(월요일분은 적게, 금·토분은 많이),
                     금요일 몰아생산(P2) 같은 배치 결정도 자재 상황과 같이 판단한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import config as C
from .calendar import add, can_produce, has_demand, to_date
from .costs import curves


# ================================================================== 1) 결정적 DP
def lot_size(product: str, days: list, need: dict, init_fg: float = 0.0, max_inv_jobs: int = 900,
             allowed: dict | None = None) -> dict:
    """need[d](개)를 결품 없이 채우는 최소비용 job 계획. 비용 = 요일별 생산비 + 보관비 30/개·일."""
    cv = curves()
    INF = 1e30
    hold = C.FG_HOLD_COST * C.JOB_SIZE
    V = np.full(max_inv_jobs + 1, INF)
    V[min(int(init_fg // C.JOB_SIZE), max_inv_jobs)] = 0.0
    choice = []
    nr = np.arange(C.MAX_JOBS + 1)
    for d in days:
        D = int(math.ceil(need.get(d, 0) / C.JOB_SIZE))
        ok_day = can_produce(product, d) and (allowed is None or allowed.get(d, True))
        cost_n = cv.array(product, d) if ok_day else None
        NV = np.full_like(V, INF)
        arg = np.full(len(V), -1, np.int64)
        for I in np.nonzero(V < INF)[0]:
            if ok_day:
                J = I + nr - D
                m = (J >= 0) & (J <= max_inv_jobs)
                tot = V[I] + cost_n[m] + hold * J[m]
                Jm, better = J[m], None
                better = tot < NV[Jm]
                NV[Jm[better]] = tot[better]
                arg[Jm[better]] = I * 1000 + nr[m][better]
            else:
                J = I - D
                if 0 <= J <= max_inv_jobs and V[I] + hold * J < NV[J]:
                    NV[J] = V[I] + hold * J
                    arg[J] = I * 1000
        choice.append(arg)
        V = NV
    if not np.isfinite(V).any() or V.min() >= INF:
        raise ValueError(f"{product}: 결품 없이 채울 수 없음")
    J = int(np.argmin(V))
    plan = {}
    for t in range(len(days) - 1, -1, -1):
        I, n = divmod(int(choice[t][J]), 1000)
        plan[days[t]] = n
        J = I
    return plan


def coverage(plan: dict, days: list, product: str) -> dict:
    """생산일 → 그 생산분이 채우는 수요일 목록 (직전 생산일이 다음 생산일 전까지를 덮는다고 봄)."""
    cov, cur = {}, None
    for d in days:
        if plan.get(d, 0) > 0:
            cur = d
            cov[cur] = []
        if cur is not None and has_demand(product, d):
            cov[cur].append(d)
    return cov


# ================================================================== 2) 자재 가용성 모델
@dataclass
class MaterialView:
    """생산계획을 평가할 때 쓰는 자재 사정 요약.
    committed[m][t] : t일까지 확정적으로 들어오는 누적량 (현재고 + 이미 넣은 발주)
    normal_from[m]  : 지금 일반발주하면 처음 도착 가능한 날짜 인덱스 (그 뒤로는 사실상 무제한)
    urgent_from[m]  : 긴급 가능한 첫 날짜 인덱스 (M2만), 할증 urgent_premium/개
    """
    committed: dict
    normal_from: dict
    urgent_from: dict
    urgent_premium: float = C.UNIT_COST[("M2", "urgent")] - C.UNIT_COST[("M2", "normal")]


def material_view(days: list, today, on_hand: dict, pipeline: list, round_start=None) -> MaterialView:
    today = to_date(today)
    first = max(today, to_date(round_start or today))
    com, nf, uf = {}, {}, {}
    for m in C.MATERIALS:
        arr = np.zeros(len(days))
        for o in pipeline:
            if o.material == m and o.arrival in days:
                arr[days.index(o.arrival)] += o.qty
            elif o.material == m and o.arrival < days[0]:
                pass
        com[m] = on_hand[m] + np.cumsum(arr)
        e_n = add(first, C.LEAD[(m, "normal")])
        nf[m] = next((i for i, d in enumerate(days) if d >= e_n), len(days))
        if (m, "urgent") in C.LEAD:
            e_u = add(first, C.LEAD[(m, "urgent")])
            uf[m] = next((i for i, d in enumerate(days) if d >= e_u), len(days))
    return MaterialView(com, nf, uf)


def apply_materials(jobs: dict, days: list, mv: MaterialView):
    """계획 job 수를 자재 제약으로 깎고, 긴급발주가 필요한 양을 센다.
    jobs[p] = np.array(len(days)). 반환 (실제 job 수, 긴급 M2 개수)."""
    made = {p: np.zeros(len(days), np.int64) for p in C.PRODUCTS}
    used = {m: 0.0 for m in C.MATERIALS}
    urgent = {m: 0.0 for m in mv.urgent_from}
    for t in range(len(days)):
        for p in C.MATERIAL_PRIORITY:
            want = int(jobs[p][t])
            if want <= 0:
                continue
            cap = want
            for m, r in C.BOM[p].items():
                if t >= mv.normal_from[m]:
                    continue                                   # 일반발주로 맞출 수 있음
                if m in mv.urgent_from and t >= mv.urgent_from[m]:
                    continue                                   # 긴급으로 메울 수 있음 (할증은 아래에서)
                avail = mv.committed[m][t] - used[m]
                cap = min(cap, int(max(avail, 0) // (r * C.JOB_SIZE)))
            made[p][t] = cap
            for m, r in C.BOM[p].items():
                used[m] += cap * C.JOB_SIZE * r
        for m in urgent:                                       # 긴급 구간의 누적 부족 최대치 = 긴급 발주량
            if mv.urgent_from[m] <= t < mv.normal_from[m]:
                urgent[m] = max(urgent[m], used[m] - mv.committed[m][t])
    return made, sum(urgent.values())


# ================================================================== 3) SAA 국소탐색
class WeekProblem:
    """다음 주 생산계획 평가기.

    sim_days : 오늘(운영 전)부터 다음 주 토요일까지. 오늘~이번 주 남은 날은 이미 입력된 값(locked).
    demand   : {p: (S, len(sim_days))} 시나리오
    decide   : 결정하는 날짜 (다음 주)
    terminal : 주 마지막 날 남은 완제품 1개의 가치 {p: 원} (라운드 마지막 주면 0)
    """

    def __init__(self, sim_days, demand, decide, locked, fg0, mv: MaterialView, terminal, round_end):
        self.days = sim_days
        self.D = demand
        self.decide = [d for d in decide if d <= round_end]
        self.idx = {d: i for i, d in enumerate(sim_days)}
        self.locked = locked
        self.fg0 = fg0
        self.mv = mv
        self.terminal = terminal
        self.cv = curves()
        self.round_end = round_end

    def jobs_array(self, x: dict) -> dict:
        out = {}
        for p in C.PRODUCTS:
            a = np.zeros(len(self.days), np.int64)
            for d, n in self.locked.get(p, {}).items():
                if d in self.idx:
                    a[self.idx[d]] = n
            for d, n in x.get(p, {}).items():
                a[self.idx[d]] = n
            out[p] = a
        return out

    def evaluate(self, x: dict, detail: bool = False):
        jobs = self.jobs_array(x)
        made, urgent = apply_materials(jobs, self.days, self.mv)
        cost = self.mv.urgent_premium * urgent + (C.ORDER_COST["M2"] if urgent > 0 else 0)
        info = {"urgent_M2": urgent, "prod": 0.0, "hold": 0.0, "short": 0.0, "lost": 0.0, "terminal": 0.0}
        for p in C.PRODUCTS:
            unit_mat = sum(C.UNIT_COST[(m, "normal")] * r for m, r in C.BOM[p].items())
            for d in self.decide:
                n = int(made[p][self.idx[d]])
                info["prod"] += self.cv.of(p, d, n) + unit_mat * n * C.JOB_SIZE   # 인건비·셋업 + 자재비
            fg = np.full(self.D[p].shape[0], float(self.fg0[p]))
            hold = short = 0.0
            for t in range(len(self.days)):
                fg = fg + made[p][t] * C.JOB_SIZE
                dem = self.D[p][:, t]
                s = np.maximum(dem - fg, 0.0)
                fg = np.maximum(fg - dem, 0.0)
                hold += fg.mean() * C.FG_HOLD_COST
                short += s.mean()
            info["hold"] += hold
            info["short"] += short * C.STOCKOUT_COST
            info["lost"] += short * C.PRICE[p]
            info["terminal"] -= self.terminal[p](fg)
        cost += info["prod"] + info["hold"] + info["short"] + info["lost"] + info["terminal"]
        if detail:
            info["made"] = {p: {d: int(made[p][self.idx[d]]) for d in self.decide} for p in C.PRODUCTS}
            info["total"] = cost
            return cost, info
        return cost

    def improve(self, x: dict, max_rounds: int = 30) -> tuple[dict, float]:
        """좌표 이동 + 날짜 간 이동 국소탐색 (개선 없으면 종료)."""
        x = {p: dict(v) for p, v in x.items()}
        best = self.evaluate(x)
        steps = (1, 2, 5, 10, 20, 40)
        for _ in range(max_rounds):
            improved = False
            for p in C.PRODUCTS:
                prod_days = [d for d in self.decide if can_produce(p, d)]
                for d in prod_days:
                    for s in steps + tuple(-v for v in steps) + ("zero",):
                        cur = x[p].get(d, 0)
                        new = 0 if s == "zero" else cur + s
                        if new == cur or not 0 <= new <= C.MAX_JOBS:
                            continue
                        x[p][d] = new
                        v = self.evaluate(x)
                        if v < best - 1.0:
                            best, improved = v, True
                        else:
                            x[p][d] = cur
                for i in prod_days:                    # i 의 생산을 j 로 옮기기 (배치 합치기/나누기)
                    for j in prod_days:
                        if i == j or x[p].get(i, 0) == 0:
                            continue
                        for s in (5, 20, "all"):
                            ci, cj = x[p].get(i, 0), x[p].get(j, 0)
                            mv = ci if s == "all" else min(s, ci)
                            if cj + mv > C.MAX_JOBS:
                                continue
                            x[p][i], x[p][j] = ci - mv, cj + mv
                            v = self.evaluate(x)
                            if v < best - 1.0:
                                best, improved = v, True
                            else:
                                x[p][i], x[p][j] = ci, cj
            if not improved:
                break
        return x, best


def terminal_value(product: str, next_days: list, next_demand: list, round_end):
    """주 마지막 날 남은 완제품의 가치 함수. 다음 주 생산을 그만큼 덜 해도 되므로
    (한계 인건비 + 자재비) − 추가 보관일 × 30. 다음 날들 수요를 넘는 양은 점점 가치가 줄고, 라운드 밖은 0."""
    cv = curves()
    n0 = 280 if product == "P1" else 90
    base = cv.marginal_unit_cost(product, n0) + sum(C.UNIT_COST[(m, "normal")] * r for m, r in C.BOM[product].items())
    tiers = []
    for k, (d, dem) in enumerate(zip(next_days, next_demand)):
        if d > to_date(round_end) or dem <= 0:
            continue
        v = base
        if C.TERMINAL_SUNDAY_AVG and product == "P2" and d.weekday() == 6:
            # [11/8] 다음 주 일요일 P2: 남겨 두면 '일요일 생산'을 통째로 아낀다. 일요일은 P2가 가장 비싼 날이고
            # 셋업비 400만도 빠지므로, 요일 중앙값 한계비용 대신 일요일 실제 평균 생산비(셋업 포함)로 평가한다.
            n = max(int(np.ceil(dem / C.JOB_SIZE)), 1)
            v = cv.of(product, d, n) / (n * C.JOB_SIZE) + sum(C.UNIT_COST[(m, "normal")] * r for m, r in C.BOM[product].items())
        tiers.append((dem, max(v - C.FG_HOLD_COST * k, 0.0)))

    def f(fg: np.ndarray) -> float:
        val = np.zeros_like(fg)
        rest = fg.copy()
        for cap, v in tiers:
            take = np.minimum(rest, cap)
            val += take * v
            rest = rest - take
        return float(val.mean())
    return f

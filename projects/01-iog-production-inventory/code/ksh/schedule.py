"""작업순서 최적화: 순열 flow shop (n jobs × 20 machines), makespan 최소화.

구성
  makespan()        게임 공식 코드(scheduling_lib.build_schedule)와 같은 값 (tests 로 고정)
  neh()             NEH + Taillard 가속
  iterated_greedy() IG (Ruiz & Stützle 2007) + 부분해 국소탐색 (Dubois-Lacoste et al. 2017)
  best_sequence()   여러 시드를 병렬로 돌려 가장 좋은 순서 (실전 입력용)

시퀀스는 내부에서 0-based 행 번호, 게임 입력은 1-based JobID (to_input_string).
인건비는 floor(makespan/100) 시간 단위라서, 하한과 같은 '시간'에 도달하면 더 돌릴 이유가 없어 조기 종료한다.
"""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # numba 없으면 매우 느리지만 동작은 함
    HAS_NUMBA = False

    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)


# ================================================================== numba 코어
@njit(cache=True)
def _makespan(P, seq, n):
    m = P.shape[1]
    c = np.zeros(m, np.int64)
    for i in range(n):
        j = seq[i]
        c[0] += P[j, 0]
        for k in range(1, m):
            c[k] = max(c[k], c[k - 1]) + P[j, k]
    return c[m - 1]


@njit(cache=True)
def _best_insert(P, seq, k, job, e, q, f):
    """seq[:k] 에 job 을 끼울 최적 위치와 그때 makespan. Taillard(1990) 가속 O(k·m)."""
    m = P.shape[1]
    for i in range(1, k + 1):
        jj = seq[i - 1]
        for j in range(1, m + 1):
            e[i, j] = max(e[i - 1, j], e[i, j - 1]) + P[jj, j - 1]
    for j in range(m + 2):
        q[k + 1, j] = 0
    for i in range(k, 0, -1):
        jj = seq[i - 1]
        for j in range(m, 0, -1):
            q[i, j] = max(q[i + 1, j], q[i, j + 1]) + P[jj, j - 1]
    best = 1 << 60
    bpos = 0
    for pos in range(k + 1):
        val = 0
        for j in range(1, m + 1):
            f[j] = max(f[j - 1], e[pos, j]) + P[job, j - 1]
            v = f[j] + q[pos + 1, j]
            if v > val:
                val = v
        if val < best:
            best = val
            bpos = pos
    return bpos, best


@njit(cache=True)
def _insert(seq, k, pos, job):
    for i in range(k, pos, -1):
        seq[i] = seq[i - 1]
    seq[pos] = job


@njit(cache=True)
def _remove(seq, k, pos):
    job = seq[pos]
    for i in range(pos, k - 1):
        seq[i] = seq[i + 1]
    return job


@njit(cache=True)
def _neh(P, order):
    n, m = P.shape
    seq = np.empty(n, np.int64)
    e = np.zeros((n + 1, m + 1), np.int64)
    q = np.zeros((n + 2, m + 2), np.int64)
    f = np.zeros(m + 1, np.int64)
    seq[0] = order[0]
    for t in range(1, n):
        pos, _ = _best_insert(P, seq, t, order[t], e, q, f)
        _insert(seq, t, pos, order[t])
    return seq


@njit(cache=True)
def _local_search(P, seq, k, cur, e, q, f):
    """삽입 이웃 국소탐색: 각 job을 빼서 가장 좋은 자리에 다시 넣기를 개선이 없을 때까지."""
    improved = True
    while improved:
        improved = False
        perm = np.random.permutation(k)
        snapshot = seq[:k].copy()
        for t in range(k):
            job = snapshot[perm[t]]
            p = 0
            for i in range(k):
                if seq[i] == job:
                    p = i
                    break
            _remove(seq, k, p)
            pos, val = _best_insert(P, seq, k - 1, job, e, q, f)
            _insert(seq, k - 1, pos, job)
            if val < cur:
                cur = val
                improved = True
    return cur


@njit(cache=True)
def _ig(P, cur, best, n_iter, d, temperature, partial_ls, seed, stop_at):
    """IG 본체. cur/best 는 제자리 갱신. 반환 (best_ms, cur_ms, 실제 반복 수)."""
    np.random.seed(seed)
    n, m = P.shape
    e = np.zeros((n + 1, m + 1), np.int64)
    q = np.zeros((n + 2, m + 2), np.int64)
    f = np.zeros(m + 1, np.int64)
    work = np.empty(n, np.int64)
    removed = np.empty(d, np.int64)
    cur_ms = _makespan(P, cur, n)
    best_ms = _makespan(P, best, n)
    it = 0
    while it < n_iter and best_ms > stop_at:
        it += 1
        for i in range(n):
            work[i] = cur[i]
        k = n
        for r in range(d):                       # 파괴: 무작위 d개 제거
            removed[r] = _remove(work, k, np.random.randint(0, k))
            k -= 1
        if partial_ls:                           # 부분해 국소탐색 (IG-pLS)
            part = _makespan(P, work, k)
            _local_search(P, work, k, part, e, q, f)
        for r in range(d):                       # 재건: 하나씩 최적 위치에
            pos, _ = _best_insert(P, work, k, removed[r], e, q, f)
            _insert(work, k, pos, removed[r])
            k += 1
        ms = _local_search(P, work, n, _makespan(P, work, n), e, q, f)
        if ms < cur_ms:
            cur[:] = work
            cur_ms = ms
            if ms < best_ms:
                best[:] = work
                best_ms = ms
        elif np.random.random() <= math.exp(-(ms - cur_ms) / temperature):
            cur[:] = work
            cur_ms = ms
    return best_ms, cur_ms, it


# ================================================================== 공개 API
def makespan(P, seq) -> int:
    seq = np.asarray(seq, np.int64)
    return int(_makespan(np.ascontiguousarray(P, np.int64), seq, len(seq))) if len(seq) else 0


def spt(P, machine: int = 0):
    """게임 Auto 규칙(첫 설비 처리시간 짧은 순)."""
    P = np.ascontiguousarray(P, np.int64)
    seq = np.argsort(P[:, machine], kind="stable").astype(np.int64)
    return seq, makespan(P, seq)


def neh(P):
    P = np.ascontiguousarray(P, np.int64)
    if len(P) == 0:
        return np.empty(0, np.int64), 0
    order = np.argsort(-P.sum(1), kind="stable").astype(np.int64)
    seq = _neh(P, order)
    return seq, makespan(P, seq)


def lower_bound(P) -> int:
    """설비별 하한: max_k (앞쪽 최소 머리 + 설비 k 총부하 + 뒤쪽 최소 꼬리)."""
    P = np.asarray(P, np.int64)
    if len(P) == 0:
        return 0
    cum = np.cumsum(P, 1)
    best = 0
    for k in range(P.shape[1]):
        head = cum[:, k - 1].min() if k else 0
        tail = (cum[:, -1] - cum[:, k]).min()
        best = max(best, int(head + P[:, k].sum() + tail))
    return best


def iterated_greedy(P, seconds: float = 10.0, seed: int = 0, d: int = 4, tp: float = 0.4,
                    partial_ls: bool = True, init=None, max_iter: int | None = None):
    """IG-pLS. 반환 (seq, makespan, info). 하한과 같은 '시간(floor/100)'에 닿으면 조기 종료."""
    P = np.ascontiguousarray(P, np.int64)
    n, m = P.shape
    if n <= 2:
        s, v = neh(P)
        return s, v, {"iters": 0, "seconds": 0.0}
    d = max(1, min(d, n - 1))
    seq = neh(P)[0] if init is None else np.asarray(init, np.int64).copy()
    e = np.zeros((n + 1, m + 1), np.int64); q = np.zeros((n + 2, m + 2), np.int64); f = np.zeros(m + 1, np.int64)
    np.random.seed(seed)
    _local_search(P, seq, n, _makespan(P, seq, n), e, q, f)
    cur, best = seq.copy(), seq.copy()
    temperature = tp * P.sum() / (n * m * 10.0)
    lb = lower_bound(P)
    stop_at = (lb // 100) * 100 + 99          # 이 이하면 인건비 시간이 하한과 같음
    t0, iters, chunk, k = time.time(), 0, 5, 0
    while True:
        if max_iter is not None and iters >= max_iter:
            break
        if max_iter is None and time.time() - t0 >= seconds:
            break
        step = chunk if max_iter is None else min(chunk, max_iter - iters)
        best_ms, _, done = _ig(P, cur, best, step, d, temperature, partial_ls, seed * 100003 + k, stop_at)
        iters += done
        k += 1
        if best_ms <= stop_at:
            break
    ms = makespan(P, best)
    return best, ms, {"iters": iters, "seconds": round(time.time() - t0, 2), "lower_bound": lb,
                      "hit_lb_hour": ms // 100 == lb // 100}


def _worker(args):
    P, seconds, seed, d, partial = args
    s, v, info = iterated_greedy(P, seconds=seconds, seed=seed, d=d, partial_ls=partial)
    return v, s, seed


def best_sequence(P, seconds: float = 30.0, workers: int | None = None, d: int = 4, partial_ls: bool = True):
    """시드 여러 개를 병렬로 돌려 최선 순서를 고른다. 반환 (seq, makespan, info)."""
    P = np.ascontiguousarray(P, np.int64)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(P) <= 2:
        return iterated_greedy(P, seconds=seconds, d=d, partial_ls=partial_ls)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_worker, [(P, seconds, s, d, partial_ls) for s in range(workers)]))
    v, s, seed = min(res, key=lambda r: r[0])
    return s, v, {"workers": workers, "seeds_ms": sorted(r[0] for r in res), "lower_bound": lower_bound(P)}


# ================================================================== 입력 형식
def to_input_string(seq) -> str:
    """게임 'Job sequence' 칸에 붙여넣는 문자열 (1-based JobID, 콤마)."""
    return ",".join(str(int(j) + 1) for j in seq)


def from_input_string(s: str) -> np.ndarray:
    return np.array([int(x) - 1 for x in s.replace(" ", "").split(",") if x], np.int64)


def check_permutation(seq, n: int) -> None:
    if sorted(int(j) for j in seq) != list(range(n)):
        raise ValueError(f"순서가 JobID 1~{n}의 순열이 아님")

"""스케줄러: 공식 계산과 같은 makespan, 삽입 가속이 전수조사와 같은 답, IG가 NEH보다 나쁘지 않음."""
import numpy as np

from ksh import schedule as S
from ksh.data import ptable


def official(P, job_ids):
    """Kahkim/scheduling_lib.build_schedule 과 같은 점화식 (JobID 1-based)."""
    m = P.shape[1]
    prev = None
    for j in job_ids:
        row = P[j - 1]
        cur = [0] * m
        for k in range(m):
            start = max(prev[k] if prev else 0, cur[k - 1] if k else 0)
            cur[k] = start + row[k]
        prev = cur
    return prev[-1]


def test_makespan_matches_official():
    P = ptable("P1", "mon")[:60]
    rng = np.random.default_rng(1)
    for _ in range(10):
        seq = rng.permutation(60)
        assert S.makespan(P, seq) == official(P, [j + 1 for j in seq])


def test_taillard_insertion_equals_bruteforce():
    P = ptable("P2", "fri")[:40]
    rng = np.random.default_rng(2)
    seq = rng.permutation(39).astype(np.int64)
    e = np.zeros((41, 21), np.int64); q = np.zeros((42, 22), np.int64); f = np.zeros(21, np.int64)
    pos, val = S._best_insert(P, seq.copy(), 39, 39, e, q, f)
    brute = min(S.makespan(P, np.insert(seq, p, 39)) for p in range(40))
    assert val == brute


def test_ig_not_worse_than_neh_and_valid():
    P = ptable("P1", "thu")[:120]
    seq, ms, info = S.iterated_greedy(P, max_iter=20, seed=0)
    S.check_permutation(seq, 120)
    assert ms <= S.neh(P)[1]
    assert ms >= S.lower_bound(P)
    assert S.from_input_string(S.to_input_string(seq)).tolist() == list(seq)

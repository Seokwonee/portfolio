#!/usr/bin/env python3
"""
bench.py — 알고리즘 성능 측정 하네스
====================================

왜 필요한가
-----------
경기 하나의 결과는 잡음이 아주 크다. 한두 판 이겼다고 알고리즘이 좋아진 게 아니다.
교수님 tools/tournament.py가 기본 시드 12개(=24경기), tournament_random_teams.py가
쌍당 200시행(=400경기)을 쓰는 것도 그래서다.

이 스크립트는 두 알고리즘을 여러 시드 x 여러 팀조합 x 홈원정 교환으로 붙이고,
승점비율을 Wilson 95% 신뢰구간과 함께 낸다. 구간이 0.5를 넘어야 "이겼다"고 말할 수 있다.

튜닝 시드와 검증 시드를 반드시 분리한다 (--split). 튜닝에 쓴 시드로 성능을 보고하면
그건 그냥 과적합이다.

사용법
------
    # 0) 먼저 JSON 스키마 확인 (최초 1회)
    python bench.py --repo ~/my_baseball --inspect

    # 1) 내 알고리즘 vs 교수님 Tabu 예제, 튜닝용 시드 20개
    python bench.py --repo ~/my_baseball \
        --a my_algo_v1.py --b examples/example_tabu_lineup.py \
        --seeds 20 --split tune

    # 2) 개선 후, 한 번도 안 쓴 검증 시드로 최종 확인
    python bench.py --repo ~/my_baseball \
        --a my_algo_v1.py --b examples/example_tabu_lineup.py \
        --seeds 40 --split holdout
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

# 팀 조합. 전력 편중을 피하려고 서로 다른 조합을 돌린다.
DEFAULT_TEAM_PAIRS = [
    ("삼성", "KT"), ("LG", "두산"), ("KIA", "롯데"),
    ("NC", "SSG"), ("키움", "한화"),
]

# 시드 분리 — 겹치지 않게 완전히 다른 대역을 쓴다
SEED_BASE = {"tune": 1000, "holdout": 900000}


# ---------------------------------------------------------------- 통계
def wilson(wins, n, z=1.96):
    """승점비율의 Wilson 95% 신뢰구간. 표본이 작을 때 정규근사보다 훨씬 정직하다."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, center - half), min(1.0, center + half)


# ---------------------------------------------------------------- JSON 파싱
def _walk(obj, path=""):
    """중첩 JSON을 전부 훑어서 (경로, 값) 쌍을 뱉는다. 스키마를 모를 때 쓴다."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, obj


def inspect_output(outdir):
    """--inspect 모드: 엔진이 뱉은 JSON 구조를 그대로 보여준다."""
    for fn in sorted(os.listdir(outdir)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(outdir, fn)
        print(f"\n===== {fn} =====")
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for path, val in _walk(data):
            if "[" in path and not any(
                    path.startswith(pref) for pref in ("games[0]", "results[0]", "series[0]")):
                # 배열은 첫 원소만 보여줘 출력을 줄인다
                if "[0]" not in path:
                    continue
            print(f"  {path} = {val!r}"[:160])


def parse_series(outdir, name_a, name_b):
    """3연전 결과에서 승점과 득실차를 뽑는다.

    실제 match_summary.json 스키마 (--inspect로 확인):
        score.A = 1.0            <- 키 이름 자체가 참가자 ID
        score.B = 2.0
        winner = 'B'
        games[i].home_student / .away_student   <- 그 경기에서 누가 홈이었나
        games[i].result.home_score / .away_score
    """
    path = os.path.join(outdir, "match_summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    score = data.get("score") or {}
    if name_a not in score or name_b not in score:
        return None

    # 경기별 득실 — 승점은 3연전당 3점뿐이라 잡음이 크다.
    # 득실차는 같은 경기 수에서 훨씬 많은 정보를 담아 개선 여부를 빨리 보여준다.
    runs_a = runs_b = 0
    games = data.get("games") or []
    for g in games:
        r = g.get("result") or {}
        hs, as_ = r.get("home_score"), r.get("away_score")
        if hs is None or as_ is None:
            continue
        if g.get("home_student") == name_a:
            runs_a += hs; runs_b += as_
        elif g.get("away_student") == name_a:
            runs_a += as_; runs_b += hs

    return {"points_a": float(score[name_a]), "points_b": float(score[name_b]),
            "games": len(games) or 3, "runs_a": runs_a, "runs_b": runs_b}


# ---------------------------------------------------------------- 실행
def run_one(repo, algo_a, algo_b, team_a, team_b, seed, outroot, timeout=900):
    name_a, name_b = "A", "B"
    outdir = os.path.join(outroot, f"s{seed}_{team_a}_{team_b}")
    cmd = [sys.executable, "-m", "kbo_sim.cli",
           "--a-name", name_a, "--a-team", team_a, "--a-algo", algo_a,
           "--b-name", name_b, "--b-team", team_b, "--b-algo", algo_b,
           "--seed", str(seed), "--out", outdir]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=timeout)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout)[-600:], "elapsed": elapsed}
    res = parse_series(outdir, name_a, name_b)
    if res is None:
        return {"error": "match_summary.json 파싱 실패 — --inspect로 스키마를 확인하세요",
                "outdir": outdir, "elapsed": elapsed}
    res["elapsed"] = elapsed
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="my_baseball 리포 경로")
    ap.add_argument("--a", default="my_algo_v1.py", help="내 알고리즘 (리포 기준 상대경로)")
    ap.add_argument("--b", default="examples/example_tabu_lineup.py", help="상대(baseline)")
    ap.add_argument("--seeds", type=int, default=20, help="시드 개수")
    ap.add_argument("--split", choices=["tune", "holdout"], default="tune")
    ap.add_argument("--pairs", type=int, default=3, help="사용할 팀 조합 수 (최대 5)")
    ap.add_argument("--inspect", action="store_true", help="JSON 스키마만 확인하고 종료")
    ap.add_argument("--keep", action="store_true", help="출력 폴더 보존")
    ap.add_argument("--workers", type=int, default=4,
                    help="동시 실행 프로세스 수. 경기는 서로 독립이라 그냥 병렬로 돌리면 된다")
    ap.add_argument("--dump", default=None,
                    help="경기 JSON을 이 폴더에 보존 (diagnose.py 입력용)")
    args = ap.parse_args()

    repo = os.path.abspath(os.path.expanduser(args.repo))
    if args.dump:
        outroot = os.path.abspath(os.path.expanduser(args.dump))
        os.makedirs(outroot, exist_ok=True)
        args.keep = True
    else:
        outroot = tempfile.mkdtemp(prefix="bench_")
    base = SEED_BASE[args.split]
    pairs = DEFAULT_TEAM_PAIRS[:max(1, min(args.pairs, len(DEFAULT_TEAM_PAIRS)))]

    try:
        if args.inspect:
            print("스키마 확인용으로 1경기만 돌립니다...")
            r = run_one(repo, args.a, args.b, pairs[0][0], pairs[0][1], base, outroot)
            if "error" in r and "outdir" not in r:
                print("실행 실패:\n", r["error"])
                return 1
            od = r.get("outdir") or os.path.join(outroot, f"s{base}_{pairs[0][0]}_{pairs[0][1]}")
            inspect_output(od)
            print(f"\n(폴더: {od})")
            args.keep = True
            return 0

        # 홈/원정 + 팀을 교환해가며 돌려 팀 전력 유불리를 상쇄한다
        jobs = []
        for i in range(args.seeds):
            seed = base + i * 7
            ta, tb = pairs[i % len(pairs)]
            swap = (i // len(pairs)) % 2 == 1      # 절반은 팀을 맞바꿔서
            jobs.append((seed, tb, ta) if swap else (seed, ta, tb))

        tot_a = tot_b = tot_g = 0.0
        ra = rb = 0
        per_pair = defaultdict(lambda: [0.0, 0.0])
        fails = []
        t_start = time.time()

        # 경기끼리는 완전히 독립이므로 병렬로 돌린다. subprocess라 스레드로 충분하다.
        done = 0
        with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(run_one, repo, args.a, args.b, ta, tb, seed, outroot):
                    (seed, ta, tb) for (seed, ta, tb) in jobs}
            for fut in cf.as_completed(futs):
                seed, ta, tb = futs[fut]
                done += 1
                try:
                    r = fut.result()
                except Exception as e:  # noqa: BLE001
                    fails.append((seed, ta, tb, repr(e)))
                    continue
                if "error" in r:
                    fails.append((seed, ta, tb, r["error"]))
                    print(f"  [{done}/{len(jobs)}] seed={seed} {ta}/{tb}  실패")
                    continue
                tot_a += r["points_a"]
                tot_b += r["points_b"]
                tot_g += r["games"]
                ra += r["runs_a"]; rb += r["runs_b"]
                per_pair[f"{ta}/{tb}"][0] += r["points_a"]
                per_pair[f"{ta}/{tb}"][1] += r["points_b"]
                print(f"  [{done}/{len(jobs)}] seed={seed} {ta}/{tb}  "
                      f"A {r['points_a']:.1f} : {r['points_b']:.1f} B  "
                      f"(득점 {r['runs_a']}:{r['runs_b']}, {r['elapsed']:.1f}s)")

        print("\n" + "=" * 62)
        print(f"A = {args.a}")
        print(f"B = {args.b}")
        print(f"시드 대역: {args.split}  ({len(jobs) - len(fails)}시리즈 / {int(tot_g)}경기)")
        print("-" * 62)
        if tot_g > 0:
            p, lo, hi = wilson(tot_a, tot_a + tot_b)
            print(f"A 승점비율  {p:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
            if lo > 0.5:
                verdict = "A가 통계적으로 우세 (CI 하한 > 0.5)"
            elif hi < 0.5:
                verdict = "B가 통계적으로 우세 (CI 상한 < 0.5)"
            else:
                verdict = "판정 불가 — 시드를 더 늘리세요 (구간이 0.5를 걸침)"
            print(f"판정: {verdict}")
            dpg = (ra - rb) / tot_g if tot_g else 0.0
            print(f"득점  A {ra} : {rb} B   경기당 득실차 {dpg:+.2f}"
                  f"   (승점보다 잡음이 적어 개선 여부를 빨리 보여준다)")
            print("-" * 62)
            for k, (a, b) in sorted(per_pair.items()):
                if a + b > 0:
                    print(f"  {k:>14}  {a / (a + b):.3f}  ({a:.1f} : {b:.1f})")
        print(f"소요 {time.time() - t_start:.0f}s")
        if fails:
            print(f"\n실패 {len(fails)}건. 첫 건:\n{fails[0][3]}")
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(outroot, ignore_errors=True)
        else:
            print(f"\n출력 보존: {outroot}")


if __name__ == "__main__":
    sys.exit(main())

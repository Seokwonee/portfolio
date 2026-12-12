#!/usr/bin/env python3
"""
diagnose.py — 경기 로그에서 '어디서 이기고 어디서 지는지' 뽑아내는 도구
=======================================================================

왜 필요한가
-----------
승점비율 0.486은 "졌다"는 것만 알려주지 "왜 졌는지"는 안 알려준다.
파라미터를 감으로 만지는 건 여기서 시작되는 삽질이다.

엔진은 game{N}.json에 이닝별 라인업, 선수 체력, 타석 결과를 전부 남긴다.
이 스크립트는 그걸 읽어서 두 알고리즘을 이닝 단위로 비교한다.

특히 보려는 것:
  - 이닝별 득점 곡선: 초반에 지는가 종반에 지는가
    (교수님 예제 문서가 스스로 인정한 약점이 7~9회 붕괴다. 거기서 이기고 있나?)
  - 이닝별 팀 체력: 자원을 언제 태우고 있나
  - DH 활용: 최고 타자를 제대로 피신시키고 있나
  - 투수 운용: 몇 명을 몇 이닝씩 쓰나

사용법
------
    # 1) 경기 JSON을 남기면서 벤치 실행
    python bench.py --repo . --a my_algo_v1.py \
        --b examples/example_tabu_lineup.py --seeds 12 --dump ./logs

    # 2) 진단
    python diagnose.py ./logs

    # 스키마가 안 맞아 추출이 실패하면
    python diagnose.py ./logs --peek
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict


# ------------------------------------------------------------------ 유틸
def g(d, *keys, default=None):
    """dict에서 여러 후보 키 중 먼저 있는 걸 반환. 스키마 이름이 불확실할 때 쓴다."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def player_field(entry, *keys, default=None):
    """라인업 항목이 정수 pCode일 수도, 상세 dict일 수도 있다."""
    if isinstance(entry, dict):
        return g(entry, *keys, default=default)
    return default


def player_code(entry):
    if isinstance(entry, dict):
        return g(entry, "pCode", "pcode", "code", "id")
    try:
        return int(entry)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ peek
def peek(paths, limit=2):
    """이벤트 타입별로 실제 구조를 하나씩 보여준다. 추출이 실패할 때 쓴다."""
    seen = defaultdict(int)
    with open(paths[0], encoding="utf-8") as f:
        data = json.load(f)
    print("=== 최상위 키 ===")
    print(" ", list(data.keys()))
    print("\n=== result ===")
    print(" ", json.dumps(g(data, "result", default={}), ensure_ascii=False)[:400])
    print("\n=== algo_meta ===")
    print(" ", json.dumps(g(data, "algo_meta", default={}), ensure_ascii=False)[:400])
    print("\n=== 이벤트 타입별 예시 ===")
    for ev in g(data, "events", default=[]):
        t = g(ev, "type", "event", default="?")
        if seen[t] >= limit:
            continue
        seen[t] += 1
        print(f"\n--- {t} ---")
        print(" ", json.dumps(ev, ensure_ascii=False)[:700])
    print("\n=== 타입별 개수 ===")
    counts = defaultdict(int)
    for ev in g(data, "events", default=[]):
        counts[g(ev, "type", "event", default="?")] += 1
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:24s} {v}")


# ------------------------------------------------------------------ 추출
def team_to_student(data):
    """팀명 -> 학생 이름(A/B) 매핑. algo_meta 또는 home/away에서 찾는다."""
    m = {}
    meta = g(data, "algo_meta", default={}) or {}
    for team, info in meta.items():
        s = g(info, "student_name", "student", "name")
        if s:
            m[team] = s
    for side in ("home", "away"):
        blk = g(data, side, default={}) or {}
        tname = g(blk, "name", "full_name", "code")
        s = g(blk, "student_name", "student")
        if tname and s and tname not in m:
            m[tname] = s
    return m


def extract_game(path):
    """한 경기에서 (학생, 이닝) 단위 지표를 뽑는다."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    t2s = team_to_student(data)
    home = g(g(data, "home", default={}) or {}, "name", "code", default="home")
    away = g(g(data, "away", default={}) or {}, "name", "code", default="away")

    # (학생, 이닝) -> 지표
    rec = defaultdict(lambda: {"runs": 0, "health": [], "dh_ops": None,
                               "pitcher": None, "p_health": None, "mismatch": 0})
    pitchers_used = defaultdict(set)
    cur_inning, cur_half = 1, "top"

    for ev in g(data, "events", default=[]):
        t = str(g(ev, "type", "event", default=""))
        inn = g(ev, "inning", default=cur_inning)
        if inn:
            cur_inning = int(inn)
        half = g(ev, "half", default=None)
        if half:
            cur_half = half

        # --- 라인업 이벤트: 체력/DH/투수 ---
        if "lineup" in t:
            team = g(ev, "team", "team_name", "side")
            if team in (None, "home", "away"):
                team = home if team == "home" else (away if team == "away" else team)
            stu = t2s.get(team, team)
            defense = g(ev, "defense", "defense_lineup", default=[]) or []
            if len(defense) >= 10:
                r = rec[(stu, cur_inning)]
                # 앞 8칸이 실제 수비. DH(인덱스 8)는 수비 안 뜀
                hs = [player_field(p, "health", "health_pct") for p in defense[:8]]
                hs = [h for h in hs if isinstance(h, (int, float))]
                if hs:
                    r["health"] = hs
                r["mismatch"] = sum(1 for p in defense[:8]
                                    if player_field(p, "mismatch", default=False))
                dh = defense[8]
                r["dh_ops"] = player_field(dh, "OPS", "ops")
                pit = defense[9]
                pc = player_code(pit)
                r["pitcher"] = pc
                r["p_health"] = player_field(pit, "health", "health_pct")
                if pc is not None:
                    pitchers_used[stu].add(pc)

        # --- 득점 ---
        runs = g(ev, "runs", "runs_scored", default=None)
        if runs and isinstance(runs, (int, float)) and runs > 0:
            # 공격 중인 팀: top=away, bottom=home
            batting = away if cur_half == "top" else home
            stu = t2s.get(batting, batting)
            rec[(stu, cur_inning)]["runs"] += int(runs)

    return rec, pitchers_used, t2s


# ------------------------------------------------------------------ 집계
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logdir", help="bench.py --dump 로 남긴 폴더")
    ap.add_argument("--peek", action="store_true", help="JSON 구조만 확인")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.logdir, "**", "game*.json"),
                             recursive=True))
    if not paths:
        print(f"game*.json을 못 찾았습니다: {args.logdir}")
        return 1
    print(f"경기 파일 {len(paths)}개\n")

    if args.peek:
        peek(paths)
        return 0

    # (학생, 이닝) -> 누적
    runs = defaultdict(int)
    health = defaultdict(list)
    dhops = defaultdict(list)
    mism = defaultdict(list)
    npit = defaultdict(list)
    games = 0
    students = set()

    for p in paths:
        try:
            rec, pu, t2s = extract_game(p)
        except Exception as e:  # noqa: BLE001
            print(f"  파싱 실패 {os.path.basename(p)}: {e!r}")
            continue
        games += 1
        for (stu, inn), r in rec.items():
            students.add(stu)
            runs[(stu, inn)] += r["runs"]
            if r["health"]:
                health[(stu, inn)].append(sum(r["health"]) / len(r["health"]))
            if isinstance(r["dh_ops"], (int, float)):
                dhops[(stu, inn)].append(r["dh_ops"])
            mism[(stu, inn)].append(r["mismatch"])
        for stu, s in pu.items():
            npit[stu].append(len(s))

    if not students:
        print("지표를 하나도 못 뽑았습니다. --peek 로 구조를 확인하세요.")
        return 1

    order = sorted(students)
    innings = list(range(1, 10))

    def table(title, data, fmt="{:6.2f}", per_game=False):
        print(f"\n=== {title} ===")
        print("      " + "".join(f"{i:>7}" for i in innings) + "     합계")
        for stu in order:
            cells, tot = [], 0.0
            for i in innings:
                v = data.get((stu, i))
                if v is None:
                    cells.append("      -")
                    continue
                x = (v / games) if per_game else (sum(v) / len(v) if isinstance(v, list) else v)
                tot += x
                cells.append(fmt.format(x).rjust(7))
            print(f"{stu:>5} " + "".join(cells) + f"  {tot:8.2f}")

    table("이닝별 평균 득점 (경기당)", runs, "{:6.2f}", per_game=True)
    table("이닝별 수비 8명 평균 체력 %", health, "{:6.1f}")
    table("DH 자리 선수의 시즌 OPS", dhops, "{:6.3f}")
    table("포지션 불일치 배치 수 (수비 8칸 중)", mism, "{:6.2f}")

    print("\n=== 경기당 사용 투수 수 ===")
    for stu in order:
        v = npit.get(stu, [])
        if v:
            print(f"{stu:>5}  {sum(v) / len(v):.1f}명")

    print("\n읽는 법")
    print("  - 득점 행의 '합계'가 경기당 총득점. 두 줄의 차이가 곧 득실차다.")
    print("  - 어느 이닝 구간에서 차이가 벌어지는지가 다음 개선 지점이다.")
    print("  - 체력 행은 자원을 '언제' 태웠는지 보여준다. 득점 행과 겹쳐 읽어야 의미가 있다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

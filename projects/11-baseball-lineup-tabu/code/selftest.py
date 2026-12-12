"""엔진 없이 돌리는 자체검증 — 헝가리안 정확성, 실행시간, 반환값 유효성."""
import itertools
import random
import time

import numpy as np
import pandas as pd

import my_algo_v1 as A


# ---------------------------------------------------------------- 1
def test_hungarian():
    rng = random.Random(0)
    bad = 0
    for trial in range(200):
        n = rng.choice([3, 4, 5, 6])
        val = [[rng.uniform(-5, 5) for _ in range(n)] for _ in range(n)]
        assign, total = A.hungarian_max(val)
        assert sorted(assign) == list(range(n)), "배정이 순열이 아님"
        recomputed = sum(val[i][assign[i]] for i in range(n))
        brute = max(sum(val[i][perm[i]] for i in range(n))
                    for perm in itertools.permutations(range(n)))
        if abs(recomputed - total) > 1e-9 or abs(brute - total) > 1e-9:
            bad += 1
    print(f"[1] 헝가리안 vs 전수탐색 200회: 불일치 {bad}건")
    return bad == 0


# ---------------------------------------------------------------- 2
def make_team(rng, n_bat=28, n_pit=20, seed_pcode=10000):
    rows = []
    pc = seed_pcode
    positions = (["내야수"] * 10 + ["외야수"] * 9 + ["포수"] * 4
                 + ["내야수"] * 3 + ["외야수"] * 2)
    for i in range(n_bat):
        pa = rng.choice([600, 500, 400, 300, 150, 60, 20, 5, 2])
        ab = int(pa * 0.88)
        h = int(ab * rng.uniform(0.15, 0.33))
        d, t = int(h * 0.18), int(h * 0.02)
        hr = int(ab * rng.uniform(0.0, 0.06))
        rows.append({
            "pCode": pc, "name": f"타자{i}", "position": positions[i % len(positions)],
            "role": "타자", "PA": pa, "AB": ab, "H": h, "2B": d, "3B": t, "HR": hr,
            "BB": int(pa * rng.uniform(0.04, 0.14)), "HBP": int(pa * 0.01),
            "SO": int(pa * rng.uniform(0.10, 0.28)), "SAC": 2,
            "OPS": rng.uniform(0.45, 0.95),
            "health_pct": rng.uniform(0, 100),
            "swing_count": rng.uniform(0, 16), "swing_target": rng.uniform(8.4, 12.6),
            "pitch_count": np.nan, "pitch_target": np.nan,
        })
        pc += 1
    for i in range(n_pit):
        tbf = rng.choice([700, 500, 300, 180, 90, 40, 15])
        g = rng.choice([28, 60, 45, 20, 10])
        rows.append({
            "pCode": pc, "name": f"투수{i}", "position": "투수", "role": "투수",
            "TBF": tbf, "H": int(tbf * 0.23), "2B": int(tbf * 0.04), "3B": 1,
            "HR": int(tbf * 0.025), "BB": int(tbf * 0.09), "HBP": int(tbf * 0.01),
            "SO": int(tbf * rng.uniform(0.12, 0.28)), "G": g, "NP": tbf * 3.9,
            "ERA": rng.uniform(1.5, 7.0),
            "health_pct": rng.uniform(0, 100),
            "pitch_count": rng.uniform(0, 60),
            "pitch_target": rng.uniform(12, 70),
            "swing_count": np.nan, "swing_target": np.nan,
        })
        pc += 1
    return pd.DataFrame(rows)


def make_matchups(rng, my_df, opp_df, n=400):
    hitters = my_df[my_df["role"] == "타자"]["pCode"].tolist()
    pitchers = opp_df[opp_df["role"] == "투수"]["pCode"].tolist()
    rows = []
    for _ in range(n):
        pa = rng.choice([1, 2, 3, 5, 9, 15, 30])
        h = rng.randint(0, pa)
        rows.append({"pitcherPCode": rng.choice(pitchers), "hitterPCode": rng.choice(hitters),
                     "PA": pa, "AB": pa, "H": h, "2B": 0, "3B": 0, "HR": 0,
                     "BB": 0, "HBP": 0, "SO": rng.randint(0, pa)})
    return pd.DataFrame(rows)


def validate(result, my_df):
    """엔진 student_api.validate_lineups와 같은 규칙으로 검사."""
    roster = set(my_df["pCode"].tolist())
    pitchers = set(my_df[my_df["role"] == "투수"]["pCode"].tolist())
    d, o = result["defense"], result["offense"]
    errs = []
    if len(d) != 10: errs.append(f"defense 길이 {len(d)}")
    if len(set(d)) != len(d): errs.append("defense 중복")
    if any(p not in roster for p in d): errs.append("로스터 외 선수")
    if d[9] not in pitchers: errs.append("10번째가 투수가 아님")
    if any(p in pitchers for p in d[:9]): errs.append("앞 9칸에 투수")
    if len(o) != 9: errs.append(f"offense 길이 {len(o)}")
    if len(set(o)) != len(o): errs.append("offense 중복")
    if set(o) != set(d[:9]): errs.append("offense != defense 앞 9명")
    return errs


def test_run():
    rng = random.Random(7)
    my_df = make_team(rng, seed_pcode=10000)
    opp_df = make_team(rng, seed_pcode=20000)
    mu = make_matchups(rng, my_df, opp_df)
    opp_pitchers = opp_df[opp_df["role"] == "투수"]["pCode"].tolist()

    times, all_errs = [], []
    for inning in range(1, 10):
        ctx = {"inning": inning, "half": "top", "my_score": 2, "opponent_score": 1, "outs": 0,
               "batting_order_start_index": (inning * 4) % 9,
               "my_prev_offense": None, "my_prev_defense": None,
               "opp_prev_offense": None, "opp_prev_defense": None,
               "opp_pitcher_pcode": None if inning == 1 else opp_pitchers[inning % len(opp_pitchers)],
               "opp_catcher_pcode": None, "time_budget_sec": 10.0}
        t0 = time.perf_counter()
        res = A.decide_lineup(my_df, opp_df, mu, ctx, random.Random(100 + inning))
        dt = time.perf_counter() - t0
        times.append(dt)
        errs = validate(res, my_df)
        all_errs += [(inning, e) for e in errs]

    print(f"[2] 9이닝 호출 — 최대 {max(times):.2f}s / 평균 {sum(times)/9:.2f}s "
          f"(제한 10s)")
    print(f"[3] 반환값 규칙 위반: {len(all_errs)}건 {all_errs[:3]}")
    return max(times) < 7.0 and not all_errs


# ---------------------------------------------------------------- 3
def test_behavior():
    """의도한 전략이 실제로 나오는지 확인."""
    rng = random.Random(11)
    my_df = make_team(rng, seed_pcode=10000)
    opp_df = make_team(rng, seed_pcode=20000)
    mu = make_matchups(rng, my_df, opp_df)

    ctx = {"inning": 3, "half": "top", "my_score": 0, "opponent_score": 0, "outs": 0,
           "batting_order_start_index": 0, "opp_pitcher_pcode": None,
           "time_budget_sec": 10.0}
    res = A.decide_lineup(my_df, opp_df, mu, ctx, random.Random(1))

    bat, pit = A.build_profiles(my_df)
    ev = A.Evaluator(bat, pit, 1.0, {}, 3)

    dh = res["defense"][8]
    fresh = {p: ev.fresh_value(p) for p in bat}
    dh_rank = sorted(fresh, key=fresh.get, reverse=True).index(dh) + 1
    print(f"[4] DH 배치 선수의 팀 내 타격가치 순위: {dh_rank}위 / {len(bat)}명")

    lead = res["offense"][0]
    lead_rank = sorted(fresh, key=fresh.get, reverse=True).index(lead) + 1
    print(f"[5] 선두타자의 타격가치 순위: {lead_rank}위")

    used_health = [bat[p]["swings"] / bat[p]["swing_target"] for p in res["defense"][:8]]
    print(f"[6] 수비 8명의 평균 소모율(1.0=탈진): {sum(used_health)/8:.2f}")

    # 투수 선택이 '이닝을 버틸 수 있는' 쪽인지
    chosen = res["defense"][9]
    remain = pit[chosen]["pitch_target"] - pit[chosen]["pitches"]
    print(f"[7] 선택 투수 잔여 투구여력: {remain:.0f}구 (한 이닝 소요 ~15구)")
    return True


if __name__ == "__main__":
    ok1 = test_hungarian()
    ok2 = test_run()
    test_behavior()
    print("\n결과:", "통과" if (ok1 and ok2) else "실패")

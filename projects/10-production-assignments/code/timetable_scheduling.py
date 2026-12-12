from functools import lru_cache
from datetime import date, timedelta

# ==========================================
# 1. 데이터 입력
# ==========================================
BASE_DATE = date(2026, 1, 1)   # 1월 1일 = day 1

courses = {
    "경영과학": {"p": 6, "d": 12, "pred": []},
    "생산관리": {"p": 7, "d": 15, "pred": ["경영과학"]},
    "응용통계": {"p": 4, "d": 11, "pred": []},
    "경제성공학": {"p": 5, "d": 13, "pred": ["응용통계"]},
    "금융공학": {"p": 3, "d": 29, "pred": ["경제성공학"]},
    "품질관리": {"p": 4, "d": 31, "pred": ["응용통계"]},
    "머신러닝": {"p": 4, "d": 34, "pred": []},   # 2월 3일
    "인간공학": {"p": 3, "d": 34, "pred": []},   # 2월 3일
    "기술경영": {"p": 4, "d": 35, "pred": []},   # 2월 4일
}

names = list(courses.keys())
idx = {name: i for i, name in enumerate(names)}
pred_masks = {
    name: sum(1 << idx[p] for p in courses[name]["pred"])
    for name in names
}

N = len(names)
ALL_MASK = (1 << N) - 1

# 모든 공부일수의 합
TOTAL_STUDY_DAYS = sum(courses[name]["p"] for name in names)

# 빈날을 허용하므로 horizon은 조금 넉넉하게 둔다.
# 마지막 시험일(35)보다 너무 늦게 끝내는 것은 불리하므로
# TOTAL_STUDY_DAYS + 최대 시험일 정도면 충분하다.
HORIZON = TOTAL_STUDY_DAYS + max(courses[name]["d"] for name in names)


# ==========================================
# 2. 보조 함수
# ==========================================
def day_to_date(day_num):
    return BASE_DATE + timedelta(days=day_num - 1)

def fmt_date(day_num):
    return day_to_date(day_num).strftime("%m/%d")


# ==========================================
# 3. DP: 최적 목적함수값 계산
# state = (mask, day)
# mask: 이미 끝낸 과목 집합
# day : 현재 날짜(이 날짜부터 다음 행동 시작 가능)
# ==========================================
@lru_cache(None)
def dp(mask, day):
    # 모든 과목을 다 끝냈으면 추가 비용 0
    if mask == ALL_MASK:
        return 0

    # horizon 초과 시 더 이상 유효하지 않음
    if day > HORIZON:
        return float("inf")

    best = float("inf")

    # (1) 빈날 하루 두기
    best = min(best, dp(mask, day + 1))

    # (2) 가능한 과목 하나를 시작
    for name in names:
        bit = 1 << idx[name]
        if mask & bit:
            continue  # 이미 끝낸 과목

        # 선행과목이 아직 안 끝났으면 불가능
        if pred_masks[name] & ~mask:
            continue

        p = courses[name]["p"]
        d = courses[name]["d"]

        start_day = day
        completion_day = day + p - 1
        next_day = completion_day + 1

        # 목적함수 기여값 = |완료일 - 시험일|
        cost = abs(completion_day - d) + dp(mask | bit, next_day)

        if cost < best:
            best = cost

    return best


# ==========================================
# 4. 최적해 개수 세기
# ==========================================
@lru_cache(None)
def count_optimal(mask, day):
    if mask == ALL_MASK:
        return 1

    best = dp(mask, day)
    total = 0

    # 빈날 선택이 최적에 포함되는 경우
    if dp(mask, day + 1) == best:
        total += count_optimal(mask, day + 1)

    # 과목 시작 선택이 최적에 포함되는 경우
    for name in names:
        bit = 1 << idx[name]
        if mask & bit:
            continue
        if pred_masks[name] & ~mask:
            continue

        p = courses[name]["p"]
        d = courses[name]["d"]
        completion_day = day + p - 1
        next_day = completion_day + 1

        if abs(completion_day - d) + dp(mask | bit, next_day) == best:
            total += count_optimal(mask | bit, next_day)

    return total


# ==========================================
# 5. 최적해 하나 복원
# ==========================================
def reconstruct_one_optimal():
    mask = 0
    day = 1
    schedule = []

    while mask != ALL_MASK:
        best = dp(mask, day)

        # 과목 배치를 우선 선택
        chosen = None
        for name in names:
            bit = 1 << idx[name]
            if mask & bit:
                continue
            if pred_masks[name] & ~mask:
                continue

            p = courses[name]["p"]
            d = courses[name]["d"]

            start_day = day
            completion_day = day + p - 1
            next_day = completion_day + 1

            if abs(completion_day - d) + dp(mask | bit, next_day) == best:
                chosen = (name, start_day, completion_day)
                break

        if chosen is not None:
            name, s, c = chosen
            schedule.append((name, s, c))
            mask |= (1 << idx[name])
            day = c + 1
        else:
            # 과목 시작이 아니라 빈날이 최적 선택인 경우
            schedule.append(("빈날", day, day))
            day += 1

    return schedule


# ==========================================
# 6. 결과 출력
# ==========================================
best_score = dp(0, 1)
num_opt = count_optimal(0, 1)
schedule = reconstruct_one_optimal()

print("===== 최적화 결과 =====")
print(f"최소 총점: {best_score}")
print(f"최적해 개수: {num_opt}")
print()

print("[최적 일정(하나)]")
for item in schedule:
    print(item)
print()

total_tardiness = 0
total_earliness = 0

print("===== 과목별 상세 결과 =====")
print("-" * 95)
print(f"{'과목':<10} {'공부기간':>8} {'시작일':>10} {'완료일':>10} {'시험일':>10} {'지연일':>8} {'망각일':>8}")
print("-" * 95)

for name, s, c in schedule:
    if name == "빈날":
        print(f"{name:<10} {1:>8} {fmt_date(s):>10} {fmt_date(c):>10} {'-':>10} {'-':>8} {'-':>8}")
        continue

    d = courses[name]["d"]
    tardiness = max(c - d, 0)
    earliness = max(d - c, 0)

    total_tardiness += tardiness
    total_earliness += earliness

    print(
        f"{name:<10} {courses[name]['p']:>8} {fmt_date(s):>10} {fmt_date(c):>10} "
        f"{fmt_date(d):>10} {tardiness:>8} {earliness:>8}"
    )

print("-" * 95)
print(f"총 학습지연일 = {total_tardiness}")
print(f"총 학습망각일 = {total_earliness}")
print(f"총점 = {total_tardiness + total_earliness}")
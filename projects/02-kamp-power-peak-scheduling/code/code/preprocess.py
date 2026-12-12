"""
preprocess.py — 대회 원본 데이터(okm_augumented_2021.csv) → 전처리본(okm_clean_2021.xlsx)

사용법:
    python preprocess.py ../data/okm_augumented_2021.csv okm_clean_2021.xlsx

처리 규칙 (출력 파일의 '변수설명' 시트와 동일)
  1. 시간: 7/13·7/15의 깨진 값(70~188)을 행 순서대로 0~23으로 복원 → 순서훼손=1
  2. 전력 15/30/45/60분:
       - 순서훼손 날(7/13·7/15) 48행 × 4칸 = 192칸 빈칸
       - 계측 중단 구간(8/28 17시~8/29 11시, 9/8 12시)의 0값 74칸 빈칸
       - 재개 직후 이상값 3칸 빈칸 (8/29 11시 45분=41, 9/8 12시 45분=36·60분=63)
         → 계측 중단·재개 관련 77칸
  3. 평균: 4칸이 모두 있을 때만 재계산
  4. 생산량: 순서훼손 날은 빈칸 (원본 0은 신뢰 불가)
  5. 풍속: 결측 3칸 선형보간 / 강수량: 1/24 00시 결측 = 6.3 (전일 23시 누적값)
  6. 공장인원: 전력 결측 행은 빈칸 (생산량÷전력으로 계산된 값이라 정답 누수 → 모델 미사용)
  7. 인건비: 복원된 시간 기준 재계산 (09~17시 1.0, 그 외 1.5)
  8. [추가] 시간당강수량 = 누적 강수량 차분, 음수(누적 리셋)면 당시 누적값 사용
  9. [추가] 최대15분 = 4칸 최댓값(예측 타깃), 4칸 중 빈칸이 있으면 빈칸
 10. [추가] 최대15분_래그용 = 정상 행은 최대15분, 전력결측 행은 빈 칸을 과거 4주 같은 요일·시각
         같은 칸 평균(소수 1자리)으로 채운 뒤 4칸 최댓값, 순서훼손 행은 빈칸 (래그 피처 생성 전용, 타깃 사용 금지)
 11. [추가] 순서훼손·전력결측·시간단위_학습사용 플래그
"""
import sys
import numpy as np
import pandas as pd

P = ["15분", "30분", "45분", "60분"]
BROKEN_DAYS = [20210713, 20210715]
OUTAGE_ANOMALY = [(20210829, 11, "45분"), (20210908, 12, "45분"), (20210908, 12, "60분")]


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for c in P + ["평균", "생산량"]:
        df[c] = df[c].astype(float)

    # 1. 시간 복원
    df["순서훼손"] = df["날짜"].isin(BROKEN_DAYS).astype(int)
    for d in BROKEN_DAYS:
        m = df["날짜"] == d
        assert m.sum() == 24, f"{d}: 24행이 아님"
        df.loc[m, "시간"] = np.arange(24)

    # 2. 전력 빈칸 처리
    bad = df["순서훼손"] == 1
    df.loc[bad, P] = np.nan
    df[P] = df[P].mask(df[P] == 0)                       # 계측 중단 0값
    for d, h, c in OUTAGE_ANOMALY:                        # 재개 직후 이상값
        df.loc[(df["날짜"] == d) & (df["시간"] == h), c] = np.nan
    df["전력결측"] = (df[P].isna().any(axis=1) & ~bad).astype(int)
    df["시간단위_학습사용"] = df[P].notna().all(axis=1).astype(int)

    # 3. 평균 / 4. 생산량
    df["평균"] = df[P].mean(axis=1).where(df["시간단위_학습사용"] == 1)
    df.loc[bad, "생산량"] = np.nan

    # 5. 풍속·강수량
    df["풍속"] = df["풍속"].interpolate(method="linear", limit_direction="both")
    df.loc[(df["날짜"] == 20210124) & (df["시간"] == 0) & df["강수량"].isna(), "강수량"] = 6.3

    # 6. 공장인원 / 7. 인건비
    df.loc[df["전력결측"] == 1, "공장인원"] = np.nan
    df["인건비"] = np.where(df["시간"].between(9, 17), 1.0, 1.5)

    # 8. 시간당강수량
    L = df["강수량"]
    dl = L.diff()
    df["시간당강수량"] = np.where(dl < 0, L, dl)
    df.loc[df.index[0], "시간당강수량"] = L.iloc[0]
    df["시간당강수량"] = df["시간당강수량"].round(1)          # 원자료 강수량이 0.1mm 단위

    # 9. 타깃
    df["최대15분"] = df[P].max(axis=1).where(df["시간단위_학습사용"] == 1)

    # 10. 래그용 보정값: 전력결측 행의 빈 칸을 과거 4주 같은 요일·시각의 같은 칸 평균
    #     (소수 첫째 자리 반올림)으로 채운 뒤 4칸 최댓값. 남아 있는 칸은 그대로 사용.
    ts = pd.to_datetime(df["날짜"].astype(str), format="%Y%m%d") + pd.to_timedelta(df["시간"], unit="h")
    cells = pd.DataFrame(df[P].values, index=ts, columns=P)
    lag = df["최대15분"].copy()
    for i in df.index[df["전력결측"] == 1]:
        t = ts[i]
        row = cells.loc[t].copy()
        past = cells.reindex([t - pd.Timedelta(days=7 * k) for k in range(1, 5)])
        for c in P:
            if pd.isna(row[c]):
                m = past[c].mean()
                row[c] = np.floor(m * 10 + 0.5) / 10      # 반올림(half-up)
        lag[i] = row.max()
    df["최대15분_래그용"] = lag
    # 엑셀 저장 정밀도(유효숫자 15자리)로 맞춤 — 부동소수 끝자리 차이가 LightGBM 분할을 바꾸지 않도록
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: v if pd.isna(v) else float(f"{v:.15g}"))
    cols = list(raw.columns) + ["시간당강수량", "최대15분", "최대15분_래그용", "순서훼손", "전력결측", "시간단위_학습사용"]
    return df[cols]


def meta_tables(df):
    desc = pd.DataFrame([
        ["날짜", "원본 유지", "달력 변수"],
        ["시간", "7/13·7/15의 깨진 값(70~188)을 행 순서대로 0~23으로 복원", "사용"],
        ["15분·30분·45분·60분", "계측 중단·재개 직후 이상 77칸, 순서훼손 192칸을 빈칸 처리", "타깃 원천"],
        ["평균", "4칸이 모두 있을 때만 평균 재계산, 아니면 빈칸", "미사용 (타깃 파생)"],
        ["생산량", "7/13·7/15는 순서훼손으로 원본 0이 신뢰 불가 → 빈칸", "사용 (핵심 입력)"],
        ["기온·습도", "원본 유지", "사용"],
        ["풍속", "결측 3칸(6/1 01·02시, 7/4 20시) 선형보간", "사용"],
        ["강수량", "원본 형식(일 누적) 유지. 1/24 00시 결측을 6.3으로 복원(전일 23시 누적값)", "미사용 → 시간당강수량 사용"],
        ["전기요금(계절)", "원본 유지 (월 고정 단가)", "최적화 계수"],
        ["day·d·m", "원본 유지", "달력 변수"],
        ["공장인원", "전력 결측 행은 빈칸 (생산량 ÷ 전력 4칸 합으로 계산된 값이므로)", "미사용 (정답 누수)"],
        ["인건비", "수정된 시간 기준 재계산: 09~17시 1.0, 그 외 1.5", "최적화 계수"],
        ["[추가] 시간당강수량", "누적값 차분 L(n)−L(n−1). 음수(누적 리셋)이면 L(n) 자체를 시간당 값으로 사용", "사용"],
        ["[추가] 최대15분", "4칸 중 최댓값 = 예측 타깃. 4칸 중 하나라도 빈칸이면 빈칸", "타깃"],
        ["[추가] 최대15분_래그용", "정상 행은 최대15분과 동일. 결측 행은 과거 4주 동일 요일·시각 평균으로 보정한 값. 순서훼손 행은 빈칸", "래그 변수 생성 전용 (타깃으로 사용 금지)"],
        ["[추가] 순서훼손", "7/13·7/15 = 1", "필터"],
        ["[추가] 전력결측", "계측 중단·이상으로 전력 칸이 하나라도 빈 행 = 1 (8/28 17시~8/29 11시, 9/8 12시)", "필터"],
        ["[추가] 시간단위_학습사용", "전력 4칸이 모두 있는 행 = 1. 시간 단위 학습·평가는 이 값이 1인 행만 사용", "필터"],
    ], columns=["변수", "처리 내용", "모델 사용"])
    summ = pd.DataFrame([
        ["전체 행", len(df)],
        ["시간단위 학습 사용 행", int(df["시간단위_학습사용"].sum())],
        ["순서훼손 행", int(df["순서훼손"].sum())],
        ["전력결측 행", int(df["전력결측"].sum())],
        ["빈 전력 칸 (15~60분)", int(df[P].isna().sum().sum())],
        ["풍속 빈칸", int(df["풍속"].isna().sum())],
        ["강수량 빈칸", int(df["강수량"].isna().sum())],
        ["래그용 빈칸 (순서훼손 48 예상)", int(df["최대15분_래그용"].isna().sum())],
    ], columns=["항목", "값"])
    return desc, summ


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "../data/okm_augumented_2021.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else "okm_clean_2021.xlsx"
    raw = pd.read_csv(src, encoding="utf-8-sig")
    df = preprocess(raw)
    desc, summ = meta_tables(df)
    with pd.ExcelWriter(dst) as w:
        df.to_excel(w, sheet_name="데이터", index=False)
        desc.to_excel(w, sheet_name="변수설명", index=False)
        summ.to_excel(w, sheet_name="요약", index=False)
    print(summ.to_string(index=False))
    print("saved:", dst)

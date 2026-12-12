# -*- coding: utf-8 -*-
"""
backtest_v2.py — 팀 공용 채점기 (최종 합의안 v2.0 반영)
======================================================
★ 이 파일은 절대 수정하지 않는다. 피처 실험은 전부 이 파일의 함수로 채점한다. ★

폴더 구성 (같은 폴더에):
    backtest_v2.py
    okm_clean_2021.xlsx      (시트 '데이터')
    my_features.py               (각자 만드는 파일: add_candidates(df) 함수 하나)

실행:
    python backtest_v2.py                  # 기준 세트(A·B) 선택 주 점수 출력 → 설치 확인용
    python backtest_v2.py --check          # 내 후보 피처 누수 검사 + 1개씩 추가 비교 (my_features.py 필요)

합의 요약
  - 타깃: 최대15분 (한 시간 안 15분 값 4개 중 최댓값, kW)
  - 시점 A: 전날 23:00 발행 → 다음 날 0~23시 예측. 전날 23시 행(23:00~24:00) 이후 전력은 사용 불가
  - 시점 B: 매 정각 T 발행 → T~T+1 예측. T 이전에 끝난 행의 전력은 지연 없이 사용 가능(가정)
  - A·B 모두 직접값 예측 (변화량 아님)
  - 가정: 생산량 = 전날 확정 계획 / 기상은 실측으로 예보 대체 / 계측 지연 없음
  - 학습: 매주 월요일, 그 전까지 쌓인 전체 데이터(복사본 날 제외)로 재학습
  - 주차: 선택용 7/5~8/29 (8주) / 최종 확인 8/30~9/14 (2주, 피처 동결 후 1회만)
  - 지표: MAE(주) / 피크MAE(실제 180kW 이상) / 과소예측피크(180 이상에서 max(실제-예측,0) 평균)
          / 극단MAE(185 이상) / RMSE
  - 채택: 1개 추가 시 3시드 평균 MAE 0.2 이상 개선 AND 피크MAE 악화 0.5 이하
          빼기: 빼도 MAE·피크MAE 둘 다 안 나빠지면 제거
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor
    from joblib import Parallel, delayed
except ImportError as e:
    sys.exit(f"[오류] 라이브러리 없음: {e}\n → pip install --only-binary=:all: numpy pandas lightgbm scikit-learn openpyxl joblib")

# ------------------------------------------------------------------
# 고정 설정 (팀 합의 없이 바꾸지 말 것)
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
IN_XLSX = ROOT / "okm_clean_2021.xlsx"
TARGET = "최대15분"
SEL_START, SEL_END = "2021-07-05", "2021-08-30"      # 선택 주: [7/5, 8/30)  = 8주
FINAL_START, DATA_END = "2021-08-30", "2021-09-14"   # 최종 주: [8/30, 9/14] = 2주 (마지막 주 9일)
PEAK_TH, EXT_TH = 180.0, 185.0
SEEDS = [42, 7, 2024]            # 고르기용
CONFIRM_SEEDS = [1, 123, 999]    # 확인용 (고를 때 쓰지 말 것)
ADD_MAE_GAIN, ADD_PEAK_TOL = 0.20, 0.50
STATE_LAG_DAYS = 5

# 입력으로 절대 쓰면 안 되는 컬럼 (정답 그 자체이거나 정답에서 계산된 값)
BANNED = ["15분", "30분", "45분", "60분", "평균", "최대15분", "최대15분_래그용",
          "공장인원", "순서훼손", "전력결측", "시간단위_학습사용", "날짜", "date", "ts"]

LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=1, verbose=-1)
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=3, n_jobs=1)


# ------------------------------------------------------------------
# 1. 데이터
# ------------------------------------------------------------------
def load_data(path=IN_XLSX):
    if not Path(path).exists():
        sys.exit(f"[오류] {Path(path).name} 없음 → backtest_v2.py와 같은 폴더에 넣으세요.")
    df = pd.read_excel(path, sheet_name="데이터")
    df["date"] = pd.to_datetime(df["날짜"].astype(int).astype(str), format="%Y%m%d")
    df = df.sort_values(["date", "시간"]).reset_index(drop=True)
    df["ts"] = df["date"] + pd.to_timedelta(df["시간"], unit="h")
    return df


def find_copy_days(df):
    """하루 96칸 전력이 다른 날과 완전히 같은 날 = 복사본 (가장 이른 날만 원본). 학습에서 제외."""
    q = ["15분", "30분", "45분", "60분"]
    groups = {}
    for day, g in df.groupby("date"):
        if len(g) == 24 and g[q].notna().all().all():
            groups.setdefault(tuple(g[q].values.flatten()), []).append(day)
    return {d for days in groups.values() if len(days) > 1 for d in sorted(days)[1:]}


def add_day_info(df):
    """계획가동상태: 1=가동(계획>0), 0=비가동(하루 내내 0), NaN=미상(하루 내내 결측, 7/13·7/15)"""
    day = df.groupby("date").agg(일계획합=("생산량", lambda s: s.sum(min_count=1)),
                                 일최고기온=("기온", "max"))
    day["계획가동상태"] = np.where(day["일계획합"].isna(), np.nan, (day["일계획합"] > 0).astype(float))
    gap, prev = [], None
    for d, r in day.iterrows():
        gap.append((d - prev).days if prev is not None else 1)
        if r["계획가동상태"] == 1:
            prev = d
    day["직전가동간격"] = gap
    return df.merge(day, left_on="date", right_index=True, how="left")


def add_state_lag(df):
    """가동상태래그: 대상일과 같은 계획가동상태였던 과거 최근 5일의 같은 시각 전력 평균.
    A 발행(전날 23:00) 기준으로 안전하게: 23시 칸은 전날(d-1)을 비교일에서 뺌 (전날 23~24시는 아직 모름).
    미상 날은 비교일로 쓰지 않고, 미상 날 자체의 래그는 NaN."""
    piv = df.pivot_table(index="date", columns="시간", values="최대15분_래그용")
    state = df.groupby("date")["계획가동상태"].first()
    days = list(piv.index)
    rows = []
    for i, d in enumerate(days):
        if pd.isna(state[d]):
            rows.append(pd.Series(np.nan, index=piv.columns, name=d)); continue
        pool = [p for p in days[:i] if state[p] == state[d] and piv.loc[p].notna().all()]
        v = piv.loc[pool[-STATE_LAG_DAYS:]].mean() if pool else pd.Series(np.nan, index=piv.columns)
        pool23 = [p for p in pool if p != d - pd.Timedelta(days=1)]
        v[23] = piv.loc[pool23[-STATE_LAG_DAYS:], 23].mean() if pool23 else np.nan
        rows.append(v.rename(d))
    lag = pd.DataFrame(rows)
    lag.columns = [int(c) for c in lag.columns]
    lag = lag.rename_axis("date").reset_index().melt(id_vars="date", var_name="시간", value_name="가동상태래그")
    lag["시간"] = lag["시간"].astype(int)
    return df.merge(lag, on=["date", "시간"], how="left")


def add_base_features(df):
    df = df.copy()
    df["요일"] = df["date"].dt.dayofweek
    df["월"] = df["date"].dt.month
    df["계획_전1h"] = df["생산량"].shift(1)
    df["계획_후1h"] = df["생산량"].shift(-1)
    df.loc[df["시간"] == 23, "계획_후1h"] = np.nan          # 다음 날 0시 계획 = A 발행 시점에 모름
    df = add_state_lag(df)
    df["전력_1h전"] = df["최대15분_래그용"].shift(1)        # B 전용
    df["전력_2h전"] = df["최대15분_래그용"].shift(2)        # B 전용
    return df


FEAT_A = ["시간", "요일", "월", "생산량", "계획_전1h", "계획_후1h", "일계획합", "계획가동상태",
          "기온", "일최고기온", "습도", "풍속", "시간당강수량", "가동상태래그"]
FEAT_B = FEAT_A + ["전력_1h전", "전력_2h전"]
B_ONLY = ["전력_1h전", "전력_2h전"]


def prepare(add_candidates=None, path=IN_XLSX):
    """전체 전처리 → (전체 df, 사용 가능 행 usable, 복사본 날짜 집합).
    add_candidates(df) -> df : 새 피처 컬럼을 추가해 돌려주는 함수 (전체 행 기준으로 계산할 것)"""
    df = load_data(path)
    copy_days = find_copy_days(df)
    df = add_base_features(add_day_info(df))
    if add_candidates is not None:
        n0 = set(df.columns)
        df = add_candidates(df.copy())
        bad = [c for c in set(df.columns) - n0 if c in BANNED]
        if bad:
            sys.exit(f"[오류] 금지 컬럼 이름 사용: {bad}")
    usable = df[df["시간단위_학습사용"] == 1].copy()
    return df, usable, copy_days


# ------------------------------------------------------------------
# 2. 모델 · 롤링 백테스트
# ------------------------------------------------------------------
def fit_predict(model, tr, te, feats, seed):
    bad = [f for f in feats if f in BANNED]
    if bad:
        raise ValueError(f"금지 피처 사용: {bad}")
    X, y = tr[feats], tr[TARGET]
    if model == "LightGBM":
        m = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS).fit(X, y)
        return m.predict(te[feats])
    if model == "RandomForest":
        m = RandomForestRegressor(random_state=seed, **RF_PARAMS).fit(X.fillna(-1), y)
        return m.predict(te[feats].fillna(-1))
    raise ValueError(model)


def weeks(period="select"):
    end = pd.Timestamp(DATA_END) + pd.Timedelta(days=1)
    if period == "select":
        st = pd.date_range(SEL_START, pd.Timestamp(SEL_END) - pd.Timedelta(days=1), freq="W-MON")
        return [(s, s + pd.Timedelta(days=7)) for s in st]
    if period == "final":
        return [(pd.Timestamp("2021-08-30"), pd.Timestamp("2021-09-06")), (pd.Timestamp("2021-09-06"), end)]
    raise ValueError(period)


def rolling(usable, copy_days, feats, horizon, model="LightGBM", seed=42, period="select"):
    if horizon == "A" and any(f in B_ONLY for f in feats):
        raise ValueError("시점 A에 B 전용 피처(전력_1h전/2h전) 사용 금지")
    out = []
    for ws, we in weeks(period):
        tr = usable[(usable["ts"] < ws) & (~usable["date"].isin(copy_days))]
        te = usable[(usable["ts"] >= ws) & (usable["ts"] < we)].copy()
        if te.empty:
            continue
        te["pred"] = fit_predict(model, tr, te, feats, seed)
        te["주시작"] = ws.date()
        out.append(te)
    return pd.concat(out)


def metrics(g):
    e = g[TARGET] - g["pred"]
    pk, ex = g[TARGET] >= PEAK_TH, g[TARGET] >= EXT_TH
    return pd.Series({"MAE": e.abs().mean(), "피크MAE": e[pk].abs().mean(),
                      "과소예측피크": e[pk].clip(lower=0).mean(), "극단MAE": e[ex].abs().mean(),
                      "RMSE": np.sqrt((e ** 2).mean()), "시간수": len(g), "피크시간수": int(pk.sum())})


def _one(usable, copy_days, feats, horizon, model, seed, period):
    return metrics(rolling(usable, copy_days, feats, horizon, model, seed, period))


def evaluate(usable, copy_days, sets, horizon, model="LightGBM", seeds=None, period="select", n_jobs=-1):
    """sets = {이름: 피처리스트} → 시드 평균 점수표 (이름별 한 행)"""
    if period == "final":
        raise RuntimeError("최종 채점은 final_score()만 사용 (피처 동결 후 1회)")
    seeds = seeds or SEEDS
    jobs = [(n, f, s) for n, f in sets.items() for s in seeds]
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(usable, copy_days, f, horizon, model, s, period) for _, f, s in jobs)
    df = pd.DataFrame([r.rename(n) for (n, _, _), r in zip(jobs, res)])
    return df.groupby(level=0).mean()


def compare_add(usable, copy_days, base, cands, horizon, model="LightGBM", seeds=None):
    """기준 세트에 후보를 1개씩 추가해 비교 → 판정표"""
    sets = {"기준": base, **{f"+{c}": base + [c] for c in cands if c not in base}}
    E = evaluate(usable, copy_days, sets, horizon, model, seeds)
    b = E.loc["기준"]
    E["MAE변화"] = E["MAE"] - b["MAE"]
    E["피크MAE변화"] = E["피크MAE"] - b["피크MAE"]
    E["판정"] = np.where((E["MAE변화"] <= -ADD_MAE_GAIN) & (E["피크MAE변화"] <= ADD_PEAK_TOL), "채택후보", "탈락")
    E.loc["기준", "판정"] = "-"
    return E.sort_values("MAE변화")


def compare_drop(usable, copy_days, full, horizon, model="LightGBM", seeds=None):
    """전체 세트에서 1개씩 빼서 비교 → 빼도 MAE·피크MAE 둘 다 안 나빠지면 '제거후보'"""
    sets = {"전체": full, **{f"-{c}": [x for x in full if x != c] for c in full}}
    E = evaluate(usable, copy_days, sets, horizon, model, seeds)
    b = E.loc["전체"]
    E["MAE변화"] = E["MAE"] - b["MAE"]
    E["피크MAE변화"] = E["피크MAE"] - b["피크MAE"]
    E["판정"] = np.where((E["MAE변화"] <= 0) & (E["피크MAE변화"] <= 0), "제거후보", "유지")
    E.loc["전체", "판정"] = "-"
    return E.sort_values("MAE변화")


def final_score(usable, copy_days, feats_a, feats_b, frozen=False, out_dir=None):
    """★ 피처 동결 후 딱 1번만. 최종 2주(8/30~9/14) 채점 + 예측결과 저장 ★"""
    if not frozen:
        raise RuntimeError("피처를 단톡에 동결 공지한 뒤 frozen=True로 1회만 실행")
    out_dir = Path(out_dir or ROOT / "final_results"); out_dir.mkdir(exist_ok=True)
    rows, preds = [], []
    for h, feats in [("A", feats_a), ("B", feats_b)]:
        for model in ["LightGBM", "RandomForest"]:
            g = rolling(usable, copy_days, feats, h, model, seed=42, period="final")
            rows.append(metrics(g).rename(f"{h}_{model}"))
            g = g[["ts", "시간", TARGET, "pred"]].assign(시점=h, 모델=model)
            preds.append(g)
    S = pd.DataFrame(rows).round(3)
    S.to_csv(out_dir / "final_perf.csv", encoding="utf-8-sig")
    pd.concat(preds).to_csv(out_dir / "test_pred.csv", index=False, encoding="utf-8-sig")
    return S


# ------------------------------------------------------------------
# 3. 누수 자동 검사
# ------------------------------------------------------------------
POWER_COLS = ["15분", "30분", "45분", "60분", "평균", "최대15분", "최대15분_래그용"]


def leak_test(add_candidates, cols, horizon, n=6, path=IN_XLSX, seed=0):
    """발행 시각 이후의 전력을 엉터리 값으로 바꿔도 피처 값이 그대로인지 확인.
    A: 대상일 d의 전날 23:00 이후 전력 오염 → d의 피처가 바뀌면 누수
    B: 대상 시각 T 이후 전력 오염 → T 행의 피처가 바뀌면 누수
    (생산량·기상은 합의상 사용 가능 → 검사 안 함)"""
    raw = load_data(path)
    def feats(d):
        return add_candidates(add_base_features(add_day_info(d)))
    clean = feats(raw.copy())
    rng = np.random.default_rng(seed)
    days = pd.Series(sorted(raw["date"].unique()))
    days = days[(days >= "2021-03-01") & (days <= "2021-09-10")]
    leaks = {}
    for d in rng.choice(days.values, n, replace=False):
        d = pd.Timestamp(d)
        if horizon == "A":
            cut, rows = d - pd.Timedelta(hours=1), clean["date"] == d
        else:
            hh = int(rng.integers(1, 24)); cut = d + pd.Timedelta(hours=hh)
            rows = clean["ts"] == cut
        dirty = raw.copy()
        m = dirty["ts"] >= cut
        for c in POWER_COLS:
            dirty.loc[m, c] = dirty.loc[m, c] * 3 + 777
        f2 = feats(dirty)
        for c in cols:
            a, b = clean.loc[rows, c].values, f2.loc[rows, c].values
            same = np.allclose(np.nan_to_num(a.astype(float), nan=-9e9), np.nan_to_num(b.astype(float), nan=-9e9))
            if not same:
                leaks.setdefault(c, []).append(str(d.date()))
    return leaks          # {} 이면 통과


# ------------------------------------------------------------------
# 4. 실행
# ------------------------------------------------------------------
def main():
    t0 = time.time()
    pd.set_option("display.width", 220, "display.max_columns", 20)
    if "--check" in sys.argv:
        sys.path.insert(0, str(ROOT))
        from my_features import add_candidates, CANDS_A, CANDS_B
        for h, cands in [("A", CANDS_A), ("B", CANDS_B)]:
            lk = leak_test(add_candidates, cands, h)
            print(f"\n[시점 {h}] 누수 검사: {'통과' if not lk else lk}")
            ok = [c for c in cands if c not in lk]
            _, usable, cd = prepare(add_candidates)
            base = FEAT_A if h == "A" else FEAT_B
            R = compare_add(usable, cd, base, ok, h)
            print(R.round(3).to_string())
            R.round(3).to_csv(ROOT / f"add_compare_{h}.csv", encoding="utf-8-sig")
    else:
        _, usable, cd = prepare()
        for h, base in [("A", FEAT_A), ("B", FEAT_B)]:
            E = evaluate(usable, cd, {"기준": base}, h)
            print(f"[시점 {h}] 기준 세트 {len(base)}개 (선택 주, 시드 {SEEDS} 평균)")
            print(E.round(3).to_string())
    print(f"\n소요 {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()

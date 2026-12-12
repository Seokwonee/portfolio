"""실제 제출 파일 생성기 (fx.py의 피처·모델을 그대로 쓰고, 학습 전체 → 평가구간 2025-06-01 01:00 ~ 2026-06-01 00:00 예측)

    python fx_submit.py base+spatial+time+vars+hspatial+htime+xspatial --out sub_fx_best

출력 (--out 폴더): composition.csv, forecast.csv, fx_submit_meta.json
- fx_submit_meta.json 의 checks_passed 가 true 여야 제출 가능 (형식·누수·이상치 점검을 디스크에서 다시 읽어 수행)
- 이 스크립트는 제출하지 않음. 제출은 팀장만.

fx.py 와 같은 점:  피처 묶음, LightGBM 하이퍼파라미터(트리 100, lr 0.06, leaves 127 ...), 17시 예보만 사용, 시드 3개 평균
fx.py 와 다른 점:  (1) 검증 1년을 떼지 않고 학습 발전량 전체(~2025-06-01 00:00)로 학습
                  (2) 예보에 test/ 예보를 이어 붙여 평가구간 피처를 만듦  (3) 대상 253개소 전부, 배정은 sites.csv의 current_group (A→G1, B→G2)
규칙: 쓰는 정보는 예보(전일 10·17시 발행)와 학습 구간 발전량뿐. 실측 날씨(observed_*)는 읽지 않음.
"""
import argparse, datetime, hashlib, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fx                                                     # noqa: E402  (모듈 로드 시 train 예보를 읽음)
from fx import B, DATA, H                                     # noqa: E402

MIN_GROUP_KW = 20000.0
SITE_COLS = ["site_id", "current_group", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]


def add_test_forecasts():
    """fx.R17 / fx.R10 에 평가구간 예보(test/)를 이어 붙임. 학습·평가 예보가 겹치면 중단"""
    for p, cols in (("wa", fx.ALLA), ("wb", fx.ALLB)):
        te = pd.read_parquet(f"{DATA}/test/forecast_{p}.parquet", columns=[f"{p}_station", "round", "ts"] + cols)
        te["ts"] = pd.to_datetime(te.ts)
        for c in cols: te[c] = te[c].astype("float32")
        for rnd, tgt in ((17, fx.R17), (10, fx.R10)):
            part = te[te["round"] == rnd].drop(columns="round")
            tr = tgt[p]
            assert tr.ts.max() < part.ts.min(), f"{p} r{rnd}: 학습·평가 예보 시각이 겹침"
            tgt[p] = pd.concat([tr, part], ignore_index=True)
            assert not tgt[p].duplicated([f"{p}_station", "ts"]).any(), f"{p} r{rnd}: (관측소, ts) 중복"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_checks(out, sites, smp, t, F, d, train_gen_end, extra_info):
    """디스크의 파일을 다시 읽어 점검. 반환: (checks dict, details dict)"""
    comp = pd.read_csv(f"{out}/composition.csv"); fc = pd.read_csv(f"{out}/forecast.csv")
    smp_ts = pd.to_datetime(smp.ts)
    ck, dt = {}, {}
    # ---- 형식 (README '제출하는 파일' / 채점기 무효 조건)
    ck["composition_columns"] = list(comp.columns) == ["site_id", "group"]
    ck["composition_253_sites_no_dup"] = len(comp) == len(sites) == 253 and not comp.site_id.duplicated().any() \
        and set(comp.site_id) == set(sites.site_id)
    ck["composition_groups_G1_G2"] = set(comp.group) <= {"G1", "G2"} and comp.group.nunique() == 2
    cap = comp.merge(sites[["site_id", "capacity_kw"]], on="site_id").groupby("group").capacity_kw.sum()
    dt["group_capacity_kw"] = {g: round(float(v), 3) for g, v in cap.items()}
    ck["group_capacity_ge_20000kW"] = bool(all(cap.get(g, 0) >= MIN_GROUP_KW for g in ("G1", "G2")))
    ck["forecast_columns"] = list(fc.columns) == ["group", "ts", "forecast_kwh"]
    ck["forecast_rows_17520"] = len(fc) == 2 * len(smp) == 17520
    ck["ts_has_tz_+09:00"] = bool(fc.ts.astype(str).str.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\+09:00").all())
    fts = pd.to_datetime(fc.ts)
    ck["no_duplicate_group_ts"] = not fc.duplicated(["group", "ts"]).any()
    want = pd.MultiIndex.from_product([["G1", "G2"], smp_ts])
    got = pd.MultiIndex.from_frame(pd.DataFrame({"g": fc.group, "t": fts}))
    ck["covers_all_smp_timestamps"] = len(want.difference(got)) == 0 and len(got.difference(want)) == 0
    v = fc.forecast_kwh.to_numpy()
    ck["forecast_finite_nonneg"] = bool(np.isfinite(v).all() and (v >= 0).all())
    # ---- 누수·시간축
    ck["train_ends_before_eval_start"] = bool(train_gen_end < smp_ts.min())
    ck["eval_window_matches_smp"] = str(smp.ts.iloc[0]).startswith("2025-06-01 01:00") and str(smp.ts.iloc[-1]).startswith("2026-06-01 00:00")
    # ---- 야간 0 (집합 단위 태양 고도 기반)
    fcs = fx.group_sum(t, comp.set_index("site_id").group, np.zeros(len(t)))[["group", "ts", "cs"]]
    fcs["ts"] = fx.kst(fcs.ts).dt.strftime("%Y-%m-%d %H:%M:%S+09:00")
    j = fc.merge(fcs, on=["group", "ts"], how="left")
    ck["night_hours_are_zero"] = bool((j.loc[j.cs == 0, "forecast_kwh"] == 0).all()) and bool(j.cs.notna().all())
    # ---- 이상치: 설비이용률 (연간) 범위, 지난 학습 1년 실적과 비교
    tot = float(v.sum()); capsum = float(sites.capacity_kw.sum())
    cf = tot / (capsum * 8760)
    dt["pred_annual_capacity_factor"] = round(cf, 4)
    ck["annual_cf_in_[0.08,0.25]"] = 0.08 <= cf <= 0.25
    dt.update(extra_info)
    ck["last_year_ratio_in_[0.75,1.25]"] = 0.75 <= extra_info["pred_vs_last_train_year_actual_ratio"] <= 1.25
    # ---- 피처 정합: 평가구간 피처의 결측 비율이 학습 때보다 크게 늘지 않았는가 (예보 이어붙임·관측소 대응 오류 탐지)
    day_t = t[t.elev > 0]
    nan_tr = d[F].isna().mean(); nan_te = day_t[F].isna().mean()
    bad = (nan_te - nan_tr)[(nan_te - nan_tr) > 0.02]
    dt["feature_nan_share_test_max"] = round(float(nan_te.max()), 4)
    dt["features_with_nan_increase_gt_2pct"] = {k: round(float(x), 4) for k, x in bad.items()}
    ck["feature_nan_not_worse_than_train"] = len(bad) == 0
    return ck, dt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("--out", required=True)
    ap.add_argument("--trees", type=int, default=100); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--obj", default="regression", help="LightGBM objective (기본 L2). l1 도 가능")
    ap.add_argument("--capw", action="store_true")
    a = ap.parse_args(); fx.OBJ = a.obj; fx.CAPW = a.capw
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out); os.makedirs(out, exist_ok=True)
    sets = [s for s in a.spec.split("+") if s != "base"]

    sites = pd.read_csv(f"{DATA}/sites.csv"); S = sites[SITE_COLS]
    smp = pd.read_csv(f"{DATA}/smp.csv")
    idx = pd.DatetimeIndex(pd.to_datetime(smp.ts)).tz_convert("Asia/Seoul")
    fx.log(f"대상 {len(S)}개소, 평가 시각 {len(idx):,}h ({idx[0]} ~ {idx[-1]})")

    gen = pd.read_parquet(f"{DATA}/train/generation.parquet"); gen["ts"] = pd.to_datetime(gen.ts)
    train_end = gen.ts.max(); assert train_end < idx[0], "학습 발전량이 평가 시작 이후까지 있음"
    add_test_forecasts()
    d, extra = fx.build(gen, S, None, sets); d = d[d.elev > 0]
    F = B.FEATS + extra
    fx.log(f"학습 {len(d):,}행 ({gen.ts.min():%Y-%m-%d} ~ {train_end:%Y-%m-%d %H:%M}), 피처 {len(F)}개")
    t, _ = fx.build(None, S, idx, sets)
    X, y = d[F], (d.energy / d.cap).clip(0, 1.2)

    preds = []
    for sd in range(a.seeds):
        m = fx.fit_lgb(X, y, a.trees, a.seed0 + sd)
        preds.append(np.where(t.elev.to_numpy() > 0, m.predict(t[F].astype("float32")), 0.0)); fx.log(f"시드 {a.seed0 + sd} 완료")
    t["kwh"] = np.clip(np.mean(preds, 0), 0, None) * t.cap.to_numpy()

    grp = sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"})
    f = fx.group_sum(t, grp, t.kwh.to_numpy())[["group", "ts", "pred"]].rename(columns={"pred": "forecast_kwh"})
    f["ts"] = fx.kst(f.ts).dt.strftime("%Y-%m-%d %H:%M:%S+09:00"); f["forecast_kwh"] = f.forecast_kwh.round(3)
    f = f.sort_values(["group", "ts"])
    f.to_csv(f"{out}/forecast.csv", index=False); grp.rename("group").reset_index().to_csv(f"{out}/composition.csv", index=False)

    # 지난 학습 1년 실적과 비교: 그 1년 데이터가 거의 빠짐없는 발전소만 (같은 발전소의 평가구간 예측 합 vs 학습 마지막 1년 실적 합)
    last = gen[gen.ts > train_end - pd.DateOffset(years=1)]
    cnt = last.groupby("site_id").ts.nunique(); full = cnt[cnt >= 8700].index
    act = last[last.site_id.isin(full)].energy.sum(); prd = t[t.site_id.isin(full)].kwh.sum()
    extra_info = {"last_train_year_full_sites": int(len(full)), "pred_vs_last_train_year_actual_ratio": round(float(prd / act), 4)}

    ck, dt = run_checks(out, sites, smp, t, F, d, train_end, extra_info)
    ok = all(ck.values())
    meta = dict(created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                command="python fx_submit.py " + " ".join(sys.argv[1:]), spec=a.spec, objective=a.obj, trees=a.trees,
                seeds=[a.seed0 + i for i in range(a.seeds)], rounds_used=[17], n_features=len(F),
                train=dict(rows=int(len(d)), gen_start=str(gen.ts.min()), gen_end=str(train_end), sites=int(d.site_id.nunique())),
                eval_window=dict(start=str(idx[0]), end=str(idx[-1]), hours=len(idx)),
                group_rule="sites.csv current_group (A->G1, B->G2); 배정 최적화 안 함",
                data_used="train/generation.parquet(타깃), train+test forecast_wa/wb(예보), sites.csv, smp.csv(시간축)만. observed_* 미사용",
                checks=ck, checks_passed=bool(ok), details=dt,
                files={n: dict(sha256=sha(f"{out}/{n}"), bytes=os.path.getsize(f"{out}/{n}")) for n in ("composition.csv", "forecast.csv")},
                note="제출하지 않음. 검증 점수(13.9~14.5 / 2년차 15.6~15.9)는 검증용이며 리더보드와 직접 비교 불가")
    json.dump(meta, open(f"{out}/fx_submit_meta.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(dict(checks=ck, checks_passed=ok, details=dt), ensure_ascii=False, indent=2))
    if not ok: sys.exit(1)


if __name__ == "__main__":
    main()

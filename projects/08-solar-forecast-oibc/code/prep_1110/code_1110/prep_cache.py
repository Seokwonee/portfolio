"""실험 캐시 생성 (한 번만). fx.py 의 피처를 그대로 만들어 parquet 로 저장.

    python prep_cache.py train     # 학습 발전량 전체(~2025-06-01) 행 + 모든 피처 묶음  → cache/train_all.parquet
    python prep_cache.py val       # 검증 1년차(val)·2년차(val2023) 대상 행(낮 시간만)  → cache/val_y1.parquet, cache/val_y2.parquet
    python prep_cache.py test      # 평가구간(2025-06~2026-05) 253개소 행(낮 시간만)   → cache/test.parquet

- 피처는 모두 예보(17시 발행)에서 계산. 발전 실적은 타깃 열(energy)로만 저장
- 연도별 학습셋은 exp.py 에서 train_all 을 ts < 검증 시작 으로 잘라 씀 (예보 피처는 행 단위라 자르는 것과 같음)
"""
import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fx  # noqa: E402
import common_ext  # noqa: E402  (11/10, 공지 §7 기준: 모든 발전소 같은 값만)

SETS = ["spatial", "time", "vars", "hspatial", "htime", "xspatial", "cal"]
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
S_COLS = ["site_id", "current_group", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]
KEEP = ["site_id", "ts", "energy", "cap", "cosz", "elev", "hour"]


GFS_COLS = ["gfs_dswrf", "gfs_tcdc", "gfs_dswrf_daymean"]


def load_gfs():
    """(Claude 추가) 환경변수 OIBC_GFS 에 gfs_features.parquet 경로를 주면 GFS 열을 시각(ts)으로 붙인다(모든 발전소 같은 값).
    같은 폴더의 gfs_features_report.json 이 확정(accepted) 상태이고 sha256 이 파일과 같아야 쓴다(우리 검증기와 같은 조건)."""
    p = os.environ.get("OIBC_GFS")
    if not p:
        return None
    import hashlib
    rp = os.path.splitext(p)[0] + "_report.json"
    rep = json.load(open(rp, encoding="utf-8"))
    if rep.get("accepted") is not True and rep.get("validation_status") != "passed":
        sys.exit("GFS 보고서가 확정 상태가 아님")
    if rep.get("output_sha256") != hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]:
        sys.exit("GFS 특징 파일과 보고서 sha256 불일치")
    g = pd.read_parquet(p, columns=["ts"] + GFS_COLS)
    g["ts"] = pd.to_datetime(g.ts).dt.tz_convert("Asia/Seoul")
    if g.ts.duplicated().any():
        sys.exit("GFS 표에 같은 시각이 둘 이상")
    for c in GFS_COLS:
        g[c] = g[c].astype("float32")
    fx.log(f"GFS 사용: {p} ({len(g):,}시각)")
    if os.environ.get("OIBC_GFS_X") == "1":
        g = gfs_extra(g)
        lk = gfs_extra_leak_check(g[["ts"] + GFS_COLS])
        if not lk["pass"] or not lk["self_test_detects_leak"]:
            sys.exit(f"GFS 파생 특징 누설 검사 실패: {lk}")
        fx.log(f"GFS 파생 특징 {GFSX_COLS} 추가, 누설 검사 통과({lk['day']})")
    return g


# (Claude 추가, 11/9) GFS 파생 특징. 우리 검증기 oibc_val/gfs.py gfs_derived 와 같은 정의(OIBC_GFS_X=1 일 때만)
GFSX_COLS = ["gfs_cs_ratio", "gfs_dswrf_lag1", "gfs_dswrf_lead1", "gfs_tcdc_lag1", "gfs_tcdc_lead1", "gfs_tcdc_daymean"]
BOX = {"lat_min": 34.5, "lat_max": 38.5, "lon_min": 126.0, "lon_max": 130.0}   # GFS 보고서의 영역


def _tday(idx):
    return (idx - pd.Timedelta("1h")).floor("D")       # 대상일: 01:00~다음날 00:00


def gfs_extra(g):
    """시각만의 함수(모든 발전소 같은 값).
    cs_ratio: gfs_dswrf / 청천 일사(Haurwitz, 영역 중심, 구간 중앙). 청천 < 20 W/m² 이면 NaN
    lag1/lead1: 1시간 전·후 값, 같은 대상일 안에서만(경계 넘으면 NaN) → 같은 실행의 값만 씀
    tcdc_daymean: 같은 대상일 9~16시 gfs_tcdc 평균(gfs_dswrf_daymean 과 같은 방식)"""
    f = g.copy(); idx = pd.DatetimeIndex(f.ts); td = _tday(idx)
    lat = np.full(len(idx), (BOX["lat_min"] + BOX["lat_max"]) / 2); lon = np.full(len(idx), (BOX["lon_min"] + BOX["lon_max"]) / 2)
    cz = np.clip(fx.B.solar(idx, lat, lon)[2].astype("f8"), 0, None)
    cs = np.where(cz > 0.01, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 0.01)), 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["gfs_cs_ratio"] = np.where(cs >= 20.0, f.gfs_dswrf.to_numpy("f8") / cs, np.nan)
    for col in ("gfs_dswrf", "gfs_tcdc"):
        s = pd.Series(f[col].to_numpy("f8"), index=idx)
        for name, off in (("lag1", -1), ("lead1", 1)):
            other = idx + pd.Timedelta(hours=off)
            f[f"{col}_{name}"] = np.where(_tday(other) == td, s.reindex(other).to_numpy(), np.nan)
    mid = pd.Series(f.gfs_tcdc.to_numpy("f8"), index=idx).where((idx.hour >= 9) & (idx.hour <= 16))
    f["gfs_tcdc_daymean"] = mid.groupby(td).transform("mean").to_numpy()
    for c in GFSX_COLS:
        f[c] = f[c].astype("float32")
    return f


def gfs_extra_leak_check(g):
    """가운데 대상일 다음 날부터의 원본을 바꿔도 그 이전 대상일의 파생 값이 그대로인지. 자가시험: 경계 없는 lead 는 검출돼야 함."""
    idx = pd.DatetimeIndex(g.ts); td = _tday(idx); day = td[len(td) // 2]
    a = gfs_extra(g); g2 = g.copy(); fut = np.asarray(td > day)
    for c in ("gfs_dswrf", "gfs_tcdc"):
        g2.loc[fut, c] = (g2.loc[fut, c].to_numpy("f8") * 0.5 + 7.0).astype("float32")
    b = gfs_extra(g2); past = ~fut
    changed = [c for c in GFSX_COLS if not np.allclose(a.loc[past, c].to_numpy("f8"), b.loc[past, c].to_numpy("f8"), equal_nan=True)]
    # 자가시험: 경계를 가리지 않고 "다음 행" 값을 쓰는 lead(표가 5~20시뿐이라 20시 다음 행 = 다음 대상일 5시)
    o = np.argsort(idx.asi8)
    s1 = np.empty(len(idx)); s1[o] = np.r_[g.gfs_dswrf.to_numpy("f8")[o][1:], np.nan]
    s2 = np.empty(len(idx)); s2[o] = np.r_[g2.gfs_dswrf.to_numpy("f8")[o][1:], np.nan]
    return {"day": str(day.date()), "changed_in_past": changed, "pass": not changed,
            "self_test_detects_leak": bool(not np.allclose(s1[past], s2[past], equal_nan=True))}


def build_all(gen, site_df, idx):
    d = fx.B.features(gen, site_df, fx.R17["wa"].assign(round=17)[["wa_station", "round", "ts"] + fx.B.WA_COLS],
                      fx.R17["wb"].assign(round=17)[["wb_station", "round", "ts"] + fx.B.WB_COLS], idx, 17)
    cols = {"base": list(fx.B.FEATS)}
    for s in SETS: cols[s] = fx.FEATURE_SETS[s](d)
    g = load_gfs()
    if g is not None:
        d["ts"] = pd.to_datetime(d.ts).dt.tz_convert("Asia/Seoul")
        d = d.merge(g, on="ts", how="left", validate="many_to_one")
        cols["gfs"] = list(GFS_COLS)
        if "gfs_cs_ratio" in g.columns:
            cols["gfsx"] = list(GFSX_COLS)
    d, ext_info = common_ext.attach(d, site_df, cols)       # 격자 구역·주성분·9구역·위경도(환경변수로 켬). 없으면 아무것도 안 함
    if ext_info: json.dump(ext_info, open(f"{CACHE}/ext_info.json", "w"), ensure_ascii=False, indent=1)
    feats = [c for v in cols.values() for c in v]
    keep = [c for c in KEEP if c in d.columns]
    d = d[d.elev > 0][list(dict.fromkeys(keep + feats))].reset_index(drop=True)
    for c in feats:
        if d[c].dtype != "float32" and c not in ("site_id",): d[c] = d[c].astype("float32")
    return d, cols


def main(what):
    sites = pd.read_csv(f"{fx.DATA}/sites.csv")[S_COLS]
    if what == "train":
        gen = pd.read_parquet(f"{fx.DATA}/train/generation.parquet"); gen["ts"] = pd.to_datetime(gen.ts)
        d, cols = build_all(gen, sites, None)
        d.to_parquet(f"{CACHE}/train_all.parquet"); json.dump(cols, open(f"{CACHE}/cols.json", "w"), ensure_ascii=False, indent=1)
        fx.log(f"train_all {d.shape}, ts {d.ts.min()} ~ {d.ts.max()}")
    elif what == "val":
        for tag, v in (("y1", "val"), ("y2", "val2023")):
            vd = os.path.join(fx.S0, v)
            vs = pd.read_csv(f"{vd}/val_sites.csv")[S_COLS]
            idx = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(f"{vd}/val_smp.csv").ts)).tz_convert("Asia/Seoul")
            d, _ = build_all(None, vs, idx)
            d.to_parquet(f"{CACHE}/val_{tag}.parquet"); fx.log(f"val_{tag} {d.shape}")
    elif what == "test":
        import fx_submit
        fx_submit.add_test_forecasts()
        smp = pd.read_csv(f"{fx.DATA}/smp.csv")
        idx = pd.DatetimeIndex(pd.to_datetime(smp.ts)).tz_convert("Asia/Seoul")
        d, _ = build_all(None, sites, idx)
        d.to_parquet(f"{CACHE}/test.parquet"); fx.log(f"test {d.shape}")


if __name__ == "__main__":
    main(sys.argv[1])

"""외부 기상을 '모든 발전소에 같은 값'으로만 붙이는 모듈 (대회 공지 11/4 FAQ §5~§7 기준).

허용되는 방식만 구현:
  1) 고정 구역 요약 (구역 경계는 상자만 보고 정함, 발전소 위치·용량은 안 봄)         → grid_zones / load_zone_file
  2) 격자 전체를 평가 이전 자료로만 맞춘 주성분 점수로 줄여 모든 발전소에 같게 넣기   → grid_pca
  3) 제공된 위경도를 입력 열로 같이 넣기 (모델이 스스로 관계 학습)                    → site_loc
금지(구현 안 함): 발전소 좌표로 격자·관측소·시도를 골라 발전소마다 다른 값 붙이기, 용량 가중 평균, 발전소가 있는 지역만 고르기.

환경변수 (prep_cache.py 가 읽음)
  OIBC_GRID           민서 gfs_grid_features.parquet 경로 (+ 같은 이름 _report.json)
  OIBC_ZONE           민서 9구역 요약 parquet 경로 (+ _report.json)       [선택]
  OIBC_ZONES          grid 에서 직접 만들 균등 구역 (기본 "3x3", 예 "3x3,4x4")
  OIBC_PCA            주성분 개수 (기본 6)
  OIBC_PCA_FIT_END    주성분을 맞추는 자료의 끝 (기본 2023-06-01, 가장 이른 검증 시작 이전)
  OIBC_SITELOC        1 이면 site_lat, site_lon 열 추가
"""
import hashlib, json, os, re, sys
import numpy as np, pandas as pd

BOX = {"lat_min": 34.5, "lat_max": 38.5, "lon_min": 126.0, "lon_max": 130.0}   # 보고서의 고정 상자 (발전소 위치와 무관해야 함: 민서에게 근거 확인 요청)
EVAL_START = pd.Timestamp("2025-06-01", tz="Asia/Seoul")
GRID_RE = re.compile(r"^g_(-?\d+)_(-?\d+)_(dswrf|tcdc)$")
FORBIDDEN_PREFIX = ("gg_", "ge_", "ec_")               # 발전소별 격자·GEFS·ECMWF 열 이름 (D2 계열)
FORBIDDEN_KEYS = ("gfsg", "gefs", "ecmwf")


def log(m): print(f"[common_ext] {m}", flush=True)


def to_kst(s):
    s = pd.to_datetime(s)
    return s.dt.tz_localize("Asia/Seoul") if s.dt.tz is None else s.dt.tz_convert("Asia/Seoul")


def tday(idx):
    return (pd.DatetimeIndex(idx) - pd.Timedelta("1h")).floor("D")      # 대상일: 01:00~다음날 00:00


def read_checked(path):
    """보고서가 확정 상태이고 sha256(앞 16자)이 파일과 같을 때만 읽는다 (prep_cache.load_gfs 와 같은 조건)."""
    rp = os.path.splitext(path)[0] + "_report.json"
    if not os.path.exists(rp): sys.exit(f"보고서 없음: {rp}")
    rep = json.load(open(rp, encoding="utf-8"))
    if rep.get("accepted") is not True and rep.get("validation_status") != "passed":
        sys.exit(f"보고서가 확정 상태가 아님: {rp}")
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    if rep.get("output_sha256") != sha: sys.exit(f"파일과 보고서 sha256 불일치: {path}")
    g = pd.read_parquet(path); g["ts"] = to_kst(g.ts)
    if g.ts.duplicated().any(): sys.exit(f"같은 시각이 둘 이상: {path}")
    return g.sort_values("ts").reset_index(drop=True), rep


# ------------------------------------------------------------------ 파생 (시각만의 함수 → 모든 발전소 같은 값)
def derive(f, cols, prefix=""):
    """cols 의 각 열에 대해 같은 대상일 안의 lag1/lead1(일사류만)·9~16시 평균(_dm). 경계를 넘는 값은 NaN."""
    f = f.copy(); idx = pd.DatetimeIndex(f.ts); td = tday(idx); new = []
    for c in cols:
        s = pd.Series(f[c].to_numpy("f8"), index=idx)
        if "dsw" in c:
            for nm, off in (("lag1", -1), ("lead1", 1)):
                other = idx + pd.Timedelta(hours=off)
                f[f"{c}_{nm}"] = np.where(tday(other) == td, s.reindex(other).to_numpy(), np.nan); new.append(f"{c}_{nm}")
        mid = s.where((idx.hour >= 9) & (idx.hour <= 16))
        f[f"{c}_dm"] = mid.groupby(td).transform("mean").to_numpy(); new.append(f"{c}_dm")
    for c in new: f[c] = f[c].astype("float32")
    return f, new


def leak_check(f, base_cols, fn):
    """가운데 대상일 다음 날부터의 원본을 바꿔도 그 이전 대상일의 만든 열이 그대로인지 (fn(f)->(표, 새 열))."""
    idx = pd.DatetimeIndex(f.ts); td = tday(idx); day = td[len(td) // 2]; fut = np.asarray(td > day)
    a, new = fn(f); g2 = f.copy()
    for c in base_cols:
        g2[c] = g2[c].astype("f8"); g2.loc[fut, c] = g2.loc[fut, c].to_numpy("f8") * 0.5 + 7.0
    b, _ = fn(g2); past = ~fut
    ch = [c for c in new if not np.allclose(a.loc[past, c].to_numpy("f8"), b.loc[past, c].to_numpy("f8"), equal_nan=True)]
    # 자가시험: 경계 없이 "다음 행"을 쓰는 lead 는 반드시 검출돼야 함
    o = np.argsort(idx.asi8); c0 = base_cols[0]
    s1 = np.empty(len(idx)); s1[o] = np.r_[f[c0].to_numpy("f8")[o][1:], np.nan]
    s2 = np.empty(len(idx)); s2[o] = np.r_[g2[c0].to_numpy("f8")[o][1:], np.nan]
    return {"day": str(day.date()), "changed_in_past": ch, "pass": not ch,
            "self_test_detects_leak": bool(not np.allclose(s1[past], s2[past], equal_nan=True))}


# ------------------------------------------------------------------ 격자 → 고정 균등 구역 / 주성분
def grid_points(g):
    pts = {}
    for c in g.columns:
        m = GRID_RE.match(c)
        if m: pts.setdefault((int(m.group(1)) / 100, int(m.group(2)) / 100), {})[m.group(3)] = c
    if not pts:
        sys.exit("격자 열을 못 찾음. 기대 형식: g_<위도*100>_<경도*100>_dswrf / _tcdc. 열 이름 예: " + ", ".join(list(map(str, g.columns[:8]))))
    return pts


def grid_zones(g, n_lat=3, n_lon=3, box=BOX):
    """상자를 n_lat×n_lon 균등 구역으로 나눠 구역 안 격자점 평균(일사·운량). 경계는 상자만으로 정함 → 발전소 위치·용량과 무관."""
    pts = grid_points(g); out = {"ts": g.ts.to_numpy()}; cols = []
    la_e = np.linspace(box["lat_min"], box["lat_max"], n_lat + 1); lo_e = np.linspace(box["lon_min"], box["lon_max"], n_lon + 1)
    for i in range(n_lat):
        for j in range(n_lon):
            sel = [v for (la, lo), v in pts.items()
                   if la_e[i] <= la < la_e[i + 1] + (1e-9 if i == n_lat - 1 else 0) and lo_e[j] <= lo < lo_e[j + 1] + (1e-9 if j == n_lon - 1 else 0)]
            for var in ("dswrf", "tcdc"):
                cs = [v[var] for v in sel if var in v]
                nm = f"zn{n_lat}{n_lon}_{i}{j}_{var}"
                out[nm] = g[cs].to_numpy("f8").mean(1) if cs else np.full(len(g), np.nan); cols.append(nm)
    df = pd.DataFrame(out)
    for c in cols: df[c] = df[c].astype("float32")
    empty = [c for c in cols if df[c].isna().all()]
    if empty: log(f"경고: 격자점이 없는 구역 열 {empty}")
    return df, [c for c in cols if c not in empty]


def grid_pca(g, fit_end, n_comp=6):
    """격자 전체(일사·운량 따로)를 표준화한 뒤 fit_end 이전 자료로만 맞춘 주성분 점수. 모든 발전소에 같은 값.
    fit_end 는 평가 시작(2025-06-01) 이전이어야 하고, 기본값은 가장 이른 검증 시작(2023-06-01) 이전."""
    fit_end = pd.Timestamp(fit_end); fit_end = fit_end.tz_localize("Asia/Seoul") if fit_end.tz is None else fit_end
    assert fit_end <= EVAL_START, "주성분은 평가 시작 이전 자료로만 맞춰야 함"
    pts = grid_points(g); out = {"ts": g.ts.to_numpy()}; cols = []; info = {"fit_end": str(fit_end), "vars": {}}
    for var, short in (("dswrf", "dsw"), ("tcdc", "tcc")):
        cs = [v[var] for v in pts.values() if var in v]
        X = g[cs].to_numpy("f8"); ok = np.isfinite(X).all(1); fit = (g.ts < fit_end).to_numpy() & ok
        assert fit.sum() > 500, f"주성분을 맞출 행이 부족({fit.sum()})"
        mu = X[fit].mean(0); sd = X[fit].std(0); sd[sd < 1e-6] = 1.0
        _, S, Vt = np.linalg.svd((X[fit] - mu) / sd, full_matrices=False)
        comp = Vt[:n_comp].copy(); comp *= np.where(comp.sum(1) < 0, -1.0, 1.0)[:, None]       # 부호 고정
        P = np.full((len(g), n_comp), np.nan); P[ok] = ((X[ok] - mu) / sd) @ comp.T
        for k in range(n_comp):
            nm = f"gp_{short}{k + 1}"; out[nm] = P[:, k].astype("float32"); cols.append(nm)
        info["vars"][var] = {"n_points": len(cs), "fit_rows": int(fit.sum()), "explained": [round(float(x), 4) for x in (S[:n_comp] ** 2 / (S ** 2).sum())]}
    return pd.DataFrame(out), cols, info


# ------------------------------------------------------------------ 붙이기 (prep_cache.build_all 에서 호출)
def attach(d, site_df, cols):
    """d: 발전소×시각 표(ts 열). 외부 열은 ts 로만 합침(many_to_one) → 모든 발전소 같은 값."""
    p_grid, p_zone = os.environ.get("OIBC_GRID"), os.environ.get("OIBC_ZONE"); info = {}
    d["ts"] = to_kst(d.ts)
    if p_grid:
        g, rep = read_checked(p_grid); log(f"격자 파일: {p_grid} ({len(g):,}시각, 격자점 {len(grid_points(g))}개)")
        zcols_all = []
        for spec in os.environ.get("OIBC_ZONES", "3x3").split(","):
            a, b = [int(x) for x in spec.lower().split("x")]
            z, zc = grid_zones(g, a, b)
            zz, zn = derive(z, [c for c in zc if c.endswith("dswrf") or c.endswith("tcdc")])
            lk = leak_check(z, zc, lambda f, _zc=zc: derive(f, _zc))
            if not lk["pass"] or not lk["self_test_detects_leak"]: sys.exit(f"구역 파생 누설 검사 실패: {lk}")
            d = d.merge(zz, on="ts", how="left", validate="many_to_one"); zcols_all += zc + zn
        cols["zone"] = zcols_all
        n = int(os.environ.get("OIBC_PCA", "6")); pc, pcc, pinfo = grid_pca(g, os.environ.get("OIBC_PCA_FIT_END", "2023-06-01"), n)
        d = d.merge(pc, on="ts", how="left", validate="many_to_one"); cols["gpca"] = pcc; info["pca"] = pinfo
        info["grid_sha"] = rep.get("output_sha256")
    if p_zone:
        z, rep = read_checked(p_zone); num = [c for c in z.columns if c != "ts" and pd.api.types.is_numeric_dtype(z[c])]
        z = z[["ts"] + num].rename(columns={c: f"mz_{c}" for c in num}); mzc = [f"mz_{c}" for c in num]
        zz, zn = derive(z, [c for c in mzc if ("dsw" in c or "tcdc" in c or "tcc" in c)])
        d = d.merge(zz, on="ts", how="left", validate="many_to_one"); cols["zone_m"] = mzc + zn; info["zone_sha"] = rep.get("output_sha256")
    if os.environ.get("OIBC_SITELOC") == "1":
        s = site_df[["site_id", "lat", "lon"]].rename(columns={"lat": "site_lat", "lon": "site_lon"})
        d = d.merge(s, on="site_id", how="left", validate="many_to_one"); cols["siteloc"] = ["site_lat", "site_lon"]
    return d, info


# ------------------------------------------------------------------ 규정 점검 (캐시·제출 전 자동)
EXT_KEYS = ("gfs", "gfsx", "zone", "zone_m", "gpca")


def check_cache(cache_dir):
    """캐시 parquet 의 외부 기상 열이 시각마다 모든 발전소에서 같은 값인지, 금지된 열 이름이 없는지."""
    cols = json.load(open(os.path.join(cache_dir, "cols.json"), encoding="utf-8")); res = {"checks": {}, "details": {}}
    bad_keys = [k for k in cols if k in FORBIDDEN_KEYS]
    allc = [c for v in cols.values() for c in v]
    bad_cols = [c for c in allc if c.startswith(FORBIDDEN_PREFIX)]
    res["checks"]["no_forbidden_feature_sets"] = not bad_keys and not bad_cols; res["details"]["forbidden"] = bad_keys + bad_cols
    ext = [c for k in EXT_KEYS for c in cols.get(k, [])]
    for fn in ("train_all.parquet", "val_y1.parquet", "val_y2.parquet", "test.parquet"):
        p = os.path.join(cache_dir, fn)
        if not os.path.exists(p): res["checks"][f"{fn}_exists"] = False; continue
        import pyarrow.parquet as pq
        use = [c for c in ext if c in pq.read_schema(p).names]
        if not use: continue
        df = pd.read_parquet(p, columns=["site_id", "ts"] + use)
        mx = df.groupby("ts")[use].nunique(dropna=True).max()
        res["checks"][f"{fn}_same_value_all_sites"] = bool((mx <= 1).all()); res["details"][fn] = {c: int(v) for c, v in mx.items() if v > 1}
    return res


def check_asof(path, latency_h=5.0):
    """민서 GFS 파일에 gfs_run_utc 가 있으면: 실행시각 + 공개지연 ≤ 대상일 전날 17:00 KST 인지 (공지 §6)."""
    g = pd.read_parquet(path)
    if "gfs_run_utc" not in g.columns: return {"pass": None, "note": "gfs_run_utc 열 없음"}
    run = pd.to_datetime(g.gfs_run_utc, utc=True, errors="coerce"); ts = to_kst(g.ts)
    deadline = pd.Series((tday(ts) - pd.Timedelta(days=1) + pd.Timedelta(hours=17)).tz_convert("UTC"))     # 대상일 전날 17:00 KST
    late = (run.reset_index(drop=True) + pd.Timedelta(hours=latency_h)) > deadline
    return {"pass": bool(~late.any()), "n_late": int(late.sum()), "n_rows": int(len(g)), "n_unparsed": int(run.isna().sum())}


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "check":
        r = check_cache(sys.argv[2]); print(json.dumps(r, ensure_ascii=False, indent=1))
        sys.exit(0 if all(r["checks"].values()) else 1)
    print(__doc__)

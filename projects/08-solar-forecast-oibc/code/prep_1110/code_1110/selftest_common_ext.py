"""common_ext 자체 시험. 합성 자료만 씀(대회 데이터 아님). python selftest_common_ext.py"""
import hashlib, json, os, sys, tempfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common_ext as C  # noqa: E402

rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp()
# --- 합성 격자 파일: 2022-01-01 ~ 2025-12-31, KST 5~20시, 17×17 격자점
days = pd.date_range("2022-01-01", "2025-12-31", freq="D", tz="Asia/Seoul")
ts = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(5, 21)])
la = np.arange(34.5, 38.51, 0.25); lo = np.arange(126.0, 130.01, 0.25)
base = rng.normal(size=(len(ts), 1))
cols = {"ts": ts.tz_convert("UTC")}
for a in la:
    for b in lo:
        nm = f"g_{round(a * 100)}_{round(b * 100)}"
        cols[nm + "_dswrf"] = (np.clip(400 + 150 * base[:, 0] + 40 * rng.normal(size=len(ts)), 0, None)).astype("float32")
        cols[nm + "_tcdc"] = np.clip(0.5 + 0.2 * base[:, 0] + 0.1 * rng.normal(size=len(ts)), 0, 1).astype("float32")
g = pd.DataFrame(cols); g.loc[g.sample(frac=0.03, random_state=1).index, g.columns[1]] = np.nan
p = os.path.join(tmp, "gfs_grid_features.parquet"); g.to_parquet(p)
sha = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
json.dump({"accepted": True, "output_sha256": sha}, open(p.replace(".parquet", "_report.json"), "w"))

res = {}
gg, rep = C.read_checked(p)
res["read_ok"] = len(gg) == len(ts) and len(C.grid_points(gg)) == 289
z, zc = C.grid_zones(gg, 3, 3)
res["zones_18_cols"] = len(zc) == 18 and not z[zc].isna().all().any()
zz, zn = C.derive(z, zc)
lk = C.leak_check(z, zc, lambda f: C.derive(f, zc)); res["leak_check_pass"] = lk["pass"] and lk["self_test_detects_leak"]
pc, pcc, info = C.grid_pca(gg, "2023-06-01", 6)
res["pca_12_cols"] = len(pcc) == 12 and info["vars"]["dswrf"]["explained"][0] > 0.5
try:
    C.grid_pca(gg, "2026-01-01", 6); res["pca_rejects_eval_period_fit"] = False
except AssertionError:
    res["pca_rejects_eval_period_fit"] = True
# PCA 점수가 fit_end 이후 자료 변경에 영향 받지 않는지 (평가 이후 자료로 맞추지 않았음을 확인)
g2 = gg.copy(); late = (g2.ts >= pd.Timestamp("2023-06-01", tz="Asia/Seoul")).to_numpy()
for c in g2.columns[1:]: g2.loc[late, c] = g2.loc[late, c] * 0.3 + 11
pc2, _, _ = C.grid_pca(g2, "2023-06-01", 6)
res["pca_fit_ignores_after_fit_end"] = bool(np.allclose(np.abs(C.grid_pca(gg, "2023-06-01", 6)[2]["vars"]["dswrf"]["explained"]), np.abs(info["vars"]["dswrf"]["explained"])) and
                                          info["vars"]["dswrf"]["explained"] == C.grid_pca(g2, "2023-06-01", 6)[2]["vars"]["dswrf"]["explained"])

# --- attach: 합성 발전소×시각 표에 붙인 뒤 '시각마다 모든 발전소 같은 값' 확인
os.environ["OIBC_GRID"] = p; os.environ["OIBC_SITELOC"] = "1"; os.environ["OIBC_ZONES"] = "3x3,4x4"
sites = pd.DataFrame({"site_id": [f"s{i}" for i in range(7)], "lat": rng.uniform(35, 38, 7), "lon": rng.uniform(126.6, 129.4, 7)})
idx = ts[(ts >= pd.Timestamp("2024-06-01", tz="Asia/Seoul")) & (ts < pd.Timestamp("2024-06-20", tz="Asia/Seoul"))]
d = pd.DataFrame([(s, t) for s in sites.site_id for t in idx], columns=["site_id", "ts"]); cols_ = {}
d, ext = C.attach(d, sites, cols_)
extc = cols_["zone"] + cols_["gpca"]
mx = d.groupby("ts")[extc].nunique(dropna=True).max()
res["attach_same_value_all_sites"] = bool((mx <= 1).all())
res["siteloc_added_differs_by_site"] = d.groupby("ts").site_lat.nunique().max() == len(sites)

# --- check_cache: 정상 캐시는 통과, 발전소별로 다른 열은 실패, 금지 열 이름은 실패
cd = os.path.join(tmp, "cache"); os.makedirs(cd)
cols_["gfs"] = []; json.dump(cols_, open(f"{cd}/cols.json", "w"))
for fn in ("train_all", "val_y1", "val_y2", "test"): d[["site_id", "ts"] + extc].to_parquet(f"{cd}/{fn}.parquet")
r = C.check_cache(cd); res["check_cache_pass_clean"] = all(r["checks"].values())
bad = d.copy(); bad[extc[0]] = bad[extc[0]] + bad.site_id.str[1:].astype(float)           # 발전소마다 다른 값으로 오염
for fn in ("train_all", "val_y1", "val_y2", "test"): bad[["site_id", "ts"] + extc].to_parquet(f"{cd}/{fn}.parquet")
r = C.check_cache(cd); res["check_cache_catches_site_varying"] = not all(r["checks"].values())
cols_b = dict(cols_); cols_b["gfsg"] = ["gg_dswrf"]; json.dump(cols_b, open(f"{cd}/cols.json", "w"))
r = C.check_cache(cd); res["check_cache_catches_forbidden_set"] = not r["checks"]["no_forbidden_feature_sets"]

# --- as-of 점검
gf = pd.DataFrame({"ts": ts[:200], "gfs_run_utc": (pd.DatetimeIndex(ts[:200]).tz_convert("UTC").floor("D") - pd.Timedelta(days=1)).strftime("%Y-%m-%d 00:00")})
pf = os.path.join(tmp, "box.parquet"); gf.to_parquet(pf); a = C.check_asof(pf); res["asof_ok_D-1_00Z"] = a["pass"] is True
gf2 = gf.copy(); gf2["gfs_run_utc"] = (pd.DatetimeIndex(ts[:200]).tz_convert("UTC").floor("D")).strftime("%Y-%m-%d 00:00"); gf2.to_parquet(pf)
res["asof_catches_same_day_run"] = C.check_asof(pf)["pass"] is False

res = {k: bool(v) for k, v in res.items()}
print(json.dumps(res, ensure_ascii=False, indent=1))
sys.exit(0 if all(res.values()) else 1)

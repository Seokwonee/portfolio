"""빠른 실험 하네스 (캐시 사용). 두 검증 연도 × 시드 묶음 2개로 채점.

    python exp.py best site wkend ...        # 아래 PRESETS 이름들을 차례로 실행 (데이터는 한 번만 읽음)

- 연도별 학습셋 = train_all 중 ts < 그 연도 검증 시작 (발전소 이력 피처도 그 시점까지로만 계산 → 누수 없음)
- 채점 = step0/scoring_val.py 와 같은 식 (현재 A/B 배정, 공식 baseline 대비 정규화 점수)
- 예측은 preds/ 에 저장 → 앙상블 때 재사용
- 판정 규칙: 두 해 모두 기준 대비 +0.3 이상이고 평균 +0.5 이상이면 채택 후보 (시드 묶음 2개 평균 기준)
"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__)); S0 = os.path.join(HERE, "..", "step0")
CACHE = os.path.join(HERE, "cache"); PRED = os.path.join(HERE, "preds"); os.makedirs(PRED, exist_ok=True)
YEARS = {"y1": "val", "y2": "val2023"}
SEEDS = {"a": [0, 1, 2], "b": [100, 101, 102]}
T0 = time.time(); log = lambda m: print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
COLS = json.load(open(f"{CACHE}/cols.json"))
BEST = COLS["base"] + [c for s in ("spatial", "time", "vars", "hspatial", "htime", "xspatial") for c in COLS[s]]
ID = ["site_id", "ts", "energy", "cap", "cosz", "elev", "hour"]


def kst(s):
    s = pd.to_datetime(s)
    return s.dt.tz_localize("Asia/Seoul") if s.dt.tz is None else s.dt.tz_convert("Asia/Seoul")


# ---------------------------------------------------------------- 데이터
def load_frames():
    tr = pd.read_parquet(f"{CACHE}/train_all.parquet"); tr["ts"] = kst(tr.ts)
    V = {}
    for tag, v in YEARS.items():
        vd = os.path.join(S0, v); cfg = json.load(open(f"{vd}/val_config.json"))
        f = pd.read_parquet(f"{CACHE}/val_{tag}.parquet"); f["ts"] = kst(f.ts)
        smp = pd.read_csv(f"{vd}/val_smp.csv"); smp["ts"] = kst(smp.ts)
        truth = pd.read_parquet(f"{vd}/val_truth.parquet"); truth["ts"] = kst(truth.ts)
        vs = pd.read_csv(f"{vd}/val_sites.csv")
        V[tag] = dict(f=f, smp=smp, truth=truth, sites=vs, start=pd.Timestamp(cfg["val_start"]).tz_convert("Asia/Seoul")
                      if pd.Timestamp(cfg["val_start"]).tz else pd.Timestamp(cfg["val_start"], tz="Asia/Seoul"),
                      Wb=json.load(open(f"{vd}/baseline_score.json"))["W"],
                      comp=vs.set_index("site_id").current_group.map({"A": "G1", "B": "G2"}))
    return tr, V


def group_truth(Y, comp):
    a = Y["truth"].assign(group=Y["truth"].site_id.map(comp)).dropna(subset=["group"])
    return a.groupby(["group", "ts"]).energy.sum()


def score(Y, cf, comp=None, scale=1.0):
    """cf: 낮 행별 이용률 예측 → 그룹 합 → W, 정규화 점수"""
    comp = Y["comp"] if comp is None else comp
    f = Y["f"]
    kwh = np.clip(cf, 0, None) * f.cap.to_numpy() * scale
    g = pd.DataFrame({"group": f.site_id.map(comp).to_numpy(), "ts": f.ts.to_numpy(), "kwh": kwh}).groupby(["group", "ts"]).kwh.sum()
    grid = pd.MultiIndex.from_product([["G1", "G2"], Y["smp"].ts], names=["group", "ts"])
    p = g.reindex(grid, fill_value=0.0).to_numpy()
    key = id(comp)
    if Y.get("_tk") != key: Y["_tk"] = key; Y["_ta"] = group_truth(Y, comp).reindex(grid, fill_value=0.0).to_numpy()
    a = Y["_ta"]
    sm = np.tile(Y["smp"].smp.to_numpy(), 2); k = np.tile(Y["smp"].k.to_numpy(), 2)
    W = 0.1 * (sm * k * np.abs(p - a)).sum()
    return (Y["Wb"] - W) / Y["Wb"] * 100, W


# ---------------------------------------------------------------- 발전소 이력 피처 (cutoff 이전 학습 행만 사용)
def site_feats(tr_cut, end):
    t = tr_cut[tr_cut.energy.notna() & (tr_cut.cosz > 0.05)]
    base = t.cap * t.cosz
    mid = t.hour.between(10, 15)
    e_all = t[mid].groupby("site_id").energy.sum() / base[mid].groupby(t[mid].site_id).sum()
    rec = t.ts >= end - pd.Timedelta(days=365)
    e365 = t[mid & rec].groupby("site_id").energy.sum() / base[mid & rec].groupby(t[mid & rec].site_id).sum()
    med = e365.median()
    sh = (t.groupby(["site_id", "hour"]).energy.sum() / base.groupby([t.site_id, t.hour]).sum())
    sh = sh / sh.index.get_level_values(0).map(e_all).to_numpy()
    days = t.groupby("site_id").ts.agg(lambda s: (s.max() - s.min()).days)
    return dict(rel_eff=(e365 / med), eff_trend=(e365 / e_all), shape=sh, hist_days=days)


def add_site_feats(df, sf):
    df = df.copy()
    df["rel_eff"] = df.site_id.map(sf["rel_eff"]).astype("float32")
    df["eff_trend"] = df.site_id.map(sf["eff_trend"]).astype("float32")
    df["hist_days"] = df.site_id.map(sf["hist_days"]).astype("float32")
    idx = pd.MultiIndex.from_arrays([df.site_id, df.hour])
    df["shape_h"] = sf["shape"].reindex(idx).to_numpy().astype("float32")
    return df


SITE_F = ["rel_eff", "eff_trend", "hist_days", "shape_h"]


# ---------------------------------------------------------------- 모델
DEF = dict(trees=100, lr=0.06, leaves=127, min_child=200, sub=0.8, col=0.8, target="cf", hl=None, obj="regression", l2=0.0, wpow=0)


def target(df, c):
    if c["target"] == "cf": return (df.energy / df.cap).clip(0, 1.2)
    if c["target"] == "csi": return (df.energy / (df.cap * df.cosz.clip(lower=0.1))).clip(0, 1.5)
    if c["target"] == "gcsi": return (df.energy / (df.cap * df.cosz.clip(lower=0.1) * gk(df))).clip(0, 3.0)


def gk(df):
    """(11/9 밤) GFS 청천 비율(영역 평균). 결측·새벽녘(NaN)은 1 → 그 행은 csi 와 같음"""
    return pd.Series(df.gfs_cs_ratio).fillna(1.0).clip(0.15, 1.1).to_numpy()


def to_cf(df, pred, c):
    if c["target"] == "cf": return pred
    if c["target"] == "gcsi": return pred * df.cosz.clip(lower=0.1).to_numpy() * gk(df)
    return pred * df.cosz.clip(lower=0.1).to_numpy()


def fit_predict(tr, te, feats, c, seeds, end):
    y = target(tr, c).to_numpy(); ok = np.isfinite(y)
    w = None
    if c["hl"]:
        age = ((end - tr.ts).dt.total_seconds() / 86400 / 365).to_numpy()
        w = 0.5 ** (age / c["hl"])
    if c["wpow"]:                                   # csi 손실을 kWh 오차 쪽으로: 가중 = cosz^p
        wc = tr.cosz.clip(lower=0.1).to_numpy() ** c["wpow"]
        w = wc if w is None else w * wc
    X = tr[feats].to_numpy(np.float32)[ok]; Xt = te[feats].to_numpy(np.float32)
    out = []
    for sd in seeds:
        m = lgb.LGBMRegressor(objective=c["obj"], n_estimators=c["trees"], learning_rate=c["lr"], num_leaves=c["leaves"],
                              min_child_samples=c["min_child"], subsample=c["sub"], subsample_freq=1, colsample_bytree=c["col"],
                              reg_lambda=c["l2"], verbose=-1, n_jobs=2, random_state=sd)
        m.fit(X, y[ok], sample_weight=None if w is None else w[ok])
        out.append(to_cf(te, m.predict(Xt), c))
    return np.mean(out, 0), m


def run(name, feats, c, tr, V, site=False, seeds=SEEDS, years=YEARS):
    c = {**DEF, **c}; res = {}
    for tag in years:
        Y = V[tag]; end = Y["start"]
        trc = tr[tr.ts < end]; te = Y["f"]
        if site:
            sf = site_feats(trc, end); trc = add_site_feats(trc, sf); te = add_site_feats(te, sf)
        for sg, sds in seeds.items():
            p, m = fit_predict(trc, te, feats, c, sds, end)
            np.save(f"{PRED}/{name}_{tag}_{sg}.npy", p.astype(np.float32))
            res[(tag, sg)] = score(Y, p)[0]
        log(f"{name} {tag}: " + " / ".join(f"{res[(tag, s)]:.2f}" for s in seeds))
    row = {"name": name, **{f"{t}_{s}": round(v, 2) for (t, s), v in res.items()}}
    for tag in years: row[tag] = round(np.mean([res[(tag, s)] for s in seeds]), 2)
    p = f"{CACHE}/exp_results.csv"
    pd.DataFrame([row]).to_csv(p, mode="a", header=not os.path.exists(p), index=False)
    log(f"== {name}: y1 {row.get('y1')}  y2 {row.get('y2')}")
    return row


# ---------------------------------------------------------------- 가설 목록
def P(feats, c=None, site=False): return dict(feats=feats, c=c or {}, site=site)


PRESETS = {
    "best": P(BEST),
    "wkend": P(BEST + ["dow"]),                                    # 요일만 (공휴일 없이)
    "site": P(BEST + SITE_F, site=True),                           # 발전소 이력 특성
    "hl1": P(BEST, {"hl": 1.0}), "hl2": P(BEST, {"hl": 2.0}),       # 최근 데이터 가중 (반감기 1·2년)
    "csi": P(BEST, {"target": "csi"}),                             # 청천지수 타깃
    "t300": P(BEST, {"trees": 300, "lr": 0.03}),
    "t300l63": P(BEST, {"trees": 300, "lr": 0.03, "leaves": 63}),
    "l255": P(BEST, {"leaves": 255, "min_child": 400}),
    "col5": P(BEST, {"col": 0.5}),
    "csi_w1": P(BEST, {"target": "csi", "wpow": 1}),
    "csi_w2": P(BEST, {"target": "csi", "wpow": 2}),
    "csi_l63": P(BEST, {"target": "csi", "leaves": 63}),
    "csi_t200": P(BEST, {"target": "csi", "trees": 200, "lr": 0.045}),
    "mc500": P(BEST, {"min_child": 500}),
    # (Claude 추가) GFS 열을 더한 E5 구성원. prep_cache 를 OIBC_GFS 로 다시 만든 뒤에만 쓸 수 있음
    **({f"{k}_g": P(BEST + COLS["gfs"], c) for k, c in (("best", {}), ("l255", {"leaves": 255, "min_child": 400}),
        ("csi", {"target": "csi"}), ("csi_w1", {"target": "csi", "wpow": 1}), ("csi_l63", {"target": "csi", "leaves": 63}))}
       if "gfs" in COLS else {}),
    # (Claude 추가, 11/9) GFS + 파생 특징(청천 비율·앞뒤 1시간·운량 하루 평균). prep_cache 를 OIBC_GFS_X=1 로 만든 뒤에만
    **({f"{k}_gx": P(BEST + COLS["gfs"] + COLS["gfsx"], c) for k, c in (("best", {}), ("l255", {"leaves": 255, "min_child": 400}),
        ("csi", {"target": "csi"}), ("csi_w1", {"target": "csi", "wpow": 1}), ("csi_l63", {"target": "csi", "leaves": 63}))}
       if "gfsx" in COLS else {}),
    # (11/9 밤) GFS 기준 비율 타깃: 실제 / (용량·cosz·GFS 청천비율)
    **({"gcsi_gx": P(BEST + COLS["gfs"] + COLS["gfsx"], {"target": "gcsi"}),
        "gcsi_l63_gx": P(BEST + COLS["gfs"] + COLS["gfsx"], {"target": "gcsi", "leaves": 63})} if "gfsx" in COLS else {}),
    # (11/10) 공지 §7 안의 외부 기상: 고정 구역(zone)·격자 주성분(gpca)·9구역 파일(zone_m)·위경도(siteloc). 모두 모든 발전소 같은 값
    **{f"{k}_{tag}": P(BEST + COLS.get("gfs", []) + COLS.get("gfsx", []) + [c for x in need for c in COLS[x]], c)
       for tag, need in (("gz", ["zone"]), ("gp", ["gpca"]), ("gzp", ["zone", "gpca"]), ("gm", ["zone_m"]), ("gzl", ["zone", "siteloc"]), ("gpl", ["gpca", "siteloc"]))
       if all(x in COLS for x in need)
       for k, c in (("best", {}), ("l255", {"leaves": 255, "min_child": 400}), ("csi", {"target": "csi"}),
                    ("csi_w1", {"target": "csi", "wpow": 1}), ("csi_l63", {"target": "csi", "leaves": 63}))},
    "l1": P(BEST, {"obj": "l1"}),                                   # (Claude) 절대오차 손실 — 중앙값 예측
    "csi_l1": P(BEST, {"target": "csi", "obj": "l1"}),
}

if __name__ == "__main__":
    tr, V = load_frames(); log(f"loaded train {tr.shape}, val y1 {V['y1']['f'].shape}, y2 {V['y2']['f'].shape}")
    for nm in sys.argv[1:]:
        p = PRESETS[nm]; run(nm, p["feats"], p["c"], tr, V, site=p["site"])

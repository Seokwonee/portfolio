"""2단계 예보 피처 실험 도구 (Forecast eXperiments)

    python fx.py base                 # 출발점 (공식 피처 + r17 + 트리 100 + 학습 전체기간)
    python fx.py base+spatial         # 출발점 + 가설 피처 묶음(들)
    python fx.py base+ab+time         # 여러 묶음 동시에
    python fx.py base+spatial --name "석원_H1_주변관측소"

- 피처 묶음은 아래 FEATURE_SETS 에 함수 하나씩. 새 가설 = 함수 하나 추가
- 검증 1년(205개소, 현재 A/B 배정)으로 예측 → step0/scoring_val.py 로 채점 → step0/val/results.csv 기록
- 규칙 준수: 쓰는 정보는 모두 '예보'(전일 10시·17시 발행)뿐. 실측·발전실적은 학습 구간 타깃에만 사용
"""
import importlib.util, json, os, sys, time, subprocess, argparse
import numpy as np, pandas as pd, lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); S0 = os.path.join(HERE, "..", "step0")
V = os.path.join(S0, os.environ.get("OIBC_VAL", "val"))   # 두 번째 검증 연도: OIBC_VAL=val2023
spec = importlib.util.spec_from_file_location("ob", os.path.join(DATA, "baseline.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
cfg = json.load(open(f"{V}/val_config.json")); VS = pd.Timestamp(cfg["val_start"])
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)
H = pd.Timedelta(hours=1)

# ---------------------------------------------------------------- 공통 데이터
sites = pd.read_csv(f"{DATA}/sites.csv")
# 관측소 좌표는 제공되지 않음 → 그 관측소를 쓰는 발전소 좌표의 평균으로 근사 (좌표 노이즈 ≤2km 포함)
st_xy = {p: sites.groupby(f"{p}_station")[["lat", "lon"]].mean() for p in ("wa", "wb")}
ALLA = ["wa_cloud", "wa_temp", "wa_humidity", "wa_rain", "wa_wind_speed", "wa_wind_dir", "wa_ground_press", "wa_snow"]
ALLB = ["wb_cloud", "wb_temp", "wb_rel_hum", "wb_uv_idx", "wb_precip_prob", "wb_total_liq", "wb_vis", "wb_wind_speed",
        "wb_wind_dir", "wb_dew_point", "wb_ceiling", "wb_snow"]


def load_fc(p, cols):
    f = pd.read_parquet(f"{DATA}/train/forecast_{p}.parquet", columns=[f"{p}_station", "round", "ts"] + cols)
    f["ts"] = pd.to_datetime(f.ts)
    for c in cols: f[c] = f[c].astype("float32")
    return f


FA, FB = load_fc("wa", ALLA), load_fc("wb", ALLB)
R17 = {"wa": FA[FA["round"] == 17].drop(columns="round"), "wb": FB[FB["round"] == 17].drop(columns="round")}
R10 = {"wa": FA[FA["round"] == 10].drop(columns="round"), "wb": FB[FB["round"] == 10].drop(columns="round")}


# ---- 4라운드: 시각 정렬
LAG_VARS = {"wa": ["wa_cloud", "wa_humidity", "wa_temp"],
            "wb": ["wb_uv_idx", "wb_cloud", "wb_rel_hum", "wb_temp", "wb_dew_point", "wb_vis"]}


def realign(lagmap):
    """lagmap: {변수: l} → 시각 ts의 값을 원래 (ts + l) 값으로 교체 (l=-1: 1시간 전 값 사용). R17/R10 모두 적용"""
    for src in (R17, R10):
        for p in ("wa", "wb"):
            df = src[p]; key = f"{p}_station"
            for col, l in lagmap.items():
                if not col.startswith(p) or l == 0: continue
                moved = df[[key, "ts", col]].assign(ts=df.ts - l * H)          # 원래 (ts+l) 값이 ts에 오도록
                df = df.drop(columns=col).merge(moved, on=[key, "ts"], how="left")
            src[p] = df


def learn_lags(end, start=None, cand=(-2, -1, 0, 1, 2)):
    """학습 기간(start~end, 낮 7~19시)에서 전국 평균 발전량과 상관이 가장 큰 시차를 변수별로 선택"""
    start = start or end - pd.DateOffset(years=2)
    g = pd.read_parquet(f"{DATA}/train/generation.parquet"); g["ts"] = pd.to_datetime(g.ts)
    g = g[(g.ts >= start) & (g.ts < end)].merge(sites[["site_id", "capacity_kw"]], on="site_id")
    cf = g.groupby("ts").energy.sum() / g.groupby("ts").capacity_kw.sum()
    hr = cf.index.hour; keep = (hr >= 7) & (hr <= 19)
    out, table = {}, {}
    for p, cols in LAG_VARS.items():
        m = R17[p].groupby("ts")[cols].mean()
        for c in cols:
            r = {l: np.corrcoef(m[c].reindex(cf.index + l * H).to_numpy()[keep & np.isfinite(m[c].reindex(cf.index + l * H).to_numpy())],
                                cf.to_numpy()[keep & np.isfinite(m[c].reindex(cf.index + l * H).to_numpy())])[0, 1] for l in cand}
            out[c] = max(r, key=lambda l: abs(r[l])); table[c] = {k: round(v, 3) for k, v in r.items()}
    return out, table


def station_series(p, col, rnd=17):
    """(station, ts) -> value 시리즈"""
    src = R17 if rnd == 17 else R10
    return src[p].set_index([f"{p}_station", "ts"])[col]


def attach(d, p, name, ser):
    """관측소 기준 시리즈를 발전소 행에 붙임"""
    key = [f"{p}_station", "ts"]
    d[name] = pd.MultiIndex.from_frame(d[key]).map(ser.to_dict().get) if False else \
        d[key].merge(ser.rename(name).reset_index(), on=key, how="left")[name].to_numpy()
    return name


# ---------------------------------------------------------------- 가설 피처 묶음
def fs_ab(d):
    """H: 예보사 A·B 운량을 섞은 값과 둘의 차이(불일치 = 불확실성)"""
    d["ab_cloud_mean"] = (d.wa_cloud + d.wb_cloud) / 2
    d["ab_cloud_diff"] = (d.wa_cloud - d.wb_cloud).abs()
    return ["ab_cloud_mean", "ab_cloud_diff"]


def fs_round(d):
    """H: 10시 예보와 17시 예보의 차이(예보 변경폭 = 불확실성)"""
    out = []
    for p in ("wa", "wb"):
        n = attach(d, p, f"{p}_cloud_r10", station_series(p, f"{p}_cloud", 10))
        d[f"{p}_cloud_rdiff"] = d[f"{p}_cloud"] - d[n]
        out += [n, f"{p}_cloud_rdiff"]
    return out


def fs_time(d):
    """H: 앞뒤 1시간 운량과 하루(9~16시) 평균 운량 → 갑작스러운 변화와 '그날 전체 날씨'"""
    out = []
    for p in ("wa", "wb"):
        s = station_series(p, f"{p}_cloud").reset_index()
        for k, sh in (("m1", H), ("p1", -H)):
            t = s.assign(ts=s.ts + sh).set_index([f"{p}_station", "ts"])[f"{p}_cloud"]
            out.append(attach(d, p, f"{p}_cloud_{k}", t))
        s["date"] = (s.ts - H).dt.floor("D"); hr = s.ts.dt.hour
        dm = s[(hr >= 9) & (hr <= 16)].groupby([f"{p}_station", "date"])[f"{p}_cloud"].mean().rename(f"{p}_cloud_day")
        d["_date"] = (d.ts - H).dt.floor("D")
        d[f"{p}_cloud_day"] = d[[f"{p}_station", "_date"]].merge(
            dm.reset_index().rename(columns={"date": "_date"}), on=[f"{p}_station", "_date"], how="left")[f"{p}_cloud_day"].to_numpy()
        out.append(f"{p}_cloud_day")
    d.drop(columns="_date", inplace=True)
    return out


def fs_spatial(d, k=3):
    """H: 가까운 관측소 k곳의 운량 평균 + 전국 평균·편차 → 주변 구름 상황"""
    out = []
    for p in ("wa", "wb"):
        xy = st_xy[p]; ids = xy.index.to_numpy()
        lat, lon = np.radians(xy.lat.to_numpy()), np.radians(xy.lon.to_numpy())
        dist = np.sqrt(((lat[:, None]-lat[None])*6371)**2 + ((lon[:, None]-lon[None])*6371*np.cos(lat[:, None]))**2)
        np.fill_diagonal(dist, np.inf)
        nb = {ids[i]: ids[np.argsort(dist[i])[:k]] for i in range(len(ids))}
        s = R17[p][[f"{p}_station", "ts", f"{p}_cloud"]]
        wide = s.pivot_table(index="ts", columns=f"{p}_station", values=f"{p}_cloud")
        rows = []
        for st, nbs in nb.items():
            cols = [c for c in nbs if c in wide]
            rows.append(pd.DataFrame({f"{p}_station": st, "ts": wide.index, f"{p}_cloud_nb": wide[cols].mean(axis=1).to_numpy()}))
        nbdf = pd.concat(rows).set_index([f"{p}_station", "ts"])[f"{p}_cloud_nb"]
        out.append(attach(d, p, f"{p}_cloud_nb", nbdf))
        reg = reg_stats(s, p, f"{p}_cloud")
        d[f"{p}_cloud_reg"] = d.ts.map(reg["mean"]).astype("float32"); d[f"{p}_cloud_regstd"] = d.ts.map(reg["std"]).astype("float32")
        out += [f"{p}_cloud_reg", f"{p}_cloud_regstd"]
    return out


def fs_vars(d):
    """H: 운량 말고도 일사량과 관련된 변수(운고·강설·풍향)가 도움이 된다"""
    out = []
    for p, cols in (("wa", ["wa_snow", "wa_wind_dir"]), ("wb", ["wb_ceiling", "wb_snow", "wb_wind_dir"])):
        for c in cols: out.append(attach(d, p, c + "_x", station_series(p, c)))
    return out


def _geom(p):
    xy = st_xy[p]; ids = xy.index.to_numpy()
    lat, lon = np.radians(xy.lat.to_numpy()), np.radians(xy.lon.to_numpy())
    dy = (lat[None, :] - lat[:, None]) * 6371.0
    dx = (lon[None, :] - lon[:, None]) * 6371.0 * np.cos((lat[:, None] + lat[None, :]) / 2)
    D = np.hypot(dx, dy); np.fill_diagonal(D, np.inf)
    return ids, D, (np.degrees(np.arctan2(dx, dy)) + 360) % 360


def _wide_avg(p, W_fn, lag=0):
    """관측소별 가중평균 운량 시리즈. W_fn(ts_index, F_wide) -> (N,N) 또는 (T,N,N) 가중"""
    s = R17[p][[f"{p}_station", "ts", f"{p}_cloud", f"{p}_wind_dir"]]
    ids, D, bear = _geom(p)
    F = s.pivot_table(index="ts", columns=f"{p}_station", values=f"{p}_cloud").reindex(columns=ids)
    full = pd.date_range(F.index.min(), F.index.max(), freq="h"); F = F.reindex(full)
    WD = s.pivot_table(index="ts", columns=f"{p}_station", values=f"{p}_wind_dir").reindex(index=full, columns=ids).to_numpy()
    Fv = F.to_numpy(); Fl = np.vstack([np.full((lag, len(ids)), np.nan), Fv[:len(Fv) - lag]]) if lag else Fv
    W = W_fn(D, bear, WD[:1])                      # 시간 불변이면 (N,N), 가변이면 (1,N,N)
    if W.ndim == 2:
        num = np.nan_to_num(Fl) @ W.T; den = np.isfinite(Fl).astype(float) @ W.T
    else:
        num = np.empty_like(Fv); den = np.empty_like(Fv)
        for a in range(0, len(Fv), 1000):          # 메모리 절약: 1000시간씩 가중치를 만들어 계산
            Wc = W_fn(D, bear, WD[a:a+1000])
            num[a:a+1000] = np.einsum("tij,tj->ti", Wc, np.nan_to_num(Fl[a:a+1000]))
            den[a:a+1000] = np.einsum("tij,tj->ti", Wc, np.isfinite(Fl[a:a+1000]).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        val = num / den
    out = pd.DataFrame(val, index=full, columns=ids).stack()
    out.index.names = ["ts", f"{p}_station"]
    return out.swaplevel().astype("float32")


# 학습 기간(2022-06~2024-05) 실측 운량 기준으로 정한 커널 폭 (spatial_tune2.py): A=40·120km, B=40·300km
KERNEL_L = {"wa": (40, 120), "wb": (40, 300)}


def fs_kernel(d):
    """H: 주변 관측소를 거리 가우시안 가중으로 2개 스케일(국지·광역) 평균. 폭은 학습기간 실측으로 튜닝"""
    out = []
    for p in ("wa", "wb"):
        for L in KERNEL_L[p]:
            ser = _wide_avg(p, lambda D, b, wd, L=L: np.exp(-(D / L) ** 2))
            out.append(attach(d, p, f"{p}_cloud_k{L}", ser))
    return out


def fs_upwind(d):
    """H: 바람이 불어오는 쪽 관측소의 1시간 전 운량 (가우시안 L=40km × cos(방위−풍향)). 학습기간 대조실험에선 방향 효과 없음"""
    out = []
    for p in ("wa", "wb"):
        def fn(D, bear, WD):
            cosd = np.cos(np.radians(bear[None] - WD[:, :, None]))
            return np.where(np.isfinite(cosd), np.exp(-(D / 40) ** 2)[None] * np.clip(cosd, 0, None), 0).astype("float32")
        out.append(attach(d, p, f"{p}_cloud_up", _wide_avg(p, fn, lag=1)))
    return out


# ---- 3라운드: 운량 대신 습도·자외선지수로 같은 공간/시간 처리 (중요도 상위 변수)
HV = [("wa", "wa_humidity"), ("wb", "wb_rel_hum"), ("wb", "wb_uv_idx")]


def _knn_mean(p, col, k=3):
    xy = st_xy[p]; ids = xy.index.to_numpy()
    lat, lon = np.radians(xy.lat.to_numpy()), np.radians(xy.lon.to_numpy())
    dist = np.sqrt(((lat[:, None]-lat[None])*6371)**2 + ((lon[:, None]-lon[None])*6371*np.cos(lat[:, None]))**2)
    np.fill_diagonal(dist, np.inf)
    s = R17[p][[f"{p}_station", "ts", col]]
    wide = s.pivot_table(index="ts", columns=f"{p}_station", values=col).reindex(columns=ids)
    W = np.zeros_like(dist); nn = np.argsort(dist, 1)[:, :k]
    for i in range(len(ids)): W[i, nn[i]] = 1.0 / k
    v = wide.to_numpy(); num = np.nan_to_num(v) @ W.T; den = np.isfinite(v).astype(float) @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame(num / den, index=wide.index, columns=ids)   # = 결측 아닌 이웃들의 평균
    out = out.stack(); out.index.names = ["ts", f"{p}_station"]
    return out.swaplevel().astype("float32"), s


def fs_hspatial(d):
    """H: 습도·자외선지수의 주변 관측소 3곳 평균 + 전국 평균·편차 (spatial과 같은 방식)"""
    out = []
    for p, col in HV:
        nb, s = _knn_mean(p, col)
        out.append(attach(d, p, f"{col}_nb", nb))
        reg = reg_stats(s, p, col)
        d[f"{col}_reg"] = d.ts.map(reg["mean"]).astype("float32"); d[f"{col}_regstd"] = d.ts.map(reg["std"]).astype("float32")
        out += [f"{col}_reg", f"{col}_regstd"]
    return out


def fs_htime(d):
    """H: 습도·자외선지수의 앞뒤 1시간 값 + 그날 9~16시 평균 (time과 같은 방식)"""
    out = []
    for p, col in HV:
        s = station_series(p, col).reset_index()
        for k, sh in (("m1", H), ("p1", -H)):
            t = s.assign(ts=s.ts + sh).set_index([f"{p}_station", "ts"])[col]
            out.append(attach(d, p, f"{col}_{k}", t))
        s["date"] = (s.ts - H).dt.floor("D"); hr = s.ts.dt.hour
        dm = s[(hr >= 9) & (hr <= 16)].groupby([f"{p}_station", "date"])[col].mean().rename(f"{col}_day")
        d["_date"] = (d.ts - H).dt.floor("D")
        d[f"{col}_day"] = d[[f"{p}_station", "_date"]].merge(
            dm.reset_index().rename(columns={"date": "_date"}), on=[f"{p}_station", "_date"], how="left")[f"{col}_day"].to_numpy()
        d.drop(columns="_date", inplace=True)
        out.append(f"{col}_day")
    return out


# ---- 9라운드: 용량 가중 전국 평균 (--capw). 관측소 가중 = 그 관측소를 쓰는 발전소 용량 합 (sites.csv 정적 정보)
CAPW = False
ST_CAP = {p: sites.groupby(f"{p}_station").capacity_kw.sum() for p in ("wa", "wb")}


def reg_stats(s, p, col):
    """전국 평균·편차. CAPW면 평균을 용량 가중으로"""
    if not CAPW:
        return s.groupby("ts")[col].agg(["mean", "std"])
    w = s[f"{p}_station"].map(ST_CAP[p]).fillna(0).to_numpy() * np.isfinite(s[col].to_numpy())
    t = pd.DataFrame({"ts": s.ts.to_numpy(), "wv": np.nan_to_num(s[col].to_numpy()) * w, "w": w})
    g = t.groupby("ts")[["wv", "w"]].sum()
    return pd.DataFrame({"mean": g.wv / g.w, "std": s.groupby("ts")[col].std()})


# ---- 5라운드: 나머지 변수(시정·강수확률·총수분·이슬점·A/B 기온·A 강수)의 주변 3곳 평균 + 전국 평균·편차
XV = [("wb", "wb_vis"), ("wb", "wb_precip_prob"), ("wb", "wb_total_liq"), ("wb", "wb_dew_point"),
      ("wa", "wa_temp"), ("wb", "wb_temp"), ("wa", "wa_rain")]


def fs_xspatial(d):
    out = []
    for p, col in XV:
        nb, s = _knn_mean(p, col)
        out.append(attach(d, p, f"{col}_nb", nb))
        reg = reg_stats(s, p, col)
        d[f"{col}_reg"] = d.ts.map(reg["mean"]).astype("float32"); d[f"{col}_regstd"] = d.ts.map(reg["std"]).astype("float32")
        out += [f"{col}_reg", f"{col}_regstd"]
    return out


# ---- 11라운드: 달력 (요일, 주말·공휴일). 대상일 기준(ts-1h), KST. 공휴일은 holidays 패키지(KR)
import holidays as _hol
_KR = _hol.KR(years=range(2020, 2028))


def fs_cal(d):
    t = kst(d.ts) - H
    dow = t.dt.dayofweek
    hol = pd.Series(t.dt.date).map(lambda x: x in _KR).to_numpy()
    d["dow"] = dow.astype("float32").to_numpy(); d["offday"] = ((dow.to_numpy() >= 5) | hol).astype("float32")
    return ["dow", "offday"]


def fs_wkend(d):
    """공휴일 없이 요일만 (외부 달력 없이 날짜에서 바로 계산)"""
    t = kst(d.ts) - H
    dow = t.dt.dayofweek.to_numpy()
    d["dow"] = dow.astype("float32"); d["wkend"] = (dow >= 5).astype("float32")
    return ["dow", "wkend"]


FEATURE_SETS = {"cal": fs_cal, "wkend": fs_wkend, "xspatial": fs_xspatial, "ab": fs_ab, "round": fs_round, "time": fs_time, "spatial": fs_spatial, "vars": fs_vars,
                "kernel": fs_kernel, "upwind": fs_upwind, "hspatial": fs_hspatial, "htime": fs_htime}


# ---------------------------------------------------------------- 실행
def build(gen_or_none, site_df, index, sets):
    fa17 = R17["wa"].assign(round=17); fb17 = R17["wb"].assign(round=17)
    d = B.features(gen_or_none, site_df, fa17[["wa_station", "round", "ts"] + B.WA_COLS],
                   fb17[["wb_station", "round", "ts"] + B.WB_COLS], index, 17)
    extra = []
    for s in sets: extra += FEATURE_SETS[s](d)
    return d, extra


OBJ = "regression"   # --obj l1 로 손실만 교체


def fit_lgb(X, y, trees, seed):
    m = lgb.LGBMRegressor(objective=OBJ, n_estimators=trees, learning_rate=0.06, num_leaves=127, min_child_samples=200, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=-1, random_state=seed)
    return m.fit(X.astype("float32"), y.astype("float32"))


# ---- 9라운드: 그룹 단위 편향 보정. 계수는 학습기간 마지막 1년(검증 직전)의 OOF 예측으로만 추정
def wmedian(v, w):
    o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2)])


def kst(ts):
    ts = pd.to_datetime(ts)
    return ts.dt.tz_localize("Asia/Seoul") if ts.dt.tz is None else ts.dt.tz_convert("Asia/Seoul")


def bias_frame(df):
    """그룹·시각 프레임(pred, cs[, energy]) → 보정용 키(hour, 시각 맑음도 c, 일 맑음도 dc). 모두 KST 기준"""
    df = df.copy(); df["hour"] = kst(df.ts).dt.hour
    df["c"] = np.where(df.cs > 0, df.pred / df.cs.clip(lower=1e-9), np.nan)
    df["date"] = (kst(df.ts) - H).dt.floor("D")
    g = df.groupby(["group", "date"])[["pred", "cs"]].transform("sum")
    df["dc"] = g.pred / g.cs.clip(lower=1e-9)
    return df


def fit_bias(oof, nb=5):
    """L1 최적 배율 = y/p 의 가중 중앙값 (가중 = SMP·k·p). 낮 시간(p>0)만"""
    o = oof[(oof.pred > 0) & (oof.cs > 0)]
    w = (o.smp.clip(lower=0) * o.k * o.pred).to_numpy(); r = (o.energy / o.pred).to_numpy()
    res = {"all": wmedian(r, w)}
    res["hour"] = {h: wmedian(r[o.hour.to_numpy() == h], w[o.hour.to_numpy() == h]) for h in sorted(o.hour.unique())}
    for key in ("c", "dc"):
        edges = np.quantile(o[key], np.linspace(0, 1, nb + 1)[1:-1]); b = np.digitize(o[key], edges)
        res[key] = (edges, [wmedian(r[b == i], w[b == i]) for i in range(nb)])
    return res


def apply_bias(f, res, kind):
    if kind == "all": a = np.full(len(f), res["all"])
    elif kind == "hour": a = f.hour.map(res["hour"]).fillna(1.0).to_numpy()
    else:
        edges, vals = res[kind]; a = np.asarray(vals)[np.digitize(f[kind].fillna(0), edges)]
    return np.where(f.pred > 0, f.pred * a, 0.0)


def group_sum(t, grp_map, kwh):
    t = t.assign(kwh=kwh, cs=np.clip(t.cosz.to_numpy(), 0, None) * t.cap.to_numpy(), group=t.site_id.map(grp_map))
    cols = ["kwh", "cs"] + (["energy"] if "energy" in t else [])
    return t.groupby(["group", "ts"], as_index=False)[cols].sum().rename(columns={"kwh": "pred"})


def main():
    global CAPW, OBJ
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("--name", default=None)
    ap.add_argument("--trees", type=int, default=100); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--noB", action="store_true", help="B사(wb_*) 피처를 모두 제외")
    ap.add_argument("--shiftB", type=int, default=0, help="B사 모든 변수를 N시간 전 값으로 교체 (1 = 1시간 당겨 정렬)")
    ap.add_argument("--lagmap", action="store_true", help="학습기간에서 변수별 최적 시차를 정해 적용")
    ap.add_argument("--capw", action="store_true", help="전국 평균(*_reg)을 관측소 용량 가중으로")
    ap.add_argument("--bias", action="store_true", help="그룹 편향 보정(all/hour/c/dc) 변형도 같이 채점 (학습기간 마지막 1년 OOF로 추정)")
    ap.add_argument("--obj", default="regression", help="LightGBM objective (l1 = 손실만 L1로)")
    a = ap.parse_args(); CAPW = a.capw; OBJ = a.obj
    if a.shiftB:
        realign({c: -a.shiftB for c in ALLB}); log(f"B사 전 변수 {a.shiftB}시간 정렬")
    if a.lagmap:
        lm, tb = learn_lags(VS); realign(lm); log(f"변수별 시차(학습기간 결정): {lm}")
    sets = [s for s in a.spec.split("+") if s != "base"]
    S = sites[["site_id", "current_group", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]]
    gen = pd.read_parquet(f"{DATA}/train/generation.parquet"); gen["ts"] = pd.to_datetime(gen.ts); gen = gen[gen.ts < VS]
    d, extra = build(gen, S, None, sets); d = d[d.elev > 0]
    F = B.FEATS + extra
    if a.noB:
        F = [c for c in F if not c.startswith("wb_")]; extra = [c for c in extra if not c.startswith("wb_")]
    log(f"학습 {d.shape[0]:,}행, 피처 {len(F)}개 (+{extra})")
    vs = pd.read_csv(f"{V}/val_sites.csv")[S.columns]
    idx = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(f"{V}/val_smp.csv").ts)).tz_convert("Asia/Seoul")
    t, _ = build(None, vs, idx, sets)
    X, y = d[F], (d.energy/d.cap).clip(0, 1.2)
    if a.bias:   # OOF: 검증 직전 1년을 떼고 학습 → 그 1년 예측
        OS = VS - pd.DateOffset(years=1); tr = (d.ts < OS).to_numpy()
        po = np.mean([fit_lgb(X[tr], y[tr], a.trees, a.seed0+sd).predict(X[~tr].astype("float32")) for sd in range(a.seeds)], 0)
        o = d.loc[~tr, ["site_id", "ts", "cosz", "cap", "energy"]]
        oof = group_sum(o, S.set_index("site_id").current_group.map({"A": "G1", "B": "G2"}), np.clip(po, 0, None) * o.cap.to_numpy())
        smp = pd.read_csv(f"{DATA}/train/smp.csv"); smp["ts"] = pd.to_datetime(smp.ts)
        oof = bias_frame(oof.merge(smp[["ts", "smp"]], on="ts"))
        oof["k"] = np.where(oof.hour.between(11, 15), 3, 1)
        res = fit_bias(oof)
        log(f"OOF {OS.date()}~ 보정계수: all={res['all']:.3f} hour={ {h: round(v, 3) for h, v in res['hour'].items()} } "
            f"c={[round(v, 3) for v in res['c'][1]]} dc={[round(v, 3) for v in res['dc'][1]]}")
    preds = []
    for seed in range(a.seeds):
        m = fit_lgb(X, y, a.trees, a.seed0+seed)
        preds.append(np.where(t.elev.to_numpy() > 0, m.predict(t[F].astype("float32")), 0.0))
    grp = vs.set_index("site_id").current_group.map({"A": "G1", "B": "G2"})
    f = group_sum(t, grp, np.clip(np.mean(preds, 0), 0, None)*t.cap.to_numpy())
    tag = ("_noB" if a.noB else "") + (f"_shiftB{a.shiftB}" if a.shiftB else "") + ("_lagmap" if a.lagmap else "") + ("_capw" if a.capw else "") + ("_" + a.obj if a.obj != "regression" else "")
    od = os.path.join(HERE, "runs", os.path.basename(V) + "_" + a.spec + tag + f"_s{a.seed0}"); os.makedirs(od, exist_ok=True)
    grp.rename("group").reset_index().to_csv(f"{od}/composition.csv", index=False)
    imp = pd.Series(m.booster_.feature_importance("gain"), index=F); imp = (imp/imp.sum()*100).sort_values(ascending=False)
    imp.round(2).to_csv(f"{od}/importance.csv")
    variants = {"": f.pred.to_numpy()}
    if a.bias:
        fb = bias_frame(f)
        for kind in ("all", "hour", "c", "dc"): variants[f"_bias{kind}"] = apply_bias(fb, res, kind)
    for suf, v in variants.items():
        out = f[["group", "ts"]].assign(forecast_kwh=v)
        out["ts"] = kst(out.ts).dt.strftime("%Y-%m-%d %H:%M:%S+09:00")
        out.to_csv(f"{od}/forecast{suf}.csv", index=False)
        log(f"채점{suf or ' (보정 없음)'}:")
        cmd = [sys.executable, os.path.join(S0, "scoring_val.py"), "--composition", f"{od}/composition.csv", "--forecast", f"{od}/forecast{suf}.csv"]
        if a.name:
            cmd += ["--name", a.name + suf]
        subprocess.run(cmd)
    print("새 피처 중요도(%):", imp[extra].round(2).to_dict() if extra else "-")


if __name__ == "__main__":
    main()

import sys, json, numpy as np, pandas as pd
import jh_core as jc
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
T = jc.TARGET
cfg = json.load(open("frozen_config.json", encoding="utf-8"))
SEEDS = cfg["seeds"]
FA = ["시간", "요일", "월", "생산량", "계획_전1h", "계획_후1h", "일계획합", "계획가동상태", "기온", "일최고기온", "습도", "시간당강수량", "가동상태래그", "A_plan_lead_max"]
FB = ["시간", "월", "생산량", "계획_전1h", "계획_후1h", "일계획합", "계획가동상태", "기온", "일최고기온", "습도", "풍속", "시간당강수량", "전력_1h전", "전력_2h전"]
df, u, cd = jc.prepare(jc.add_candidates)
def ens(h, feats, model, period, seeds=SEEDS):
    out = []
    for ws, we in jc.weeks(period):
        cut = ws - pd.Timedelta(hours=1) if h == "A" else ws
        tr = u[(u.ts < cut) & (~u.date.isin(cd))]; te = u[(u.ts >= ws) & (u.ts < we)].copy()
        if model == "RF":
            te["pred"] = RandomForestRegressor(random_state=42, **jc.RF_PARAMS).fit(tr[feats].fillna(-1), tr[T]).predict(te[feats].fillna(-1))
        else:
            te["pred"] = np.mean([jc.fit_predict(model, tr, te, feats, s) for s in seeds], axis=0)
        out.append(te)
    return pd.concat(out)
def rp(g):
    pk = g[T] >= 180; al = g["pred"] >= 180
    return (al & pk).sum() / max(pk.sum(), 1), (al & pk).sum() / max(al.sum(), 1)
rows, preds = [], {}
for period in ["select", "final"]:
    base = pd.concat([u[(u.ts >= ws) & (u.ts < we)] for ws, we in jc.weeks(period)]).copy()
    lag7 = df.set_index("ts")["최대15분_래그용"]
    cands = {
        ("A", "기준선: 전주 같은 시각"): base.assign(pred=lag7.reindex(base.ts - pd.Timedelta(days=7)).values),
        ("B", "기준선: 1시간 전 값 그대로"): base.assign(pred=base["전력_1h전"]),
        ("A", "RandomForest"): ens("A", FA, "RF", period),
        ("A", "LightGBM 점 예측"): ens("A", FA, "LightGBM", period),
        ("A", "LightGBM 피크형 (최종)"): ens("A", cfg["A"]["피처"], "LGB_Q65", period),
        ("B", "RandomForest"): ens("B", FB, "RF", period),
        ("B", "LightGBM 점 예측 (경보용)"): ens("B", FB, "LightGBM", period),
        ("B", "LightGBM 피크형"): ens("B", cfg["B"]["피처"], "LGB_PeakW_Q65", period),
    }
    for (h, name), g in cands.items():
        g = g[~g.date.isin(cd)].dropna(subset=["pred"])
        m = jc.metrics(g); r, p = rp(g)
        rows.append({"구간": period, "시점": h, "모델": name, "MAE": m["MAE"], "피크MAE": m["피크MAE"], "과소예측피크": m["과소예측피크"], "RMSE": m["RMSE"], "피크Recall": r, "피크Precision": p, "시간수": m["시간수"], "피크시간수": m["피크시간수"]})
        preds[(period, h, name)] = g[["ts", "date", "시간", T, "pred", "생산량", "일최고기온", "요일", "직전가동간격"]]
    print(period, "done", flush=True)
R = pd.DataFrame(rows).round(3); R.to_csv("model_compare_v3.csv", index=False, encoding="utf-8-sig"); pd.to_pickle(preds, "preds_v3.pkl")
print(R.to_string())
# SHAP: 최종 구간 첫 주 모델 (8/30 이전 학습)
ws = pd.Timestamp("2021-08-30"); te = u[u.ts >= ws]; sh = {}
for key, h, feats, model in [("A_final", "A", cfg["A"]["피처"], "LGB_Q65"), ("B_main", "B", FB, "LightGBM")]:
    cut = ws - pd.Timedelta(hours=1) if h == "A" else ws
    tr = u[(u.ts < cut) & (~u.date.isin(cd))]
    params = dict(jc.LGB_PARAMS, objective="quantile", alpha=0.65) if model == "LGB_Q65" else dict(jc.LGB_PARAMS)
    Cs = [lgb.LGBMRegressor(random_state=s, **params).fit(tr[feats], tr[T]).booster_.predict(te[feats], pred_contrib=True)[:, :-1] for s in SEEDS]
    C = np.mean(Cs, axis=0)
    imp = pd.Series(np.abs(C).mean(0), index=feats).sort_values(ascending=False)
    pkm = pd.Series(C[(te[T] >= 180).values].mean(0), index=feats)
    sh[key] = (imp, pkm); print(key, imp.head(8).round(2).to_dict()); print("  피크시간", pkm.sort_values(ascending=False).head(6).round(2).to_dict())
pd.to_pickle(sh, "shap_v3.pkl")

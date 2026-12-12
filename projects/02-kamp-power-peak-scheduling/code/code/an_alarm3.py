# B 당일 경보 규칙 재평가 (재호 v3 전처리·3시드 평균 앙상블 기준)
import sys, json, numpy as np, pandas as pd
import jh_core as jc
T = jc.TARGET
cfg = json.load(open("frozen_config.json", encoding="utf-8"))
FB_MAIN = ["시간", "월", "생산량", "계획_전1h", "계획_후1h", "일계획합", "계획가동상태", "기온", "일최고기온", "습도", "풍속", "시간당강수량", "전력_1h전", "전력_2h전"]
FB_JH = cfg["B"]["피처"]
df, u, cd = jc.prepare(jc.add_candidates)
def wk(period):
    if period == "warm+select":
        return [(s, s + pd.Timedelta(days=7)) for s in pd.date_range("2021-06-07", "2021-08-29", freq="W-MON")]
    return jc.weeks(period)
def ens(feats, model, period):
    out = []
    for ws, we in wk(period):
        tr = u[(u.ts < ws) & (~u.date.isin(cd))]; te = u[(u.ts >= ws) & (u.ts < we)].copy()
        te["pred"] = np.mean([jc.fit_predict(model, tr, te, feats, s) for s in cfg["seeds"]], axis=0); out.append(te)
    return pd.concat(out)
def band(h): return np.select([h <= 7, h <= 11, h == 12, h <= 17], [0, 1, 2, 3], 4)
def conformal(g):
    g = g.copy(); g["res"] = g[T] - g["pred"]; g["대"] = band(g["시간"].values); g["상한"] = np.nan
    for ws, we in wk("warm+select") + wk("final"):
        hist = g[(g.ts < ws) & (g.ts >= ws - pd.Timedelta(days=28)) & (~g.date.isin(cd))]   # 복사본 날 잔차 제외
        if len(hist) < 100: continue
        q0 = np.quantile(hist.res, 0.9); m = (g.ts >= ws) & (g.ts < we)
        for b in range(5):
            hb = hist[hist["대"] == b].res; q = np.quantile(hb, 0.9) if len(hb) >= 15 else q0
            mm = m & (g["대"] == b); g.loc[mm, "상한"] = g.loc[mm, "pred"] + q
    return g
def score(al, y):
    pk = y >= 180; tp = (al & pk).sum(); fp = (al & ~pk).sum(); fn = (~al & pk).sum()
    r = tp / max(tp + fn, 1); p = tp / max(tp + fp, 1)
    return dict(피크수=int(pk.sum()), 잡은피크=int(tp), 놓친피크=int(fn), 헛경보=int(fp), Recall=round(r, 3), Precision=round(p, 3), F2=round(5 * p * r / max(4 * p + r, 1e-9), 3))
gm = conformal(pd.concat([ens(FB_MAIN, "LightGBM", "warm+select"), ens(FB_MAIN, "LightGBM", "final")]))
gj = pd.concat([ens(FB_JH, "LGB_PeakW_Q65", "select"), ens(FB_JH, "LGB_PeakW_Q65", "final")]).set_index("ts")["pred"]
rows = []
for period, (a, b) in [("select", ("2021-07-05", "2021-08-30")), ("final", ("2021-08-30", "2021-09-15"))]:
    s = gm[(gm.ts >= a) & (gm.ts < b) & (~gm.date.isin(cd))]
    nd = s.ts.dt.normalize().nunique(); jp = gj.reindex(s.ts).values
    rules = {f"주모델 + 여유 {m}kW": (s["pred"] + m >= 180).values for m in [0, 3, 5, 8, 10]}
    rules["주모델 + 컨포멀 90% 상한"] = (s["상한"] >= 180).values
    rules["피크형 모델(재호 v3)"] = jp >= 180
    rules["피크형 모델 + 여유 3kW"] = jp + 3 >= 180
    for name, al in rules.items():
        r = score(al, s[T].values); r.update(구간=period, 규칙=name, 헛경보_일평균=round(r["헛경보"] / nd, 2)); rows.append(r)
R = pd.DataFrame(rows); R.to_csv("alarm_compare_v3.csv", index=False, encoding="utf-8-sig")
print(R[["구간", "규칙", "잡은피크", "놓친피크", "헛경보", "헛경보_일평균", "Recall", "Precision", "F2"]].to_string())
gm.to_pickle("alarm_main_v3.pkl"); gj.to_pickle("alarm_jh_v3.pkl")

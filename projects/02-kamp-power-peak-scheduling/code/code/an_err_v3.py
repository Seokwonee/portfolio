# an_v3.py 실행 후: 선택+테스트 기간 오차를 시간대·생산량·피크여부·요일별로 집계 → err_v3.pkl (figs_v3.py 그림 F5용)
import numpy as np, pandas as pd
T = "최대15분"
P = pd.read_pickle("preds_v3.pkl")
out = {}
for h, name in [("A", "LightGBM 피크형 (최종)"), ("A", "LightGBM 점 예측"), ("B", "LightGBM 점 예측 (경보용)")]:
    g = pd.concat([P[("select", h, name)], P[("final", h, name)]]).copy()
    g["e"] = g[T] - g["pred"]; g["ae"] = g["e"].abs()
    g["시간대"] = pd.cut(g["시간"], [-1, 6, 7, 11, 12, 16, 19, 23], labels=["0-6시", "7시(기동)", "8-11시", "12시(점심)", "13-16시", "17-19시(전환)", "20-23시"])
    g["생산량구간"] = pd.cut(g["생산량"], [-1, 0, 500, 1500, 1e9], labels=["0", "1-500", "500-1500", "1500+"])
    g["피크여부"] = np.where(g[T] >= 180, "실제≥180", "<180")
    g["요일구분"] = np.where(g["요일"] == 5, "토", np.where(g["요일"] == 6, "일", "평일"))
    rows = []
    for col in ["시간대", "생산량구간", "피크여부", "요일구분"]:
        for k, x in g.groupby(col, observed=True):
            rows.append({"구분": col, "값": str(k), "시간수": len(x), "MAE": x["ae"].mean(),
                         "평균오차": x["e"].mean(), "과소20이상%": 100 * (x["e"] >= 20).mean()})
    out[(h, name)] = (pd.DataFrame(rows).round(2), g)
    print(h, name); print(out[(h, name)][0].to_string(index=False))
pd.to_pickle(out, "err_v3.pkl")

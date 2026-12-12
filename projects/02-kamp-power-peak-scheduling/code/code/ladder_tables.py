# -*- coding: utf-8 -*-
"""ladder_tables.py — run_ladder.py 일별 결과로 보고서 표 생성 (복사본 날 7/30 제외)
출력(results/A_tariff/): ladder_vs_base_select.csv, ladder_split.csv, ladder_tariff_table.csv
"""
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
COPY_DAYS = {"2021-07-30"}          # 복사본 날: 전력값이 다른 날의 복제 → 실측 아님
r = pd.read_csv(RES / "A_tariff" / "ladder_daily.csv")
r = r[~r["날짜"].isin(COPY_DAYS)].rename(columns={"T": "TT"})
r["날짜"] = pd.to_datetime(r["날짜"])
base = pd.concat([pd.read_csv(RES / "A_methods" / "compare_select.csv").query("기법=='Beam Search'"),
                  pd.read_csv(RES / "A_methods" / "final_week_summary.csv")])
base["날짜"] = pd.to_datetime(base["날짜"]); base = base.set_index("날짜")
ex = lambda s, T: (int((s > T).sum()), round(float((s - T).clip(lower=0).sum()), 1))

# 1) 선택 주: 원래 / 기존안(하루 최대 최소화) / 요금연동안(δ=20)
sel = r[r["날짜"] <= "2021-08-29"]; rows = []
for T in [200, 205, 210, 215]:
    x = sel[(sel.TT == T) & (sel.delta == 20)].set_index("날짜")
    b = base["실측보정_이후최대"].reindex(x.index).fillna(x["실측최대"])
    o, bb, t = ex(x["실측최대"], T), ex(b, T), ex(x["실측보정최대"], T)
    rows.append(dict(T=T, 원래_일=o[0], 원래_kW=o[1], 기존_일=bb[0], 기존_kW=bb[1], 요금_일=t[0], 요금_kW=t[1],
                     요금_발동=int(x["발동"].sum()), 요금_이동=round(float(x.loc[x["발동"] == 1, "이동_pct"].mean()), 1),
                     기존_발동=int(base["실측보정_이후최대"].reindex(x.index).notna().sum())))
pd.DataFrame(rows).to_csv(RES / "A_tariff" / "ladder_vs_base_select.csv", index=False, encoding="utf-8-sig")

# 2) 선택/최종 분리
rows = []
for per, (a, b_) in {"select": ("2021-07-05", "2021-08-29"), "final": ("2021-08-30", "2021-09-14")}.items():
    for (T, d), x in r[(r["날짜"] >= a) & (r["날짜"] <= b_)].groupby(["TT", "delta"]):
        o, t = ex(x["실측최대"], T), ex(x["실측보정최대"], T)
        rows.append(dict(구간=per, T=T, delta=d, 발동일=int(x["발동"].sum()), 초과일_전=o[0], 초과일_후=t[0],
                         초과kW_전=o[1], 초과kW_후=t[1]))
pd.DataFrame(rows).to_csv(RES / "A_tariff" / "ladder_split.csv", index=False, encoding="utf-8-sig")

# 3) 요금적용전력 표 (7/5~9/14 전체, δ=20, R=222)
rows = []
for T in [215, 210, 205, 200]:
    x = r[(r.TT == T) & (r.delta == 20)]
    o, t = ex(x["실측최대"], T), ex(x["실측보정최대"], T)
    rows.append(dict(T=T, 전_요금적용전력=max(222, x["실측최대"].max()), 후_요금적용전력=round(max(222, x["실측보정최대"].max()), 1),
                     기간최대_후=round(float(x["실측보정최대"].max()), 1), 초과일_전=o[0], 초과일_후=t[0]))
pd.DataFrame(rows).to_csv(RES / "A_tariff" / "ladder_tariff_table.csv", index=False, encoding="utf-8-sig")
for f in ["ladder_vs_base_select", "ladder_split", "ladder_tariff_table"]:
    print(f); print(pd.read_csv(RES / "A_tariff" / f"{f}.csv").to_string(index=False))

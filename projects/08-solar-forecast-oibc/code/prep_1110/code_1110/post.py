"""사후 단계 실험: 배정 최적화 · 주말/공휴일 보정 · 앙상블. 모두 '검증 직전 1년' OOF 로만 결정 → 검증 연도로 채점.

    python post.py oof best           # 연도별 OOF 예측 생성 (학습: 검증시작-1년 이전, 예측: 직전 1년) → preds/oof_<cfg>_<tag>.parquet
    python post.py comp best          # OOF 잔차로 G1/G2 배정 탐색 → 검증 연도 채점 (예측은 preds/<cfg>_<tag>_<sg>.npy)
    python post.py offday best        # 봄·10월 주말·공휴일 한낮 배율 (OOF로 추정) → 검증 연도 채점
    python post.py blend best,site,...  # 저장된 검증 예측들의 단순 평균 → 채점
"""
import json, os, sys
import numpy as np, pandas as pd
import exp
from exp import PRESETS, DEF, SEEDS, YEARS, PRED, CACHE, log, score, fit_predict, site_feats, add_site_feats

MINCAP = {"y1": None, "y2": None}


def load():
    tr, V = exp.load_frames()
    for tag, v in YEARS.items():
        MINCAP[tag] = json.load(open(os.path.join(exp.S0, v, "val_config.json")))["min_group_cap_kw"]
    return tr, V


def oof(cfgname, tr, V):
    p = PRESETS[cfgname]; c = {**DEF, **p["c"]}
    for tag, Y in V.items():
        end = Y["start"]; os_ = end - pd.DateOffset(years=1)
        a = tr[tr.ts < os_]; b = tr[(tr.ts >= os_) & (tr.ts < end) & tr.site_id.isin(Y["sites"].site_id) & tr.energy.notna()]
        if p["site"]:
            sf = site_feats(a, os_); a = add_site_feats(a, sf); b = add_site_feats(b, sf)
        pr, _ = fit_predict(a, b, p["feats"], c, SEEDS["a"], os_)
        out = b[["site_id", "ts", "cap", "energy", "hour"]].assign(pred=np.clip(pr, 0, None) * b.cap.to_numpy())
        out.to_parquet(f"{PRED}/oof_{cfgname}_{tag}.parquet"); log(f"oof {cfgname} {tag}: {len(out):,}행 ({os_.date()}~{end.date()})")


def smp_k(ts):
    s = pd.read_csv(f"{exp.HERE}/../data/train/smp.csv"); s["ts"] = exp.kst(s.ts); s = s.set_index("ts")
    sm = s.smp.reindex(ts).to_numpy()
    h = ts.hour; k = np.where((h >= 11) & (h <= 15), 3, 1)
    return np.nan_to_num(sm), k


# ---------------------------------------------------------------- 배정 최적화 (지역 탐색)
def comp_search(o, sites, cap_min, comp0, iters=6, seed=0):
    """o: OOF (site_id, ts, pred, energy). 비용 = Σ SMP·k·(|ΣG1 잔차| + |ΣG2 잔차|). 한 개씩 옮기기 + 맞바꾸기"""
    R = o.assign(r=o.pred - o.energy).pivot_table(index="ts", columns="site_id", values="r", aggfunc="sum").fillna(0.0)
    ts = R.index; w = np.multiply(*smp_k(ts)).astype(float)
    S = list(R.columns); M = R.to_numpy().T                 # (사이트, 시각)
    cap = sites.set_index("site_id").capacity_kw.reindex(S).to_numpy()
    g = np.array([1 if comp0.get(s) == "G2" else 0 for s in S])
    R1 = M[g == 0].sum(0); R2 = M[g == 1].sum(0)
    cost = lambda a, b: float((w * (np.abs(a) + np.abs(b))).sum())
    best = cost(R1, R2); c0 = best
    capg = [cap[g == 0].sum(), cap[g == 1].sum()]
    # OOF 잔차가 없는 발전소도 원래 그룹에 그대로 있으므로 용량에 포함
    allcap = sites.set_index("site_id").capacity_kw
    for s_, gr in comp0.items():
        if s_ not in R.columns and s_ in allcap.index: capg[1 if gr == "G2" else 0] += allcap[s_]
    rng = np.random.default_rng(seed)
    for it in range(iters):
        improved = False
        for i in rng.permutation(len(S)):
            src = g[i]; dst = 1 - src
            if capg[src] - cap[i] < cap_min: continue
            a = R1 - M[i] if src == 0 else R1 + M[i]; b = R2 + M[i] if src == 0 else R2 - M[i]
            cc = cost(a, b)
            if cc < best - 1e-6:
                best, R1, R2 = cc, a, b; g[i] = dst; capg[src] -= cap[i]; capg[dst] += cap[i]; improved = True
        if not improved: break
    comp = pd.Series(np.where(g == 1, "G2", "G1"), index=S)
    return comp, c0, best


def run_comp(cfgname, tr, V, sites_all):
    for tag, Y in V.items():
        o = pd.read_parquet(f"{PRED}/oof_{cfgname}_{tag}.parquet")
        comp0 = Y["comp"].to_dict()
        comp, c0, c1 = comp_search(o, Y["sites"], MINCAP[tag], comp0)
        full = Y["comp"].copy(); full.loc[comp.index] = comp.values
        moved = int((full != Y["comp"]).sum())
        res = []
        for sg in SEEDS:
            p = np.load(f"{PRED}/{cfgname}_{tag}_{sg}.npy")
            res.append((score(Y, p)[0], score(Y, p, comp=full)[0]))
        b0 = np.mean([r[0] for r in res]); b1 = np.mean([r[1] for r in res])
        log(f"comp {cfgname} {tag}: OOF 비용 {c0/1e6:.2f}M→{c1/1e6:.2f}M ({(c1/c0-1)*100:+.1f}%), 이동 {moved}개소 | 검증 {b0:.2f} → {b1:.2f} ({b1-b0:+.2f})")
        full.to_csv(f"{PRED}/comp_{cfgname}_{tag}.csv")


# ---------------------------------------------------------------- 봄·10월 주말·공휴일 한낮 배율
def offday_mask(df):
    import holidays
    kr = holidays.KR(years=range(2020, 2028))
    day = (df.ts - pd.Timedelta(hours=1)).dt.date
    off = np.array([(d.weekday() >= 5) or (d in kr) for d in day])
    m = df.ts.dt.month.isin([3, 4, 5, 10]).to_numpy(); h = df.hour.between(10, 16).to_numpy()
    return off & m & h, (~off) & m & h


def run_offday(cfgname, tr, V, wkend_only=False):
    for tag, Y in V.items():
        o = pd.read_parquet(f"{PRED}/oof_{cfgname}_{tag}.parquet")
        mo, mw = offday_mask(o)
        if wkend_only:
            day = (o.ts - pd.Timedelta(hours=1)).dt.dayofweek.to_numpy(); mo = mo & (day >= 5)
        r_off = o.energy[mo].sum() / o.pred[mo].sum(); r_wd = o.energy[mw].sum() / o.pred[mw].sum()
        f = Y["f"]; vo, vw = offday_mask(f)
        if wkend_only:
            vday = (f.ts - pd.Timedelta(hours=1)).dt.dayofweek.to_numpy(); vo = vo & (vday >= 5)
        mult = np.ones(len(f)); mult[vo] = r_off / r_wd          # 평일 대비 상대 배율만 적용
        res = []
        for sg in SEEDS:
            p = np.load(f"{PRED}/{cfgname}_{tag}_{sg}.npy"); res.append((score(Y, p)[0], score(Y, p * mult)[0]))
        b0 = np.mean([r[0] for r in res]); b1 = np.mean([r[1] for r in res])
        log(f"offday{'(주말만)' if wkend_only else ''} {cfgname} {tag}: OOF 휴일 {r_off:.3f} / 평일 {r_wd:.3f} → 배율 {r_off/r_wd:.3f} | 검증 {b0:.2f} → {b1:.2f} ({b1-b0:+.2f})")


# ---------------------------------------------------------------- 앙상블 (단순 평균)
def run_blend(names, V, weights=None):
    names = names.split(","); w = np.ones(len(names)) / len(names) if weights is None else np.asarray(weights)
    out = {}
    for tag, Y in V.items():
        sc = []
        for sg in SEEDS:
            p = sum(wi * np.load(f"{PRED}/{n}_{tag}_{sg}.npy") for wi, n in zip(w, names)); sc.append(score(Y, p)[0])
        out[tag] = np.mean(sc)
    log(f"blend {names} w={np.round(w, 2).tolist()}: y1 {out['y1']:.2f}  y2 {out['y2']:.2f}")
    return out


if __name__ == "__main__":
    what = sys.argv[1]; arg = sys.argv[2] if len(sys.argv) > 2 else "best"
    tr, V = load()
    sites_all = pd.read_csv(f"{exp.HERE}/../data/sites.csv")
    if what == "oof": oof(arg, tr, V)
    elif what == "comp": run_comp(arg, tr, V, sites_all)
    elif what == "offday": run_offday(arg, tr, V); run_offday(arg, tr, V, wkend_only=True)
    elif what == "blend": run_blend(arg, V)

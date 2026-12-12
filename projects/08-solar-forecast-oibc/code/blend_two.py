"""(11/11, Claude) 같은 배정의 두 제출(예: 9번과 LDAPS 이어붙인 판)의 forecast 를 가중 평균(기본 0.5/0.5)한다. 새 학습 없음, 대회 원본 데이터 안 읽음.
  python blend_two.py --a 제출_1110/sub_e6shg_plus_comp --b 제출_1110/sub_e9shgl_splice --out 제출_1110/sub_blend_9_ldaps [--w 0.5]
가중치는 검증으로 미리 정한 값을 쓴다(리더보드를 보고 바꾸지 않는다, 공지 2항).
"""
import argparse, hashlib, json, os, shutil, sys
import numpy as np, pandas as pd


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--w", type=float, default=0.5, help="b 의 비중(기본 0.5)")
ap.add_argument("--ref", default="oibc/code_1108/sub_fx_best/forecast.csv", help="총량 비교용 11/5 제출")
a = ap.parse_args()
ca = pd.read_csv(f"{a.a}/composition.csv").sort_values("site_id").reset_index(drop=True)
cb = pd.read_csv(f"{a.b}/composition.csv").sort_values("site_id").reset_index(drop=True)
if not ca.equals(cb): sys.exit("두 composition.csv 가 다름 — 같은 배정끼리만 섞을 수 있음")
A = pd.read_csv(f"{a.a}/forecast.csv"); B = pd.read_csv(f"{a.b}/forecast.csv")
if not A[["group", "ts"]].equals(B[["group", "ts"]]): sys.exit("두 forecast.csv 의 (group, ts) 순서가 다름")
F = A.copy(); F["forecast_kwh"] = (1 - a.w) * A.forecast_kwh.to_numpy() + a.w * B.forecast_kwh.to_numpy()
os.makedirs(a.out, exist_ok=True)
F.to_csv(f"{a.out}/forecast.csv", index=False); shutil.copy(f"{a.a}/composition.csv", f"{a.out}/composition.csv")
ref = pd.read_csv(a.ref).forecast_kwh.sum() if os.path.exists(a.ref) else None
ratio = float(F.forecast_kwh.sum() / ref) if ref else None
ck = {"rows_17520": len(F) == 17520, "finite_nonneg": bool(np.isfinite(F.forecast_kwh).all() and (F.forecast_kwh >= 0).all()),
      "same_composition": True, "total_within_5pct_of_sub_fx_best": bool(ratio is not None and abs(ratio - 1) <= 0.05)}
meta = {"a": os.path.abspath(a.a), "b": os.path.abspath(a.b), "w_b": a.w, "total_vs_sub_fx_best": None if ratio is None else round(ratio, 4),
        "checks": ck, "checks_passed": all(ck.values()), "files": {n: sha(f"{a.out}/{n}") for n in ("composition.csv", "forecast.csv")}}
json.dump(meta, open(f"{a.out}/blend_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: meta[k] for k in ("w_b", "total_vs_sub_fx_best", "checks", "checks_passed")}, ensure_ascii=False, indent=1))
sys.exit(0 if meta["checks_passed"] else 1)

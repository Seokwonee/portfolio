"""(11/12, Claude) 같은 배정의 제출 여러 개를 미리 정한 비중(모델 수 비례 = 모델 균등 평균)으로 평균한다. 새 학습 없음, 대회 원본 데이터 안 읽음.
  python blend_n.py --parts 제출_1110/sub_e6shg_plus_comp:9 제출_1110/sub_e9shgl_splice:9 제출_1112/sub_e10shglx_splice:10 --out 제출_1112/sub_blend_x
비중은 검증 전에 정한 값(모델 수)만 쓴다. 리더보드를 보고 바꾸지 않는다(공지 2항).
"""
import argparse, hashlib, json, os, shutil, sys
import numpy as np, pandas as pd

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ref", default="oibc/code_1108/sub_fx_best/forecast.csv")
a = ap.parse_args()
parts = [(s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in a.parts]
wsum = sum(w for _, w in parts)
c0 = pd.read_csv(f"{parts[0][0]}/composition.csv").sort_values("site_id").reset_index(drop=True)
F = pd.read_csv(f"{parts[0][0]}/forecast.csv"); acc = np.zeros(len(F))
for d, w in parts:
    c = pd.read_csv(f"{d}/composition.csv").sort_values("site_id").reset_index(drop=True)
    if not c.equals(c0): sys.exit(f"composition.csv 가 다름: {d}")
    B = pd.read_csv(f"{d}/forecast.csv")
    if not B[["group", "ts"]].equals(F[["group", "ts"]]): sys.exit(f"(group, ts) 순서가 다름: {d}")
    acc += w / wsum * B.forecast_kwh.to_numpy()
F["forecast_kwh"] = acc
os.makedirs(a.out, exist_ok=True)
F.to_csv(f"{a.out}/forecast.csv", index=False); shutil.copy(f"{parts[0][0]}/composition.csv", f"{a.out}/composition.csv")
ref = pd.read_csv(a.ref).forecast_kwh.sum() if os.path.exists(a.ref) else None
ratio = float(F.forecast_kwh.sum() / ref) if ref else None
ck = {"rows_17520": len(F) == 17520, "finite_nonneg": bool(np.isfinite(acc).all() and (acc >= 0).all()), "same_composition": True,
      "total_within_5pct_of_sub_fx_best": bool(ratio is not None and abs(ratio - 1) <= 0.05)}
meta = {"parts": [{"dir": os.path.abspath(d), "weight": round(w / wsum, 6), "models": w} for d, w in parts],
        "total_vs_sub_fx_best": None if ratio is None else round(ratio, 4), "checks": ck, "checks_passed": all(ck.values()),
        "files": {n: sha(f"{a.out}/{n}") for n in ("composition.csv", "forecast.csv")}}
json.dump(meta, open(f"{a.out}/blend_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(os.path.basename(a.out), "| total:", meta["total_vs_sub_fx_best"], "| checks_passed:", meta["checks_passed"], "| 실패:", [k for k, v in ck.items() if not v])
sys.exit(0 if meta["checks_passed"] else 1)

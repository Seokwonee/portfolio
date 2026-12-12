"""재현 결과 비교: python check_repro.py <원본 results 폴더> <재실행 results 폴더>
두 폴더의 같은 이름 CSV를 셀 단위로 비교(수치는 상대오차 1e-9, 문자열은 완전 일치)."""
import sys, os, glob, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
a,b=sys.argv[1],sys.argv[2]; same=diff=miss=0
for f in sorted(glob.glob(os.path.join(a,"*.csv"))):
    g=os.path.join(b,os.path.basename(f))
    if not os.path.exists(g): print("없음:",os.path.basename(f)); miss+=1; continue
    x=pd.read_csv(f); y=pd.read_csv(g); ok=x.shape==y.shape and list(x.columns)==list(y.columns)
    if ok:
        for c in x.columns:
            if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
                ok&=bool(np.allclose(x[c].values.astype(float),y[c].values.astype(float),rtol=1e-9,atol=1e-12,equal_nan=True))
            else: ok&=bool((x[c].fillna("").astype(str).values==y[c].fillna("").astype(str).values).all())  # 결측끼리는 같다고 봄(pandas 3 문자열형 NaN 대응)
    if ok: same+=1
    else: diff+=1; print("다름:",os.path.basename(f))
print(f"셀 값 동일 {same}개, 다름 {diff}개, 재실행 쪽 없음 {miss}개")

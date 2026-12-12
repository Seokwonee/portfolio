"""TimesFM(또는 다른 외부 모형) 점예측을 v19 정책틀에 넣는 연결 코드.
사용: python tfm_hook.py 결과.csv [모델이름필터] [저장이름]
  예) python tfm_hook.py tfm.csv                      → model 열이 하나면 그대로, 이름 TFM
      python tfm_hook.py tfm.csv timesfm_ctx512 TFM512 → model 열에서 timesfm_ctx512만 골라 T_TFM512로 저장
입력 CSV 형식 (v15 안내 형식과 v19 간단 형식 둘 다 받음)
  필수: origin, h, 그리고 점예측 열 하나(mean 또는 T_pred)
  선택: target_end, q10~q90, model, note  (분위수는 쓰지 않음 → LR과 똑같이 우리 쪽 '표본 밖 보정'을 적용해 공정 비교)
  - origin: 30분 구간 끝 시각. 우리 평가 원점(2026-05-18 00:00 ~ 2026-10-05 11:30, 30분 간격) 밖의 행은 무시
  - h: 1~48 (30분 단위). 정책 평가에는 h=1~48(24시간)이 필요. h가 36 미만이면 경고(04:30 일일계획이 저녁 끼니를 못 봄)
결과: ../results/F2_points.npz 에 T_<저장이름> 추가 (처음 실행 시 원본을 F2_points_noTFM.npz로 보관, 다시 실행하면 그 원본에서 다시 시작)"""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, shutil, numpy as np, pandas as pd
src=sys.argv[1]; mfilter=sys.argv[2] if len(sys.argv)>2 and sys.argv[2]!="-" else None; name=sys.argv[3] if len(sys.argv)>3 else "TFM"
base="../results/F2_points_noTFM.npz" if os.path.exists("../results/F2_points_noTFM.npz") else "../results/F2_points.npz"
Zp=np.load(base,allow_pickle=True); Z={k:Zp[k] for k in Zp.files}
if os.path.exists("../results/F2_points.npz") and base.endswith("noTFM.npz"):   # 이전에 넣은 다른 외부 모형은 유지
    cur=np.load("../results/F2_points.npz",allow_pickle=True)
    for k in cur.files:
        if k not in Z: Z[k]=cur[k]
O=[str(o) for o in Z["origins"]]; pos={o:i for i,o in enumerate(O)}
d=pd.read_csv(src)
if "model" in d.columns:
    ms=d.model.unique()
    if mfilter: d=d[d.model==mfilter]; assert len(d), f"model={mfilter} 행이 없음. 있는 모델: {list(ms)}"
    else: assert len(ms)==1, f"model이 여러 개({list(ms)}) → 두 번째 인자로 하나를 고르세요"
col="T_pred" if "T_pred" in d.columns else ("mean" if "mean" in d.columns else None)
assert col, "점예측 열(T_pred 또는 mean)이 없음"
d["origin"]=pd.to_datetime(d.origin).dt.strftime("%Y-%m-%d %H:%M:%S")
assert d.h.between(1,48).all(), "h는 1~48이어야 함"
assert not d.duplicated(["origin","h"]).any(), "같은 origin·h 중복"
if "target_end" in d.columns:
    te=pd.to_datetime(d.target_end); assert (te==pd.to_datetime(d.origin)+pd.to_timedelta(30*d.h,unit="min")).all(), "target_end = origin + 30분×h 이어야 함"
out=d[~d.origin.isin(pos)]; d=d[d.origin.isin(pos)]
M=np.full((len(O),48),np.nan); M[d.origin.map(pos).values,d.h.values-1]=d[col].values
hmax=int(d.h.max())
print(f"[{name}] 사용 행 {len(d)}, 평가 원점 밖이라 무시한 행 {len(out)}, 최대 h {hmax}")
print(f"[{name}] 채움 비율 {np.isfinite(M).mean():.3f} (LR {np.isfinite(Z['T_LR']).mean():.3f}) · 7/1 이후 원점 채움 {np.isfinite(M[pd.to_datetime(O)>=pd.Timestamp('2026-07-01')]).mean():.3f}")
if hmax<36: print(f"경고: h가 {hmax}까지만 있음. 정책 평가에는 h=1~48이 필요(04:30 계획이 저녁 끼니 노출 3시간까지 봐야 함). 결과가 불리하게 나옴")
if not os.path.exists("../results/F2_points_noTFM.npz"): shutil.copy("../results/F2_points.npz","../results/F2_points_noTFM.npz")
Z[f"T_{name}"]=M; np.savez_compressed("../results/F2_points.npz",**Z); print(f"T_{name} 추가 완료")

"""TimesFM 롤링 예측 생성 스크립트 (우리 형식 CSV를 바로 만든다).

사용 예
  pip install "timesfm[torch]"                     # Python 3.10 이상
  python run_timesfm.py --version 3.0 --context 512 --out tfm_v3_ctx512.csv
  python run_timesfm.py --version 2.5 --context 512 --out tfm_v25_ctx512.csv
  python run_timesfm.py --dry-run --out dry.csv     # 모델 없이 흐름만 시험(지속예측으로 대체)

하는 일
  1) temp_30min_clean.csv(수온 30분 평균, 시각 = 구간 끝)와 origins_v19.csv(원점 6,744개)를 읽는다.
  2) 원점 o마다 '시각 ≤ o'인 값 중 마지막 --context개만 문맥으로 잘라 모델에 넣는다. (o 이후 값은 절대 안 들어감, assert로 확인)
  3) h = 1~48(30분~24시간) 예측을 받아 origin,h,target_end,mean,model,note 형식으로 저장한다.
  4) 문맥 안 빈칸(NaN)은 그대로 넘긴다. TimesFM 패키지가 앞쪽 NaN은 잘라내고 나머지는 선형보간한다
     (끝부분 NaN은 마지막 관측값으로 채워짐). 문맥이 전부 NaN이거나 유효값이 --min-valid 미만이면 그 원점은 건너뛴다.

확인한 패키지 버전: timesfm 3.0.2 (PyPI). API가 바뀌면 load_model()/predict()만 고치면 된다.
라이선스 주의: TimesFM 3.0 가중치는 '비상업·비프로덕션' 전용 라이선스, 2.5 이하는 Apache-2.0.
  대회(학술·비상업) 사용은 비상업 범위로 보이지만, 걱정되면 2.5로 돌리거나 지도교수 확인."""
import argparse, sys, time, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
ap=argparse.ArgumentParser()
ap.add_argument("--version",default="3.0",choices=["3.0","2.5"])
ap.add_argument("--context",type=int,default=512,help="문맥 길이(30분 칸 수). 512 = 약 10.7일")
ap.add_argument("--batch",type=int,default=64)
ap.add_argument("--device",default=None,help="cuda / cpu (기본: 자동)")
ap.add_argument("--min-valid",type=int,default=48,help="문맥 안 유효값 최소 개수")
ap.add_argument("--start",default="2026-05-18 00:00:00")
ap.add_argument("--data",default="temp_30min_clean.csv"); ap.add_argument("--origins",default="origins_v19.csv")
ap.add_argument("--out",required=True); ap.add_argument("--dry-run",action="store_true")
a=ap.parse_args(); H=48
s=pd.read_csv(a.data,parse_dates=["ts_end"]).set_index("ts_end").temp_C.sort_index()
s=s.reindex(pd.date_range(s.index.min(),s.index.max(),freq="30min"))          # 빠진 시각도 NaN 칸으로 (간격 유지)
O=pd.to_datetime(pd.read_csv(a.origins).origin); O=O[O>=pd.Timestamp(a.start)]
idx=s.index; vals=s.values.astype(np.float32)
def load_model():
    if a.dry_run: return None
    if a.version=="3.0":
        from timesfm3 import TimesFM3Forecaster
        return TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch",device=a.device,per_core_batch_size=a.batch)
    import timesfm
    m=timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=a.context,max_horizon=64,per_core_batch_size=a.batch,normalize_inputs=True))
    return m
def predict(m,ctxs):
    """ctxs: 1D float32 배열 리스트 → (n, 48) 점예측"""
    if a.dry_run: return np.stack([np.repeat(c[~np.isnan(c)][-1],H) for c in ctxs])   # 지속예측(흐름 시험용)
    if a.version=="3.0":
        return np.stack([o.forecast[:H] for o in m.predict_batch(ctxs,horizon=H)])
    point,_=m.forecast(horizon=H,inputs=list(ctxs)); return np.asarray(point)[:, :H]
m=load_model(); model_name=("dryrun_persistence" if a.dry_run else f"timesfm{a.version.replace('.','')}_ctx{a.context}")
rows=[]; skipped=0; t0=time.time(); batch_o=[]; batch_c=[]
def flush():
    if not batch_c: return
    P=predict(m,batch_c)
    for o,p in zip(batch_o,P):
        for h in range(1,H+1):
            rows.append((o,h,o+pd.Timedelta(minutes=30*h),float(p[h-1])))
    batch_o.clear(); batch_c.clear()
for k,o in enumerate(O):
    j=idx.searchsorted(o,side="right")              # 시각 ≤ o 인 마지막 칸 다음 위치
    ctx=vals[max(0,j-a.context):j]
    assert j==0 or idx[j-1]<=o, "문맥에 원점 이후 값이 들어감"
    if np.isfinite(ctx).sum()<a.min_valid: skipped+=1; continue
    batch_o.append(o); batch_c.append(ctx)
    if len(batch_c)>=a.batch: flush()
    if k%500==0: print(f"{k}/{len(O)} 원점, {time.time()-t0:.0f}s",flush=True)
flush()
out=pd.DataFrame(rows,columns=["origin","h","target_end","mean"])
out["model"]=model_name; out["note"]=f"ctx={a.context}; NaN은 패키지 선형보간(끝부분은 마지막값); 유효값<{a.min_valid}이면 원점 생략"
for c in ["origin","target_end"]: out[c]=out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
out.to_csv(a.out,index=False,float_format="%.4f")
print(f"저장 {a.out}: 원점 {out.origin.nunique()}개 × h {H}, 건너뛴 원점 {skipped}개, {time.time()-t0:.0f}s")
print(f"다음: python check_forecast.py {a.out} origins_v19.csv")

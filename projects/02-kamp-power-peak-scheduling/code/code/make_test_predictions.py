"""
make_test_predictions.py — 테스트 기간(2021-08-30 ~ 09-14) 예측결과 파일 생성

입력(모두 패키지 안의 결과 파일):
  ../prediction/final_frozen/final_check_pred.csv      A·B 동결 모델 최종 1회 예측 (예측 노트북)
  ../results/B_alarm/01_final_pred_alarm_detail.csv    B 경보 파이프라인 예측·경보 단계
  ../results/A_methods/final_week_plan.csv             A 재배치(기존안) 생산계획
  ../results/AB_closed_loop/final/01_hourly_log.csv    A+B 폐루프(T=210) 생산계획·실측 보정
출력:
  ../predictions/test_predictions.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "predictions" / "test_predictions.csv"


def ts_key(s):
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d %H:%M:%S")


def main():
    f = pd.read_csv(ROOT / "prediction/final_frozen/final_check_pred.csv", encoding="utf-8-sig",
                    usecols=["ts", "pred", "시점", "역할"])
    f = f[f["역할"] == "동결후보"]
    f["ts"] = ts_key(f["ts"])
    A = f[f["시점"] == "A"].set_index("ts")["pred"]
    Bnb = f[f["시점"] == "B"].set_index("ts")["pred"]

    al = pd.read_csv(ROOT / "results/B_alarm/01_final_pred_alarm_detail.csv", encoding="utf-8-sig")
    al["ts"] = ts_key(al["ts"])
    al = al.set_index("ts")

    ab = pd.read_csv(ROOT / "results/AB_closed_loop/final/01_hourly_log.csv", encoding="utf-8-sig")
    ab["ts"] = ts_key(ab["ts"])
    ab = ab.set_index("ts")

    out = pd.DataFrame(index=ab.index)
    out["날짜"] = ab["date"]
    out["시간"] = ab["hour"]
    out["실측_최대15분_kW"] = ab["actual_observed"]
    out["A_전날예측_kW"] = A.reindex(out.index)
    out["B_1시간전예측_kW"] = al["pred"].reindex(out.index)
    # 예측 노트북과 경보 스크립트의 B 예측이 같은지 확인 (같은 동결 모델·같은 환경이면 일치)
    gap = (Bnb.reindex(out.index) - out["B_1시간전예측_kW"]).abs().max()
    assert gap < 1e-6, f"노트북 B 예측과 경보 B 예측이 다름 (최대 {gap:.3f}kW) — requirements 버전 확인"
    out["B_경보"] = al["최종경보"].reindex(out.index)
    out["B_경보단계"] = al["경보등급"].reindex(out.index)
    out["원래_생산계획"] = ab["original_plan"]
    out["A재배치_생산계획_T210"] = ab["A_preventive_plan"]
    out["AB폐루프_최종_생산계획_T210"] = ab["AB_current_plan"]
    out["A재배치_실측보정_kW"] = ab["A_counterfactual_actual"]
    out["AB폐루프_실측보정_kW"] = ab["AB_counterfactual_actual"]
    out["실제피크_180이상"] = out["실측_최대15분_kW"] >= 180
    out = out.reset_index().rename(columns={"ts": "시각"})

    num = out.select_dtypes("float").columns
    out[num] = out[num].round(2)
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    v = out.dropna(subset=["실측_최대15분_kW", "A_전날예측_kW"])
    pk = v["실측_최대15분_kW"] >= 180
    for c in ["A_전날예측_kW", "B_1시간전예측_kW"]:
        e = (v[c] - v["실측_최대15분_kW"]).abs()
        print(f"{c:28s} MAE {e.mean():.3f}  피크MAE {e[pk].mean():.3f}  (n={len(v)}, 피크 {pk.sum()})")
    print("saved:", OUT, out.shape)


if __name__ == "__main__":
    main()

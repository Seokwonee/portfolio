"""v21 한 번에 실행.
  python v21_run.py                         → LR만 (TimesFM 없이)
  python v21_run.py tfm3_rolling24h_v20.csv → TimesFM 연결 후 LR·TFM 나란히
  python v21_run.py 결과.csv 모델명필터 이름 → model 열이 여러 개일 때
하는 일: (예측 배열 없으면 f2_forecasts.py) → tfm_hook.py → calib.py → v21_feed.py
TimesFM이 LR보다 나쁘게 나와도 그대로 보고한다."""
import sys as _sys, os as _os
try: _sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, sys, subprocess
def run(args):
    print("[run]", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-I"] + args, check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
R = "../results/"
if not os.path.exists(R + "F2_points.npz") and not os.path.exists(R + "F2_points_noTFM.npz"): run(["f2_forecasts.py"])
models = ["LR"]
if len(sys.argv) > 1:
    src = os.path.abspath(sys.argv[1]); filt = sys.argv[2] if len(sys.argv) > 2 else "-"; name = sys.argv[3] if len(sys.argv) > 3 else "TFM"
    run(["tfm_hook.py", src, filt, name]); run(["calib.py"]); models.append(name)
elif not os.path.exists(R + "F2_calibrated.npz"): run(["calib.py"])
run(["v21_feed.py", ",".join(models)])
print(f"\n완료 → results/V21_summary.md, V21_feed_main.csv, V21_feed_vs_field.csv, V21_flow_link.csv, figures/V21_frontier.png")

# ============================================================
# 0. 한글 폰트 설정 (전에 잘 되던 버전 그대로)
# ============================================================
import matplotlib as mpl
from matplotlib import font_manager as fm
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

FONT_PATH = "/Users/seokwon/Library/Mobile Documents/com~apple~CloudDocs/대학생활/2학년 2학기/데이터분석입문/팀프로젝트/코드/NanumGothic.ttf"

fm.fontManager.addfont(FONT_PATH)
mpl.rcParams["font.family"] = "NanumGothic"
mpl.rcParams["font.sans-serif"] = ["NanumGothic"]
mpl.rcParams["axes.unicode_minus"] = False

print("CURRENT FONT:", mpl.rcParams["font.family"])

import seaborn as sns
sns.set(font="NanumGothic", rc={"font.family": "NanumGothic"})

# ============================================================
# 1. 기본 라이브러리
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 2. 데이터 로드
# ============================================================
CSV_PATH = "국토안전관리원_건설안전사고사례_전처리완료.csv"

def load_df(path):
    encodings = ["utf-8-sig", "cp949", "euc-kr", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            print(f"\n▶ CSV 로드 시도: encoding = {enc}")
            df_tmp = pd.read_csv(path, encoding=enc)
            print(f"  ✔ 성공 ({enc}), shape = {df_tmp.shape}")
            return df_tmp
        except Exception as e:
            print(f"  ✘ 실패 ({enc}) : {e}")
            last_err = e
    raise last_err

df = load_df(CSV_PATH)
print(df.head(3))

# 날짜 컬럼 처리 (있으면 사용, 없으면 스킵)
date_col_candidates = ["사고일시", "사고일자", "사고_일시"]
date_col = None
for c in date_col_candidates:
    if c in df.columns:
        date_col = c
        break

if date_col:
    if not np.issubdtype(df[date_col].dtype, np.datetime64):
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    # 연도/월/계절이 없으면 생성
    if "사고년" not in df.columns:
        df["사고년"] = df[date_col].dt.year
    if "사고월" not in df.columns:
        df["사고월"] = df[date_col].dt.month

    if "사고계절" not in df.columns:
        def month_to_season(m):
            if m in [3,4,5]:
                return "봄"
            elif m in [6,7,8]:
                return "여름"
            elif m in [9,10,11]:
                return "가을"
            elif m in [12,1,2]:
                return "겨울"
            else:
                return "미상"
        df["사고계절"] = df["사고월"].apply(month_to_season)

    if "사고시간대" not in df.columns:
        # 시간대 정보가 없다면 일단 시간에서 파생
        hour = df[date_col].dt.hour
        def hour_to_slot(h):
            if pd.isna(h):
                return "미상"
            h = int(h)
            if 0 <= h < 6:
                return "심야(0-6시)"
            elif 6 <= h < 12:
                return "오전(6-12시)"
            elif 12 <= h < 18:
                return "오후(12-18시)"
            elif 18 <= h < 24:
                return "야간(18-24시)"
            else:
                return "미상"
        df["사고시간대"] = hour.apply(hour_to_slot)

# ============================================================
# 3. 공통: 저장 폴더 & 유틸 함수
# ============================================================
OUT_DIR_07 = "./fig_07_basic"
OUT_DIR_08 = "./fig_08_pattern"
os.makedirs(OUT_DIR_07, exist_ok=True)
os.makedirs(OUT_DIR_08, exist_ok=True)

def save_show(path, dpi=200):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  ✔ 저장됨 → {path}")
    plt.show()

def barplot_counts(series, title, filename, out_dir, top_n=None, rotate_x=0):
    if top_n:
        counts = series.value_counts().head(top_n)
    else:
        counts = series.value_counts()
    plt.figure(figsize=(10, max(4, len(counts) * 0.4)))
    ax = sns.barplot(x=counts.index, y=counts.values)
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values)*0.01, str(int(v)),
                ha="center", va="bottom", fontsize=9)
    plt.title(title)
    plt.ylabel("사고 건수")
    plt.xlabel("")
    plt.xticks(rotation=rotate_x)
    save_show(os.path.join(out_dir, filename))

def heatmap_crosstab(df, row_col, col_col, title, filename,
                     out_dir, normalize=None, fmt="d"):
    """
    normalize: None, 'row', 'col'
    """
    ct = pd.crosstab(df[row_col], df[col_col])
    if normalize == "row":
        ct = ct.div(ct.sum(axis=1), axis=0) * 100
        fmt = ".1f"
    elif normalize == "col":
        ct = ct.div(ct.sum(axis=0), axis=1) * 100
        fmt = ".1f"

    plt.figure(figsize=(max(6, ct.shape[1]*0.6), max(4, ct.shape[0]*0.5)))
    sns.heatmap(ct, annot=True, fmt=fmt, cmap="Blues")
    plt.title(title)
    plt.ylabel(row_col)
    plt.xlabel(col_col)
    save_show(os.path.join(out_dir, filename))

# ============================================================
# 4. EDA 7번: 전체 분포 / 빈도 / 심각도
# ============================================================

print("\n▶ [7] EDA 핵심 인사이트 (전체 분포/빈도/심각도)")

# 7-1. 인적사고종류(대분류) 분포
acc_major_col = None
for c in ["인적사고종류(대분류)", "사고유형_대분류", "사고유형(대분류)"]:
    if c in df.columns:
        acc_major_col = c
        break

if acc_major_col:
    print(f"  - 인적사고종류(대분류) 컬럼: {acc_major_col}")
    barplot_counts(
        df[acc_major_col],
        title="인적사고종류(대분류) 분포",
        filename="07_01_인적사고종류_대분류_분포.png",
        out_dir=OUT_DIR_07,
        rotate_x=30
    )

# 7-2. 인적사고종류(소분류) TOP10
acc_minor_col = None
for c in ["인적사고종류", "사고유형_소분류", "사고유형(소분류)"]:
    if c in df.columns:
        acc_minor_col = c
        break

if acc_minor_col:
    print(f"  - 인적사고종류(소분류) 컬럼: {acc_minor_col}")
    barplot_counts(
        df[acc_minor_col],
        title="인적사고종류(소분류) TOP10",
        filename="07_02_인적사고종류_소분류_TOP10.png",
        out_dir=OUT_DIR_07,
        top_n=10,
        rotate_x=40
    )

# 7-3. 사고 심각도 / 부상정도 분포
severity_col = None
for c in ["사고심각도_등급", "부상정도_통합", "부상정도", "상해정도"]:
    if c in df.columns:
        severity_col = c
        break

if severity_col:
    print(f"  - 심각도/부상정도 컬럼: {severity_col}")
    barplot_counts(
        df[severity_col],
        title="사고 심각도 분포",
        filename="07_03_사고심각도_분포.png",
        out_dir=OUT_DIR_07,
        rotate_x=0
    )

# 7-4. 시간대별, 요일/주말별 사고
if "사고시간대" in df.columns:
    barplot_counts(
        df["사고시간대"],
        title="시간대별 사고 건수",
        filename="07_04_시간대별_사고건수.png",
        out_dir=OUT_DIR_07,
        rotate_x=15
    )

if "사고계절" in df.columns:
    barplot_counts(
        df["사고계절"],
        title="계절별 사고 건수",
        filename="07_05_계절별_사고건수.png",
        out_dir=OUT_DIR_07
    )

if "주말여부" in df.columns:
    # 주말여부: 0/1 가정
    tmp = df["주말여부"].map({0: "평일", 1: "주말"}).fillna("기타")
    barplot_counts(
        tmp,
        title="주말 vs 평일 사고 건수",
        filename="07_06_주말vs평일_사고건수.png",
        out_dir=OUT_DIR_07
    )

# 7-5. 공종/시설물/위치의 전체 분포
if "공종(대분류)" in df.columns:
    barplot_counts(
        df["공종(대분류)"],
        title="공종(대분류) 분포",
        filename="07_07_공종대분류_분포.png",
        out_dir=OUT_DIR_07,
        rotate_x=30
    )

if "공종(소분류)" in df.columns:
    barplot_counts(
        df["공종(소분류)"],
        title="공종(소분류) TOP10",
        filename="07_08_공종소분류_TOP10.png",
        out_dir=OUT_DIR_07,
        top_n=10,
        rotate_x=40
    )

loc_col = None
for c in ["사고위치_카테고리", "사고위치장소", "사고위치(장소)"]:
    if c in df.columns:
        loc_col = c
        break

if loc_col:
    barplot_counts(
        df[loc_col],
        title="사고위치 분포",
        filename="07_09_사고위치_분포.png",
        out_dir=OUT_DIR_07,
        rotate_x=30
    )

print("🎉 [7] 기본 EDA 완료")

# ============================================================
# 5. EDA 8번: 사고 패턴 심층분석
# ============================================================

print("\n▶ [8] 사고 패턴 심층분석 (교차분석 & 고위험 조합)")

# 8-1. 시간대 × 인적사고종류(대분류) 매트릭스 (열 비율)
if acc_major_col and "사고시간대" in df.columns:
    heatmap_crosstab(
        df, row_col="사고시간대", col_col=acc_major_col,
        title="시간대 × 인적사고종류(대분류) (행 기준 비율, %)",
        filename="08_01_시간대x인적사고종류_행비율.png",
        out_dir=OUT_DIR_08,
        normalize="row"
    )

# 8-2. 계절 × 인적사고종류(대분류)
if acc_major_col and "사고계절" in df.columns:
    heatmap_crosstab(
        df, row_col="사고계절", col_col=acc_major_col,
        title="계절 × 인적사고종류(대분류) (행 기준 비율, %)",
        filename="08_02_계절x인적사고종류_행비율.png",
        out_dir=OUT_DIR_08,
        normalize="row"
    )

# 8-3. 공종(대분류) × 인적사고종류(대분류)
if acc_major_col and "공종(대분류)" in df.columns:
    heatmap_crosstab(
        df, row_col="공종(대분류)", col_col=acc_major_col,
        title="공종(대분류) × 인적사고종류(대분류) (행 기준 비율, %)",
        filename="08_03_공종대분류x인적사고종류_행비율.png",
        out_dir=OUT_DIR_08,
        normalize="row"
    )

# 8-4. 사고위치 × 인적사고종류(대분류)
if acc_major_col and loc_col:
    heatmap_crosstab(
        df, row_col=loc_col, col_col=acc_major_col,
        title="사고위치 × 인적사고종류(대분류) (행 기준 비율, %)",
        filename="08_04_사고위치x인적사고종류_행비율.png",
        out_dir=OUT_DIR_08,
        normalize="row"
    )

# ------------------------------------------------------------
# 8-5. 고위험 조합 Top N (빈도 기준)
# ------------------------------------------------------------
print("\n▶ 8-5. 고위험(빈도 상위) 조합 추출")

# (1) 공종(소분류) × 인적사고종류(대분류)
if acc_major_col and "공종(소분류)" in df.columns:
    combo1 = (
        df.groupby(["공종(소분류)", acc_major_col])
          .size()
          .reset_index(name="사고건수")
          .sort_values("사고건수", ascending=False)
    )
    top10_combo1 = combo1.head(10)
    print("\n[공종(소분류) × 인적사고종류(대분류) Top10]")
    print(top10_combo1)

    # 막대그래프 (조합 이름은 축약)
    top10_combo1["조합"] = top10_combo1["공종(소분류)"] + " / " + top10_combo1[acc_major_col]
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x="조합", y="사고건수", data=top10_combo1)
    for i, v in enumerate(top10_combo1["사고건수"]):
        ax.text(i, v + max(top10_combo1["사고건수"])*0.02, int(v),
                ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=40, ha="right")
    plt.title("공종(소분류) × 인적사고종류(대분류) 고위험 조합 Top10 (사고건수 기준)")
    save_show(os.path.join(OUT_DIR_08, "08_05_공종소분류x인적사고종류_TOP10.png"))

# (2) 사고위치 × 인적사고종류(대분류)
if acc_major_col and loc_col:
    combo2 = (
        df.groupby([loc_col, acc_major_col])
          .size()
          .reset_index(name="사고건수")
          .sort_values("사고건수", ascending=False)
    )
    top10_combo2 = combo2.head(10)
    print("\n[사고위치 × 인적사고종류(대분류) Top10]")
    print(top10_combo2)

    top10_combo2["조합"] = top10_combo2[loc_col] + " / " + top10_combo2[acc_major_col]
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x="조합", y="사고건수", data=top10_combo2)
    for i, v in enumerate(top10_combo2["사고건수"]):
        ax.text(i, v + max(top10_combo2["사고건수"])*0.02, int(v),
                ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=40, ha="right")
    plt.title("사고위치 × 인적사고종류(대분류) 고위험 조합 Top10 (사고건수 기준)")
    save_show(os.path.join(OUT_DIR_08, "08_06_사고위치x인적사고종류_TOP10.png"))

# ------------------------------------------------------------
# 8-6. 심각도(사망·중상 비율) 기준 고위험 조합 (있을 때만)
# ------------------------------------------------------------
if severity_col and acc_major_col and "공종(소분류)" in df.columns:
    print("\n▶ 8-6. 심각도(사망·중상 비율) 기준 고위험 조합")

    sev_str = df[severity_col].astype(str)
    severe_flag = sev_str.str.contains("사망|중상")
    df["_is_severe"] = severe_flag

    grp = (
        df.groupby(["공종(소분류)", acc_major_col])
          .agg(사고건수=("공공_민간", "size"),  # 임의 컬럼 count
               중대사고건수=("_is_severe", "sum"))
          .reset_index()
    )
    grp["중대사고비율(%)"] = grp["중대사고건수"] / grp["사고건수"] * 100
    # 일정 건수 이상만 필터링 (예: 10건 이상)
    grp_filtered = grp[grp["사고건수"] >= 10].sort_values(
        ["중대사고비율(%)", "사고건수"], ascending=[False, False]
    )
    top10_severe = grp_filtered.head(10)
    print("\n[공종(소분류) × 인적사고종류(대분류) 중대사고비율 Top10]")
    print(top10_severe)

    top10_severe["조합"] = top10_severe["공종(소분류)"] + " / " + top10_severe[acc_major_col]
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x="조합", y="중대사고비율(%)", data=top10_severe)
    for i, v in enumerate(top10_severe["중대사고비율(%)"]):
        ax.text(i, v + max(top10_severe["중대사고비율(%)"])*0.02,
                f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=40, ha="right")
    plt.title("공종(소분류) × 인적사고종류(대분류)\n중대사고비율 기준 고위험 조합 Top10")
    plt.ylabel("중대사고비율(%)")
    save_show(os.path.join(OUT_DIR_08, "08_07_공종소분류x인적사고종류_중대사고비율_TOP10.png"))

    # 임시 컬럼 삭제
    df.drop(columns=["_is_severe"], inplace=True)

print("\n🎉 [8] 사고 패턴 심층분석 EDA 완료")
print(f"  - 기본 EDA 그림 폴더: {OUT_DIR_07}")
print(f"  - 패턴 분석 그림 폴더: {OUT_DIR_08}")
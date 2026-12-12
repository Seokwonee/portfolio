import re
from pathlib import Path
from collections import defaultdict
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment

SITE_METADATA = {
    "GNSC": {"site_name": "경남사천", "cultivar": "중만생종(품종정보x)"},
    "GNCN": {"site_name": "경남창녕", "cultivar": "카타마루"},
    "GNGW": {"site_name": "경북군위", "cultivar": "혼마루"},
    "JNMA": {"site_name": "전남무안", "cultivar": "선파워"},
    "JNYM": {"site_name": "전남영암", "cultivar": "카타마루"},
    "JNHP": {"site_name": "전남함평", "cultivar": "카타마루"},
    "JBWJ": {"site_name": "전북완주", "cultivar": "천주황"},
}

OUT_RE = re.compile(r"^(?P<site>[^_]+)_N(?P<rate>\d+)%\s*OUT\.TXT(?:\.TXT)?$", re.IGNORECASE)
SAD_RE = re.compile(r"^(?P<site>[^_]+)_N(?P<rate>\d+)%\s*SAD\.TXT(?:\.TXT)?$", re.IGNORECASE)
YEAR_TAG_RE = re.compile(r"YR=(?P<year>\d{4})\s+YR#=\s*(?P<yrnum>\d+)")
YLD_RE = re.compile(
    r"(?P<crop>[A-Z0-9]+)\s+YLD=\s*(?P<yld>[-+]?\d+(?:\.\d+)?)\/\s*[-+]?\d+(?:\.\d+)?"
    r"\s+BIOM=\s*(?P<biom>[-+]?\d+(?:\.\d+)?)t/ha"
)
STRESS_RE = re.compile(
    r"STRESS DAYS\(BIOMASS\)--\s+WATER=\s*(?P<water>[-+]?\d+(?:\.\d+)?)"
    r"\s+N=\s*(?P<n>[-+]?\d+(?:\.\d+)?)"
    r"\s+P=\s*(?P<p>[-+]?\d+(?:\.\d+)?)"
    r"\s+K=\s*(?P<k>[-+]?\d+(?:\.\d+)?)"
    r"\s+TEMP=\s*(?P<temp>[-+]?\d+(?:\.\d+)?)"
)

THIN_GRAY = Side(style="thin", color="D0D7DE")
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
NOTICE_FILL = PatternFill("solid", fgColor="FFF2CC")
MISSING_FILL = PatternFill("solid", fgColor="FDE9E7")
OK_FILL = PatternFill("solid", fgColor="E2F0D9")

TARGET_YR_NUM = 2

def sanitize_filename(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", text).strip().replace("\n", " ")

def discover_files(base_dir: Path):
    grouped = defaultdict(lambda: defaultdict(dict))
    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        out_match = OUT_RE.match(path.name)
        if out_match:
            site = out_match.group("site").upper()
            rate = int(out_match.group("rate"))
            grouped[site][rate]["OUT"] = path
            continue
        sad_match = SAD_RE.match(path.name)
        if sad_match:
            site = sad_match.group("site").upper()
            rate = int(sad_match.group("rate"))
            grouped[site][rate]["SAD"] = path
    return grouped

def pick_best_out_block(text: str, target_yr_num: int):
    candidates = []
    year_matches = [m for m in YEAR_TAG_RE.finditer(text) if int(m.group("yrnum")) == target_yr_num]
    if year_matches:
        for ym in year_matches:
            start = max(0, ym.start() - 4000)
            end = min(len(text), ym.end() + 4000)
            window = text[start:end]
            for yld_m in YLD_RE.finditer(window):
                for stress_m in STRESS_RE.finditer(window):
                    distance = abs(yld_m.start() - stress_m.start()) + abs((ym.start() - start) - yld_m.start())
                    candidates.append({
                        "year": int(ym.group("year")),
                        "distance": distance,
                        "crop": yld_m.group("crop"),
                        "yld": float(yld_m.group("yld")),
                        "biom": float(yld_m.group("biom")),
                        "water": float(stress_m.group("water")),
                        "n": float(stress_m.group("n")),
                        "temp": float(stress_m.group("temp")),
                    })
        if candidates:
            return sorted(candidates, key=lambda x: x["distance"])[0]
    yld_m = YLD_RE.search(text)
    stress_m = STRESS_RE.search(text)
    if yld_m and stress_m:
        return {
            "year": None,
            "distance": 999999,
            "crop": yld_m.group("crop"),
            "yld": float(yld_m.group("yld")),
            "biom": float(yld_m.group("biom")),
            "water": float(stress_m.group("water")),
            "n": float(stress_m.group("n")),
            "temp": float(stress_m.group("temp")),
        }
    return None

def parse_out_file(path: Path, target_yr_num: int):
    text = path.read_text(encoding="utf-8", errors="ignore")
    return pick_best_out_block(text, target_yr_num)

def parse_sad_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not re.match(r"\s*\d+\s+\d+\s+\d{4}\s+\d+\s+\d+", line):
                continue
            parts = line.split()
            if len(parts) < 39:
                continue
            try:
                year = int(parts[2]); month = int(parts[3]); day = int(parts[4])
                row = {
                    "year": year,
                    "month": month,
                    "day": day,
                    "date": f"{year:04d}-{month:02d}-{day:02d}",
                    "cpnm": parts[5],
                    "hui": float(parts[6]),
                    "lai": float(parts[7]),
                    "unm": float(parts[38]),
                }
                rows.append(row)
            except ValueError:
                continue
    return rows

def parse_sad_file(path: Path, target_yr_num: int):
    rows = parse_sad_rows(path)
    if not rows:
        return None

    years = sorted({r["year"] for r in rows})
    if not years:
        return None

    if 1 <= target_yr_num <= len(years):
        target_year = years[target_yr_num - 1]
    else:
        target_year = years[-1]

    target_rows = [r for r in rows if r["year"] == target_year]
    if not target_rows:
        return None

    # 규칙:
    # target year에서 LAI 값이 들어있는 행들 중
    # "가장 마지막 행"의 LAI를 사용하고,
    # 그 같은 날짜의 UNM을 같이 사용한다.
    lai_rows = [r for r in target_rows if r["lai"] is not None]

    if not lai_rows:
        return None

    chosen = max(lai_rows, key=lambda r: (r["month"], r["day"]))
    chosen["sad_rule"] = "last LAI row in target year"
    return chosen

def style_sheet(ws):
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = Border(bottom=THIN_GRAY)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.border = Border(bottom=THIN_GRAY)
    widths = {"A": 12, "B": 12, "C": 18, "D": 18, "E": 12, "F": 12, "G": 12, "H": 12, "I": 12, "J": 12, "K": 12}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"

def build_site_workbook(site_code: str, rate_map: dict, target_yr_num: int, output_path: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "summary"
    headers = ["rate_percent", "site_code", "site_name", "cultivar", "YLD", "BIOM", "WATER", "N", "TEMP", "LAI", "UNM"]
    ws.append(headers)
    meta = SITE_METADATA.get(site_code, {"site_name": site_code, "cultivar": ""})
    for rate in range(0, 151, 10):
        file_pair = rate_map.get(rate, {})
        out_result = parse_out_file(file_pair["OUT"], target_yr_num) if "OUT" in file_pair else None
        sad_result = parse_sad_file(file_pair["SAD"], target_yr_num) if "SAD" in file_pair else None
        ws.append([
            rate, site_code, meta["site_name"], meta["cultivar"],
            out_result["yld"] if out_result else "",
            out_result["biom"] if out_result else "",
            out_result["water"] if out_result else "",
            out_result["n"] if out_result else "",
            out_result["temp"] if out_result else "",
            sad_result["lai"] if sad_result else "",
            sad_result["unm"] if sad_result else "",
        ])
    style_sheet(ws)
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        out_ok = all(row[idx].value not in ("", None) for idx in [4, 5, 6, 7, 8])
        sad_ok = all(row[idx].value not in ("", None) for idx in [9, 10])
        fill = OK_FILL if out_ok and sad_ok else NOTICE_FILL if out_ok or sad_ok else MISSING_FILL
        for cell in row:
            cell.fill = fill
    note = wb.create_sheet("readme")
    note["A1"] = "실행 방식"
    note["A1"].font = Font(bold=True)
    note["A3"] = "이 파이썬 파일이 들어있는 폴더부터 하위 폴더를 재귀적으로 탐색합니다."
    note["A4"] = f"OUT: YR#={target_yr_num} 기준으로 YLD, BIOM, WATER, N, TEMP 추출"
    note["A5"] = f"SAD: target year에서 마지막 행의 LAI, UNM 추출"
    note["A6"] = "결과 엑셀은 이 파이썬 파일과 같은 폴더에 저장됩니다."
    note.column_dimensions["A"].width = 90
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)

def main():
    script_dir = Path(__file__).resolve().parent
    grouped = discover_files(script_dir)
    if not grouped:
        print("현재 폴더와 하위 폴더에서 OUT/SAD txt 파일을 찾지 못했습니다.")
        print(f"검색 폴더: {script_dir}")
        return
    created_files = []
    for site_code, rate_map in sorted(grouped.items()):
        meta = SITE_METADATA.get(site_code, {"site_name": site_code, "cultivar": ""})
        filename = sanitize_filename(f"{site_code}_{meta['site_name']}_YR{TARGET_YR_NUM}_extract.xlsx")
        output_path = script_dir / filename
        build_site_workbook(site_code, rate_map, TARGET_YR_NUM, output_path)
        created_files.append(output_path)
    print("완료되었습니다.")
    print(f"검색 시작 폴더: {script_dir}")
    print("생성 파일:")
    for path in created_files:
        print(f" - {path}")

if __name__ == "__main__":
    main()

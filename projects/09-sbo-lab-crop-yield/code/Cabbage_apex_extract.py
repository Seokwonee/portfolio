import re
from pathlib import Path
from collections import defaultdict
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment

# =========================
# 파일명 파라미터 정의
# =========================
PARAM_NAMES = ["BD", "UW", "SAN", "WOC", "ROK", "SATC", "ECND", "CPRH"]
MINMAX_MAP = {"0": "min", "1": "max"}

# 파일명 예: 510000000.OUT / 510000000.SAD
FILENAME_RE = re.compile(r"^(?P<code>\d{9})\.(?P<ext>out|sad)$", re.IGNORECASE)

# =========================
# OUT/SAD 내부 파싱용 정규식
# =========================
YEAR_TAG_RE = re.compile(r"YR=(?P<year>\d{4})\s+YR#=\s*(?P<yrnum>\d+)", re.IGNORECASE)

STRESS_RE = re.compile(
    r"STRESS DAYS\(BIOMASS\)--\s+WATER=\s*(?P<water>[-+]?\d+(?:\.\d+)?)"
    r"\s+N=\s*(?P<n>[-+]?\d+(?:\.\d+)?)"
    r"\s+P=\s*(?P<p>[-+]?\d+(?:\.\d+)?)"
    r"\s+K=\s*(?P<k>[-+]?\d+(?:\.\d+)?)"
    r"\s+TEMP=\s*(?P<temp>[-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE
)

THIN_GRAY = Side(style="thin", color="D0D7DE")
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
NOTICE_FILL = PatternFill("solid", fgColor="FFF2CC")
MISSING_FILL = PatternFill("solid", fgColor="FDE9E7")
OK_FILL = PatternFill("solid", fgColor="E2F0D9")

# 배추 파일 기준
TARGET_YR_NUM = 1


def sanitize_filename(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", text).strip().replace("\n", " ")


def parse_filename_metadata(path: Path):
    m = FILENAME_RE.match(path.name)
    if not m:
        return None

    code = m.group("code")
    ext = m.group("ext").upper()

    file_no = code[0]
    flags = code[1:]

    meta = {
        "base_code": code,
        "file_no": file_no,
        "ext": ext,
    }

    for param, flag in zip(PARAM_NAMES, flags):
        meta[param] = MINMAX_MAP.get(flag, flag)

    return meta


def discover_files(base_dir: Path):
    grouped = defaultdict(dict)

    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue

        meta = parse_filename_metadata(path)
        if meta is None:
            continue

        code = meta["base_code"]
        grouped[code][meta["ext"]] = path
        grouped[code]["META"] = meta

    return grouped


def find_harvest_yield(text: str):
    """
    배추 OUT 파일에서 harvest 줄의 YLD만 추출
    예: CAbbHARV ... YLD= 1.89t/ha
    """
    harvest_rows = []

    for i, line in enumerate(text.splitlines(), start=1):
        upper_line = line.upper()

        if "HARV" not in upper_line:
            continue
        if "YLD=" not in upper_line:
            continue

        event_match = re.search(r"\b([A-Z][A-Za-z]*HARV)\b", line, re.IGNORECASE)
        crop_match = re.search(r"HARV\s+([A-Z0-9]+)\s+YLD=", line, re.IGNORECASE)
        yld_match = re.search(r"YLD=\s*([-+]?\d+(?:\.\d+)?)t/ha", line, re.IGNORECASE)

        if yld_match:
            harvest_rows.append({
                "line_no": i,
                "line_text": line.strip(),
                "event": event_match.group(1) if event_match else None,
                "crop": crop_match.group(1) if crop_match else None,
                "yld": round(float(yld_match.group(1)), 2),
                "source": "HARVEST_LINE"
            })

    if not harvest_rows:
        return None

    return harvest_rows[-1]


def find_biom_near_stress(window: str):
    """
    WATER/N/P/K/TEMP가 있는 블록 근처에서 BIOM 값을 추출
    예:
    ... YLD= 0.0/ 1.9 BIOM= 2.4t/ha
    ... STRESS DAYS(BIOMASS)-- WATER= ...
    """
    biom_patterns = [
        re.compile(r"BIOM=\s*([-+]?\d+(?:\.\d+)?)t/ha", re.IGNORECASE),
        re.compile(r"BIOM=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    ]

    matches = []
    stress_matches = list(STRESS_RE.finditer(window))

    if not stress_matches:
        for pat in biom_patterns:
            m = pat.search(window)
            if m:
                return round(float(m.group(1)), 2)
        return None

    for stress_m in stress_matches:
        s_pos = stress_m.start()

        for pat in biom_patterns:
            for biom_m in pat.finditer(window):
                distance = abs(biom_m.start() - s_pos)
                matches.append((distance, round(float(biom_m.group(1)), 2)))

    if not matches:
        return None

    matches.sort(key=lambda x: x[0])
    return matches[0][1]


def pick_best_out_block(text: str, target_yr_num: int):
    """
    target_yr_num에 해당하는 year block 주변에서
    BIOM + WATER/N/P/K/TEMP 추출
    """
    candidates = []
    year_matches = [m for m in YEAR_TAG_RE.finditer(text) if int(m.group("yrnum")) == target_yr_num]

    if year_matches:
        for ym in year_matches:
            start = max(0, ym.start() - 6000)
            end = min(len(text), ym.end() + 6000)
            window = text[start:end]

            stress_matches = list(STRESS_RE.finditer(window))
            biom_value = find_biom_near_stress(window)

            if stress_matches:
                for stress_m in stress_matches:
                    distance = abs((ym.start() - start) - stress_m.start())
                    candidates.append({
                        "year": int(ym.group("year")),
                        "distance": distance,
                        "biom": biom_value,
                        "water": round(float(stress_m.group("water")), 2),
                        "n": round(float(stress_m.group("n")), 2),
                        "p": round(float(stress_m.group("p")), 2),
                        "k": round(float(stress_m.group("k")), 2),
                        "temp": round(float(stress_m.group("temp")), 2),
                    })

        if candidates:
            return sorted(candidates, key=lambda x: x["distance"])[0]

    # fallback
    stress_m = STRESS_RE.search(text)
    if stress_m:
        return {
            "year": None,
            "distance": 999999,
            "biom": find_biom_near_stress(text),
            "water": round(float(stress_m.group("water")), 2),
            "n": round(float(stress_m.group("n")), 2),
            "p": round(float(stress_m.group("p")), 2),
            "k": round(float(stress_m.group("k")), 2),
            "temp": round(float(stress_m.group("temp")), 2),
        }

    return None


def extract_pet_et_from_annual_block(text: str, target_yr_num: int):
    """
    -----AVE ANNUAL VALUES 블록에서 target yr의 PET, ET 추출
    """
    lines = text.splitlines()

    start_idx = None
    for i, line in enumerate(lines):
        if "-----AVE ANNUAL VALUES" in line:
            start_idx = i
            break

    if start_idx is None:
        return {"pet": None, "et": None, "pet_et_source": None}

    for line in lines[start_idx:start_idx + 120]:
        tokens = line.split()
        if not tokens:
            continue

        if tokens[0] != str(target_yr_num):
            continue

        pet = None
        et = None

        for idx, tok in enumerate(tokens):
            if tok == "PET" and idx + 1 < len(tokens):
                try:
                    pet = float(tokens[idx + 1].replace("D", "E"))
                except ValueError:
                    pet = None

            if tok == "ET" and idx + 1 < len(tokens):
                try:
                    et = float(tokens[idx + 1].replace("D", "E"))
                except ValueError:
                    et = None

        return {"pet": pet, "et": et, "pet_et_source": "AVE_ANNUAL_VALUES"}

    return {"pet": None, "et": None, "pet_et_source": None}


def parse_out_file(path: Path, target_yr_num: int):
    text = path.read_text(encoding="utf-8", errors="ignore")

    # 1. harvest 줄에서 YLD 추출
    yld_result = find_harvest_yield(text)

    # 2. WATER 블록 근처에서 BIOM + stress 추출
    block_result = pick_best_out_block(text, target_yr_num)

    # 3. PET/ET 추출
    pet_et_result = extract_pet_et_from_annual_block(text, target_yr_num)

    result = {
        "year": None,
        "line_no": None,
        "event": None,
        "crop": None,
        "yld": None,
        "biom": None,
        "water": None,
        "n": None,
        "p": None,
        "k": None,
        "temp": None,
        "pet": None,
        "et": None,
        "yld_source": None,
        "biom_source": None,
        "pet_et_source": None,
    }

    if yld_result:
        result["line_no"] = yld_result.get("line_no")
        result["event"] = yld_result.get("event")
        result["crop"] = yld_result.get("crop")
        result["yld"] = yld_result.get("yld")
        result["yld_source"] = yld_result.get("source")

    if block_result:
        result["year"] = block_result.get("year")
        result["biom"] = block_result.get("biom")
        result["water"] = block_result.get("water")
        result["n"] = block_result.get("n")
        result["p"] = block_result.get("p")
        result["k"] = block_result.get("k")
        result["temp"] = block_result.get("temp")
        result["biom_source"] = "BIOM_NEAR_STRESS"

    result["pet"] = pet_et_result.get("pet")
    result["et"] = pet_et_result.get("et")
    result["pet_et_source"] = pet_et_result.get("pet_et_source")

    return result


def parse_sad_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            if not re.match(r"\s*\d+\s+\d+\s+\d{4}\s+\d+\s+\d+", line):
                continue

            parts = line.split()
            if len(parts) < 39:
                continue

            try:
                year = int(parts[2])
                month = int(parts[3])
                day = int(parts[4])

                row = {
                    "line_no": line_no,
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

    # target year 선택
    if 1 <= target_yr_num <= len(years):
        target_year = years[target_yr_num - 1]
    else:
        target_year = years[-1]

    # 해당 연도 데이터만 선택
    target_rows = [r for r in rows if r["year"] == target_year]
    if not target_rows:
        return None

    # LAI 값이 존재하는(0보다 큰) 마지막 행 선택
    lai_rows = [r for r in target_rows if r["lai"] is not None and r["lai"] > 0]
    if not lai_rows:
        return None

    chosen = lai_rows[-1].copy()
    chosen["sad_rule"] = "last row with LAI > 0"
    chosen["sad_line_no"] = chosen.get("line_no", None)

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

    ws.freeze_panes = "A2"

    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 24)


def build_workbook(grouped: dict, target_yr_num: int, output_path: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "summary"

    headers = [
        "base_code", "file_no",
        "BD", "UW", "SAN", "WOC", "ROK", "SATC", "ECND", "CPRH",
        "year", "line_no", "event", "crop", "YLD", "BIOM",
        "WATER", "N", "P", "K", "TEMP", "PET", "ET",
        "yld_source", "biom_source", "pet_et_source",
        "LAI", "UNM", "sad_rule",
        "OUT_exists", "SAD_exists"
    ]
    ws.append(headers)

    for code, file_map in sorted(grouped.items()):
        meta = file_map.get("META", {})
        out_result = parse_out_file(file_map["OUT"], target_yr_num) if "OUT" in file_map else None
        sad_result = parse_sad_file(file_map["SAD"], target_yr_num) if "SAD" in file_map else None

        ws.append([
            code,
            meta.get("file_no", ""),
            meta.get("BD", ""), meta.get("UW", ""), meta.get("SAN", ""), meta.get("WOC", ""),
            meta.get("ROK", ""), meta.get("SATC", ""), meta.get("ECND", ""), meta.get("CPRH", ""),
            out_result.get("year", "") if out_result else "",
            out_result.get("line_no", "") if out_result else "",
            out_result.get("event", "") if out_result else "",
            out_result.get("crop", "") if out_result else "",
            out_result.get("yld", "") if out_result else "",
            out_result.get("biom", "") if out_result else "",
            out_result.get("water", "") if out_result else "",
            out_result.get("n", "") if out_result else "",
            out_result.get("p", "") if out_result else "",
            out_result.get("k", "") if out_result else "",
            out_result.get("temp", "") if out_result else "",
            out_result.get("pet", "") if out_result else "",
            out_result.get("et", "") if out_result else "",
            out_result.get("yld_source", "") if out_result else "",
            out_result.get("biom_source", "") if out_result else "",
            out_result.get("pet_et_source", "") if out_result else "",
            sad_result.get("lai", "") if sad_result else "",
            sad_result.get("unm", "") if sad_result else "",
            sad_result.get("sad_rule", "") if sad_result else "",
            "Y" if "OUT" in file_map else "N",
            "Y" if "SAD" in file_map else "N",
        ])

    style_sheet(ws)

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        out_ok = all(row[idx].value not in ("", None) for idx in range(10, 26))
        sad_ok = all(row[idx].value not in ("", None) for idx in range(26, 29))

        fill = OK_FILL if out_ok and sad_ok else NOTICE_FILL if out_ok or sad_ok else MISSING_FILL
        for cell in row:
            cell.fill = fill

    note = wb.create_sheet("readme")
    note["A1"] = "설명"
    note["A1"].font = Font(bold=True)
    note["A3"] = "파일명 예: 510000000.OUT / 510000000.SAD"
    note["A4"] = "첫 자리: 파일번호"
    note["A5"] = "2~9자리: BD, UW, SAN, WOC, ROK, SATC, ECND, CPRH"
    note["A6"] = "0=base, 1=min, 2=max"
    note["A7"] = f"OUT: YR#={target_yr_num} 기준"
    note["A8"] = "YLD는 harvest 줄(CAbbHARV 등)의 YLD 값"
    note["A9"] = "BIOM은 WATER/N/P/K/TEMP와 같은 블록 근처의 BIOM 값"
    note["A10"] = "PET/ET는 -----AVE ANNUAL VALUES 블록에서 추출"
    note["A11"] = "SAD는 target year에서 LAI가 0보다 큰 값 중 마지막 행의 LAI, UNM을 사용"
    note.column_dimensions["A"].width = 100

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def main():
    script_dir = Path(__file__).resolve().parent
    grouped = discover_files(script_dir)

    if not grouped:
        print("현재 폴더와 하위 폴더에서 9자리 .OUT/.SAD 파일을 찾지 못했습니다.")
        print(f"검색 폴더: {script_dir}")
        return

    output_path = script_dir / "all_extract_summary_cabbage.xlsx"
    build_workbook(grouped, TARGET_YR_NUM, output_path)

    print("완료되었습니다.")
    print(f"검색 시작 폴더: {script_dir}")
    print(f"생성 파일: {output_path}")


if __name__ == "__main__":
    main()
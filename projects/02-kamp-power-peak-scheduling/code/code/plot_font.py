"""그림용 한글 글꼴 설정 — Windows(맑은 고딕)·macOS(Apple SD Gothic/AppleGothic)·Linux(Noto Sans CJK/나눔고딕) 순으로 탐색"""
from pathlib import Path
from matplotlib import font_manager as fm

CANDIDATE_FILES = [
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/AppleGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]


def korean_font_name():
    for f in CANDIDATE_FILES:
        if Path(f).exists():
            try:
                fm.fontManager.addfont(f)
                return fm.FontProperties(fname=f).get_name()
            except Exception:
                continue
    names = {f.name for f in fm.fontManager.ttflist}
    for n in ["Malgun Gothic", "Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]:
        if n in names:
            return n
    print("[경고] 한글 글꼴을 찾지 못함 — 그림의 한글이 깨질 수 있음")
    return "DejaVu Sans"

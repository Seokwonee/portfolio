import pandas as pd
import requests
import time
import folium
from urllib.parse import quote

# 파일 경로
file_path = "/Users/seokwon/Library/Mobile Documents/com~apple~CloudDocs/대학생활/3학년 1학기/외부대회/프로젝트 경진대회/데이터/주소만_추출_정리.xlsx"

# 엑셀 읽기
df = pd.read_excel(file_path, engine="openpyxl")
df.columns = df.columns.str.strip()

# 카카오 REST API 키
API_KEY = "8c8a2bf99ae53ef94d0b2b3f3a3be12d"

# 주소 컬럼
address_cols = [
    "가축분뇨공공처리시설 주소",
    "음식물류폐기물처리시설 주소",
    "공공하수처리시설 주소"
]

def geocode(addr):
    if pd.isna(addr):
        return None, None

    addr = str(addr).strip()
    if addr == "":
        return None, None

    try:
        encoded_addr = quote(addr, safe="")
        url = f"https://dapi.kakao.com/v2/local/search/address.json?query={encoded_addr}"

        headers = {
            "Authorization": f"KakaoAK {API_KEY}"
        }

        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        data = res.json()

        if data.get("documents") and len(data["documents"]) > 0:
            lon = float(data["documents"][0]["x"])  # 경도
            lat = float(data["documents"][0]["y"])  # 위도
            return lat, lon
        else:
            return None, None

    except Exception as e:
        print(f"지오코딩 실패 | 주소: {addr} | 에러: {repr(e)}")
        return None, None

# 각 주소 열별 위도/경도 생성
for col in address_cols:
    lat_col = f"{col}_위도"
    lon_col = f"{col}_경도"

    lat_list = []
    lon_list = []

    print(f"\n[처리 시작] {col}")

    for addr in df[col]:
        lat, lon = geocode(addr)
        lat_list.append(lat)
        lon_list.append(lon)
        time.sleep(0.2)

    df[lat_col] = lat_list
    df[lon_col] = lon_list

# 결과 저장
output_excel = "/Users/seokwon/Library/Mobile Documents/com~apple~CloudDocs/대학생활/3학년 1학기/외부대회/프로젝트 경진대회/데이터/주소_위경도_결과.xlsx"
df.to_excel(output_excel, index=False)

print(f"\n엑셀 저장 완료: {output_excel}")

# 지도 생성
m = folium.Map(location=[36.5, 127.8], zoom_start=7)

for _, row in df.iterrows():
    num = row["번호"]

    for col in address_cols:
        lat_col = f"{col}_위도"
        lon_col = f"{col}_경도"

        lat = row[lat_col]
        lon = row[lon_col]
        addr = row[col]

        if pd.notna(lat) and pd.notna(lon):
            popup_text = f"번호: {num}<br>종류: {col}<br>주소: {addr}"
            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(popup_text, max_width=300)
            ).add_to(m)

output_html = "/Users/seokwon/Library/Mobile Documents/com~apple~CloudDocs/대학생활/3학년 1학기/외부대회/프로젝트 경진대회/데이터/시설지도.html"
m.save(output_html)

print(f"지도 저장 완료: {output_html}")
print("모든 작업 완료")
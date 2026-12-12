import csv, os, glob, zipfile, math
from artifact_tool import Workbook, SpreadsheetFile

DATA_DIR='/mnt/data'
case_dirs=sorted([d for d in glob.glob(os.path.join(DATA_DIR,'milp_case_*')) if os.path.isdir(d)])
# Order by province/budget
province_order={'경기':0,'충남':1,'경북':2}
def read_rows(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def sort_key(d):
    rows=read_rows(os.path.join(d,'summary.csv'))
    if rows:
        r=rows[0]
        return (province_order.get(r['province'],99), int(float(r['budget_eok'])))
    return (99,0)
case_dirs=sorted(case_dirs, key=sort_key)

files=['summary.csv','selected_facilities.csv','facility_usage.csv','flows.csv','untreated.csv']
combined={f:[] for f in files}
for d in case_dirs:
    for f in files:
        combined[f].extend(read_rows(os.path.join(d,f)))

# Write combined CSVs
out_dir=os.path.join(DATA_DIR,'milp_final_combined')
os.makedirs(out_dir, exist_ok=True)
def write_csv(path, rows):
    fields=[]
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with open(path,'w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return fields
field_map={}
for f,rows in combined.items():
    field_map[f]=write_csv(os.path.join(out_dir,f), rows)
zip_path=os.path.join(DATA_DIR,'milp_final_results_B1000_1500_2000_corrected.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(os.path.join(out_dir,f), arcname=f)

# Helpers
num_fields={
    'budget_eok','objective_eok_year','selected_facility_count','install_cost_eok','budget_usage_rate','total_capacity_ton_year','total_demand_ton_year','processed_ton_year','untreated_ton_year','processing_rate','annual_transport_cost_eok','annual_penalty_cost_eok','annual_total_operating_objective_eok','estimated_biogas','X_ton_day','cap_ton_year','current_capacity','install_cost_eok','amount_ton_year','base_distance_km','effective_distance_km','transport_cost_eok_year','utilization_rate','current_capacity_ton_year','untreated_ton_year','penalty_cost_eok_year','original_amount_ton_year','processed_ton_year'
}
percent_fields={'budget_usage_rate','processing_rate','utilization_rate'}
def convert(v, field):
    if v is None or v=='': return ''
    if field in num_fields or field in percent_fields:
        try: return float(v)
        except Exception: return v
    return v

def col_letter(n):
    s=''
    while n>0:
        n,rem=divmod(n-1,26)
        s=chr(65+rem)+s
    return s

def add_sheet(wb, name, rows, fields, table_name):
    sh=wb.worksheets.add(name)
    if not rows:
        sh.get_range('A1').values=[[name]]
        return sh
    data=[fields]+[[convert(r.get(f,''), f) for f in fields] for r in rows]
    end_col=col_letter(len(fields))
    end_row=len(data)
    sh.get_range(f'A1:{end_col}{end_row}').values=data
    # Header styling
    hdr=sh.get_range(f'A1:{end_col}1')
    hdr.format={'fill':'#1F4E78','font':{'bold':True,'color':'#FFFFFF'},'horizontal_alignment':'center','vertical_alignment':'center'}
    # Basic widths
    sh.get_range(f'A1:{end_col}{end_row}').format.autofit_columns()
    sh.get_range(f'A1:{end_col}{end_row}').format.wrap_text = False
    try:
        sh.freeze_panes.freeze_rows(1)
    except Exception:
        pass
    try:
        sh.tables.add(f'A1:{end_col}{end_row}', True, table_name)
    except Exception:
        pass
    # Percent formatting and numeric formatting
    for idx,f in enumerate(fields, start=1):
        col=col_letter(idx)
        rng=sh.get_range(f'{col}2:{col}{end_row}')
        if f in percent_fields:
            rng.format.number_format='0.00%'
        elif f in num_fields:
            rng.format.number_format='#,##0.00'
    return sh

# Create workbook
wb=Workbook.create()
# Model settings first
settings=wb.worksheets.add('Model Settings')
settings_data=[
    ['항목','설정값','비고'],
    ['예산 시나리오','1,000억 / 1,500억 / 2,000억','각 시도별 독립 실행'],
    ['목적함수','연간 운송비 + 연간 미처리 대체처리비 최소화','설치비는 목적함수 제외'],
    ['예산 제약','총 설치비 ≤ B','설치비는 초기 투자예산 한도로만 사용'],
    ['거리 보정','haversine 거리 × 1.3','하수슬러지는 같은 시군구 하수처리장 배정 시 0km'],
    ['단위운송비','930원/톤·km = 0.0000093억원/톤·km','음식물·가축분뇨·이동 하수슬러지에 적용'],
    ['미처리 페널티 - 음식물','80,000원/톤 = 0.0008억원/톤','대체처리비'],
    ['미처리 페널티 - 가축분뇨','25,000원/톤 = 0.00025억원/톤','대체처리비'],
    ['미처리 페널티 - 하수슬러지','154,000원/톤 = 0.00154억원/톤','대체처리비'],
    ['시설 규모','소형 100톤/일, 중형 250톤/일, 대형 500톤/일','연간 용량은 ×365'],
    ['설치 가능 규모 제한','기존 처리용량 기준 R_js 적용','소형/중형/대형 차등 허용'],
    ['주의','경기 2,000억 시나리오는 시간제한 도달 feasible 해','약 1% 내외 gap로 초안 해석 가능'],
]
settings.get_range(f'A1:C{len(settings_data)}').values=settings_data
settings.get_range('A1:C1').format={'fill':'#0F766E','font':{'bold':True,'color':'#FFFFFF'},'horizontal_alignment':'center'}
settings.get_range(f'A1:C{len(settings_data)}').format.autofit_columns()
try: settings.freeze_panes.freeze_rows(1)
except Exception: pass

# reorder summary fields for readability
summary_fields=['province','budget_eok','selected_facility_count','install_cost_eok','budget_usage_rate','total_capacity_ton_year','total_demand_ton_year','processed_ton_year','untreated_ton_year','processing_rate','annual_transport_cost_eok','annual_penalty_cost_eok','annual_total_operating_objective_eok','estimated_biogas','status']
# fill missing from actual field order
summary_fields += [f for f in field_map['summary.csv'] if f not in summary_fields]
add_sheet(wb,'Summary',combined['summary.csv'],summary_fields,'SummaryTable')
# selected, usage, flows, untreated
sel_fields=['province','budget','facility_id','facility_name','sigungu','facility_type','size_kr','X_ton_day','cap_ton_year','install_cost_eok','current_capacity','linked_facility_nearby']
sel_fields += [f for f in field_map['selected_facilities.csv'] if f not in sel_fields]
add_sheet(wb,'Selected Facilities',combined['selected_facilities.csv'],sel_fields,'SelectedFacilitiesTable')
usage_fields=['province','budget_eok','facility_id','facility_name','sigungu','facility_type','size_kr','cap_ton_year','processed_ton_year','utilization_rate','install_cost_eok','current_capacity_ton_year']
usage_fields += [f for f in field_map['facility_usage.csv'] if f not in usage_fields]
add_sheet(wb,'Facility Usage',combined['facility_usage.csv'],usage_fields,'FacilityUsageTable')
flow_fields=['province','budget_eok','origin_sigungu','waste_type_kr','facility_name','facility_sigungu','facility_type','amount_ton_year','base_distance_km','effective_distance_km','transport_cost_eok_year','estimated_biogas']
flow_fields += [f for f in field_map['flows.csv'] if f not in flow_fields]
add_sheet(wb,'Flows',combined['flows.csv'],flow_fields,'FlowsTable')
untreated_fields=['province','budget_eok','sigungu','waste_type_kr','original_amount_ton_year','processed_ton_year','untreated_ton_year','penalty_cost_eok_year']
untreated_fields += [f for f in field_map['untreated.csv'] if f not in untreated_fields]
add_sheet(wb,'Untreated',combined['untreated.csv'],untreated_fields,'UntreatedTable')

# Add simple chart to Summary sheet if possible
try:
    sh=wb.worksheets.get_item('Summary')
    # chart processing rate by scenario maybe use source range not enough. We'll skip complex chart.
except Exception:
    pass

# Verify key range
print(wb.inspect({'kind':'table','range':'Summary!A1:N10','include':'values,formulas','table_max_rows':12,'table_max_cols':15}).ndjson)
print(wb.inspect({'kind':'match','search_term':'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A','options':{'use_regex':True,'max_results':100},'summary':'formula error scan'}).ndjson)
# Export
xlsx_path=os.path.join(DATA_DIR,'milp_final_results_B1000_1500_2000_corrected.xlsx')
SpreadsheetFile.export_xlsx(wb).save(xlsx_path)
print('XLSX',xlsx_path)
print('ZIP',zip_path)

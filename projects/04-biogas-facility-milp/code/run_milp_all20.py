import csv, math, os, json, zipfile
from collections import defaultdict
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, vstack, csr_matrix

DATA_DIR = '/mnt/data'
DEMAND_FILE = os.path.join(DATA_DIR, 'selected_region_demand.csv')
FAC_FILE = os.path.join(DATA_DIR, 'candidate_facilities_(1).csv')
DIST_FILE = os.path.join(DATA_DIR, 'distance_matrix_(1).csv')

PROVINCES = ['경기','충남','경북']
BUDGETS = [1000, 1500, 2000]
SIZES = ['small','medium','large']
SIZE_KR = {'small':'소형','medium':'중형','large':'대형'}
X_TON_DAY = {'small':100, 'medium':250, 'large':500}
CAP = {s:X_TON_DAY[s]*365 for s in SIZES}
F = {s:0.7*(2.4174*X_TON_DAY[s]+70.39) for s in SIZES}
WASTE_TYPES = ['food_waste','livestock_manure','sewage_sludge']
WASTE_KR = {'food_waste':'음식물류폐기물','livestock_manure':'가축분뇨','sewage_sludge':'하수슬러지'}
TRANSPORT_COST = {k:930/100_000_000 for k in WASTE_TYPES} # 억원/톤 km
PENALTY = {'food_waste':80000/100_000_000, 'livestock_manure':25000/100_000_000, 'sewage_sludge':154000/100_000_000}
DELTA = 1.0  # ton/year minimum if facility opened

# Load demand
all_demands = []
with open(DEMAND_FILE, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        all_demands.append({
            'province': r['province'],
            'sigungu': r['sigungu'],
            'waste_type': r['waste_type'],
            'amount': float(r['waste_amount_ton_year'] or 0),
            'potential_biogas': float(r['potential_biogas'] or 0),
            'lat': float(r['lat'] or 0),
            'lon': float(r['lon'] or 0),
        })

# Load facilities
all_facilities = []
with open(FAC_FILE, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if str(r.get('candidate_score','0')).strip() != '1':
            continue
        cap_cur = float(r.get('current_capacity_ton_year') or 0)
        all_facilities.append({
            'facility_id': r['facility_id'],
            'province': r['province'],
            'sigungu': r['sigungu'],
            'facility_name': r['facility_name'],
            'facility_type': r['facility_type'],
            'lat': float(r['lat'] or 0),
            'lon': float(r['lon'] or 0),
            'current_capacity': cap_cur,
            'food_possible': int(float(r['food_possible'] or 0)),
            'livestock_possible': int(float(r['livestock_possible'] or 0)),
            'sludge_possible': int(float(r['sludge_possible'] or 0)),
            'linked_facility_nearby': int(float(r['linked_facility_nearby'] or 0)),
            'candidate_score': int(float(r['candidate_score'] or 0)),
        })

def allowed_sizes(current_capacity):
    # 현실성 보정 기준: 기존 처리용량 기반 설치 가능 규모 제한.
    # 45,625 미만: 소형, 45,625~91,250: 소형·중형, 91,250 이상: 모두
    return {
        'small': 1,
        'medium': 1 if current_capacity >= 45625 else 0,
        'large': 1 if current_capacity >= 91250 else 0,
    }

# Load distances
all_dist = {}
with open(DIST_FILE, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        all_dist[(r['province'], r['sigungu'], r['facility_id'])] = float(r['distance_km'] or 0)

def solve_case(prov, budget):
    demand_rows = [r for r in all_demands if r['province'] == prov and r['amount'] > 1e-9]
    facilities = [r for r in all_facilities if r['province'] == prov]
    # regions from demand rows
    regions = sorted(set(r['sigungu'] for r in demand_rows))
    region_idx = {r:i for i,r in enumerate(regions)}
    facility_idx = {f['facility_id']:j for j,f in enumerate(facilities)}
    nI, nJ, nK, nS = len(regions), len(facilities), len(WASTE_TYPES), len(SIZES)
    k_idx = {k:a for a,k in enumerate(WASTE_TYPES)}
    s_idx = {s:a for a,s in enumerate(SIZES)}
    # W and potential biogas
    W = np.zeros((nI,nK))
    Pbio = np.zeros((nI,nK))
    for r in demand_rows:
        W[region_idx[r['sigungu']], k_idx[r['waste_type']]] += r['amount']
        Pbio[region_idx[r['sigungu']], k_idx[r['waste_type']]] += r['potential_biogas']
    # Facility data arrays
    A = np.zeros((nJ,nK), dtype=int)
    R = np.zeros((nJ,nS), dtype=int)
    fac_sig = []
    fac_type = []
    for j,f in enumerate(facilities):
        A[j,k_idx['food_waste']] = f['food_possible']
        A[j,k_idx['livestock_manure']] = f['livestock_possible']
        A[j,k_idx['sewage_sludge']] = f['sludge_possible']
        rs = allowed_sizes(f['current_capacity'])
        for s in SIZES:
            R[j,s_idx[s]] = rs[s]
        fac_sig.append(f['sigungu'])
        fac_type.append(f['facility_type'])
    # Effective distances D_eff[i,j,k]
    Deff = np.zeros((nI,nJ,nK))
    baseD = np.zeros((nI,nJ))
    for i,reg in enumerate(regions):
        for j,f in enumerate(facilities):
            d = all_dist.get((prov,reg,f['facility_id']))
            if d is None:
                # should not happen; fallback haversine if lat/lon maybe
                d = 0.0
            baseD[i,j] = d
            for k in WASTE_TYPES:
                kk = k_idx[k]
                if k == 'sewage_sludge' and reg == f['sigungu'] and f['facility_type'] == 'sewage_treatment':
                    Deff[i,j,kk] = 0.0
                else:
                    Deff[i,j,kk] = 1.3 * d
    # variable indexes
    num_x = nJ*nS
    num_y = nI*nJ*nK
    num_u = nI*nK
    total_vars = num_x + num_y + num_u
    def xvar(j,s): return j*nS + s
    def yvar(i,j,k): return num_x + (i*nJ*nK + j*nK + k)
    def uvar(i,k): return num_x + num_y + (i*nK + k)
    # objective c
    c = np.zeros(total_vars)
    for i in range(nI):
        for j in range(nJ):
            for k,kw in enumerate(WASTE_TYPES):
                c[yvar(i,j,k)] = TRANSPORT_COST[kw] * Deff[i,j,k]
    for i in range(nI):
        for k,kw in enumerate(WASTE_TYPES):
            c[uvar(i,k)] = PENALTY[kw]
    # bounds
    lb = np.zeros(total_vars)
    ub = np.full(total_vars, np.inf)
    # x upper bound based on R
    for j in range(nJ):
        for s in range(nS):
            ub[xvar(j,s)] = R[j,s]
    # y ub based on demand and feasibility A
    for i in range(nI):
        for j in range(nJ):
            for k in range(nK):
                ub[yvar(i,j,k)] = W[i,k] if A[j,k] == 1 else 0.0
    # u ub can be W (not necessary but helpful)
    for i in range(nI):
        for k in range(nK):
            ub[uvar(i,k)] = W[i,k]
    integrality = np.zeros(total_vars, dtype=int)
    integrality[:num_x] = 1  # x binary/integer with ub<=1
    constraints = []
    # 1 Demand conservation equality
    Aeq = lil_matrix((nI*nK, total_vars))
    row = 0
    for i in range(nI):
        for k in range(nK):
            for j in range(nJ):
                Aeq[row, yvar(i,j,k)] = 1.0
            Aeq[row, uvar(i,k)] = 1.0
            row += 1
    beq = W.reshape(-1)
    constraints.append(LinearConstraint(csr_matrix(Aeq), beq, beq))
    # 2 Capacity constraints sum y - sum Cap_s x <=0
    Acap = lil_matrix((nJ, total_vars))
    for j in range(nJ):
        for i in range(nI):
            for k in range(nK):
                Acap[j, yvar(i,j,k)] = 1.0
        for sname in SIZES:
            s = s_idx[sname]
            Acap[j, xvar(j,s)] = -CAP[sname]
    constraints.append(LinearConstraint(csr_matrix(Acap), -np.inf*np.ones(nJ), np.zeros(nJ)))
    # 3 At most one size per facility
    Aone = lil_matrix((nJ, total_vars))
    for j in range(nJ):
        for s in range(nS):
            Aone[j, xvar(j,s)] = 1.0
    constraints.append(LinearConstraint(csr_matrix(Aone), -np.inf*np.ones(nJ), np.ones(nJ)))
    # 4 Budget
    Ab = lil_matrix((1, total_vars))
    for j in range(nJ):
        for sname in SIZES:
            s = s_idx[sname]
            Ab[0, xvar(j,s)] = F[sname]
    constraints.append(LinearConstraint(csr_matrix(Ab), -np.inf*np.ones(1), np.array([budget])))
    # 5 Assignment feasibility is handled by y upper bounds and capacity-link constraints.
    # 6 Facility use min delta: sum y_j - delta*sum x_js >=0
    Ause = lil_matrix((nJ, total_vars))
    for j in range(nJ):
        for i in range(nI):
            for k in range(nK):
                Ause[j, yvar(i,j,k)] = 1.0
        for s in range(nS):
            Ause[j, xvar(j,s)] = -DELTA
    constraints.append(LinearConstraint(csr_matrix(Ause), np.zeros(nJ), np.inf*np.ones(nJ)))
    # Solve
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints, options={'time_limit': 20, 'mip_rel_gap':1e-3, 'disp': False})
    if not res.success:
        print('FAILED', prov, budget, res.message)
    sol = res.x
    # Extract selected
    selected=[]
    total_install=0.0
    total_cap=0.0
    for j,f in enumerate(facilities):
        for sname in SIZES:
            s=s_idx[sname]
            val=sol[xvar(j,s)] if sol is not None else 0
            if val > 0.5:
                sel = dict(f)
                sel.update({'size':sname,'size_kr':SIZE_KR[sname],'X_ton_day':X_TON_DAY[sname], 'cap_ton_year':CAP[sname], 'install_cost_eok':F[sname], 'budget':budget})
                selected.append(sel)
                total_install += F[sname]
                total_cap += CAP[sname]
    # Extract flows > tolerance
    flows=[]
    processed_by_fac = defaultdict(float)
    processed_by_fac_waste = defaultdict(float)
    processed_by_demand = defaultdict(float)
    annual_transport_cost=0.0
    annual_penalty_cost=0.0
    annual_biogas=0.0
    for i,reg in enumerate(regions):
        for j,f in enumerate(facilities):
            for k,kw in enumerate(WASTE_TYPES):
                qty = sol[yvar(i,j,k)] if sol is not None else 0
                if qty > 1e-5:
                    cost = TRANSPORT_COST[kw]*Deff[i,j,k]*qty
                    annual_transport_cost += cost
                    processed_by_fac[f['facility_id']] += qty
                    processed_by_fac_waste[(f['facility_id'],kw)] += qty
                    processed_by_demand[(reg,kw)] += qty
                    # biogas proportional to demand potential
                    pb = Pbio[i,k]*(qty/W[i,k]) if W[i,k] > 0 else 0
                    annual_biogas += pb
                    flows.append({
                        'province': prov, 'budget_eok': budget, 'origin_sigungu': reg, 'waste_type': kw, 'waste_type_kr': WASTE_KR[kw],
                        'facility_id': f['facility_id'], 'facility_name': f['facility_name'], 'facility_sigungu': f['sigungu'], 'facility_type': f['facility_type'],
                        'amount_ton_year': qty, 'base_distance_km': baseD[i,j], 'effective_distance_km': Deff[i,j,k],
                        'transport_cost_eok_year': cost, 'estimated_biogas': pb
                    })
    untreated=[]
    for i,reg in enumerate(regions):
        for k,kw in enumerate(WASTE_TYPES):
            qty = sol[uvar(i,k)] if sol is not None else 0
            annual_penalty_cost += PENALTY[kw]*qty
            if qty > 1e-5:
                untreated.append({
                    'province': prov, 'budget_eok': budget, 'sigungu': reg, 'waste_type': kw, 'waste_type_kr': WASTE_KR[kw],
                    'untreated_ton_year': qty, 'penalty_cost_eok_year': PENALTY[kw]*qty,
                    'original_amount_ton_year': W[i,k],
                    'processed_ton_year': processed_by_demand[(reg,kw)]
                })
    fac_usage=[]
    for sel in selected:
        fid=sel['facility_id']
        used=processed_by_fac[fid]
        fac_usage.append({
            'province': prov, 'budget_eok': budget, 'facility_id': fid, 'facility_name': sel['facility_name'], 'sigungu': sel['sigungu'],
            'facility_type': sel['facility_type'], 'size_kr': sel['size_kr'], 'cap_ton_year': sel['cap_ton_year'],
            'processed_ton_year': used, 'utilization_rate': used/sel['cap_ton_year'] if sel['cap_ton_year'] else 0,
            'install_cost_eok': sel['install_cost_eok'], 'current_capacity_ton_year': sel['current_capacity']
        })
    total_demand = float(W.sum())
    total_processed = sum(processed_by_fac.values())
    total_untreated = total_demand - total_processed
    summary={
        'province': prov, 'budget_eok': budget, 'status': res.message, 'objective_eok_year': res.fun if res.fun is not None else None,
        'selected_facility_count': len(selected), 'install_cost_eok': total_install, 'budget_usage_rate': total_install/budget if budget else 0,
        'total_capacity_ton_year': total_cap, 'total_demand_ton_year': total_demand, 'processed_ton_year': total_processed,
        'untreated_ton_year': total_untreated, 'processing_rate': total_processed/total_demand if total_demand else 0,
        'annual_transport_cost_eok': annual_transport_cost, 'annual_penalty_cost_eok': annual_penalty_cost,
        'annual_total_operating_objective_eok': annual_transport_cost+annual_penalty_cost,
        'estimated_biogas': annual_biogas,
        'runtime_sec': getattr(res, 'mip_node_count', None) or ''
    }
    return summary, selected, flows, fac_usage, untreated

all_summaries=[]; all_selected=[]; all_flows=[]; all_usage=[]; all_untreated=[]
for prov in PROVINCES:
    for B in BUDGETS:
        print('Solving', prov, B, flush=True)
        summary, selected, flows, usage, untreated = solve_case(prov, B)
        print(summary, flush=True)
        all_summaries.append(summary)
        all_selected += selected
        all_flows += flows
        all_usage += usage
        all_untreated += untreated

# write CSVs
out_dir = os.path.join(DATA_DIR, 'milp_final_outputs')
os.makedirs(out_dir, exist_ok=True)

def write_csv(path, rows, fields=None):
    if fields is None:
        fields=[]
        for r in rows:
            for k in r.keys():
                if k not in fields:
                    fields.append(k)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k:r.get(k,'') for k in fields})
    return path
write_csv(os.path.join(out_dir, 'summary.csv'), all_summaries)
write_csv(os.path.join(out_dir, 'selected_facilities.csv'), all_selected)
write_csv(os.path.join(out_dir, 'facility_usage.csv'), all_usage)
write_csv(os.path.join(out_dir, 'flows.csv'), all_flows)
write_csv(os.path.join(out_dir, 'untreated.csv'), all_untreated)
# zip
zip_path = os.path.join(DATA_DIR, 'milp_final_results_B1000_1500_2000.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ['summary.csv','selected_facilities.csv','facility_usage.csv','flows.csv','untreated.csv']:
        z.write(os.path.join(out_dir, name), arcname=name)
print('ZIP', zip_path)

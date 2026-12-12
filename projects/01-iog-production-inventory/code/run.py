"""KSH IOG 운영 도구 — 명령 하나로 '오늘 입력할 값'을 만든다. 게임에 직접 제출하지 않는다.

  python run.py sync --ledger-text inbox/ledger.txt   # ★ 장부 화면 복사 텍스트로 state.json·수요 이력 갱신 (매일 16시)
  python run.py forecast --template          # ★ 토요일: 팀원 예측 입력 양식(inbox/forecast_<날짜>.csv) 만들기
  python run.py forecast --load inbox/forecast_<날짜>.csv   # 팀원 예측 등록 (게임 입력값 + 계획 중심)
  python run.py accuracy                     # 팀원 예측 vs naive 정확도 표 + 반영 비율 자동 조정
  python run.py new-round R2602C             # 새 라운드 state.json 초기화 (라운드 전 토요일 선발주 준비)
  python run.py handoff                      # 교대: KSH_IOG_handoff_<날짜>.zip + HANDOFF.md (다음 담당자에게 전달)
  python run.py sync --fetch                 # 대시보드 공개 페이지로 state.json·수요 이력 갱신
  python run.py sync --html-dir inbox        # 로그인 상태로 저장한 페이지(자재 발주 목록 포함)로 갱신
  python run.py today                        # 오늘 자재 발주 (+ 토요일이면 다음 주 수요예측·생산·작업순서)
  python run.py today --demand P2=85993      # 16시에 뜬 오늘 수요를 넣고 계산
  python run.py record                       # 게임에 입력을 마친 뒤 state.json 에 기록
  python run.py replay                       # 과거 수요로 라운드 전체 리플레이 (기존 방식 vs 새 방식)
  python run.py bench --product P1 --day thu --jobs 280   # 스케줄러 비교
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from ksh import config as C
from ksh import planner, sync
from ksh.calendar import add, round_of, to_date, week_of
from ksh.data import OUTPUTS, ptable_for, add_demand, load_history, load_state, save_state
from ksh.schedule import best_sequence, lower_bound, neh, spt, to_input_string
from ksh.simulator import Order, State

W = lambda n: f"{n:,.0f}"


# ------------------------------------------------------------------ 공통
def state_obj(raw: dict) -> State:
    return State(to_date(raw["as_of"]), dict(raw["material"]), dict(raw["fg"]),
                 [Order.from_dict(o) for o in raw.get("pipeline", [])])


def plans_obj(raw: dict) -> dict:
    return {p: {to_date(d): int(n) for d, n in raw.get("plans", {}).get(p, {}).items()} for p in C.PRODUCTS}


# ------------------------------------------------------------------ sync
def cmd_sync(a):
    raw = load_state()
    rnd = a.round or raw["round"]
    if a.ledger_text:
        return sync_from_text(raw, Path(a.ledger_text).read_text(encoding="utf-8"))
    if a.fetch:
        html = {k: sync.fetch(k, round_name=rnd) for k in sync.PAGES}
    else:
        d = Path(a.html_dir)
        pick = lambda key: next((f.read_text(encoding="utf-8") for f in sorted(d.glob("*.htm*")) if sync.PAGES[key] in f.name
                                 or key in f.name.lower()), None)
        html = {k: pick(k) for k in sync.PAGES}
    led = sync.parse_ledger(html["ledger"])
    s = sync.state_from_ledger(led)
    raw.update(s)
    if html.get("production"):
        prod = sync.parse_production(html["production"])
        for p in C.PRODUCTS:
            raw.setdefault("plans", {}).setdefault(p, {}).update(prod[p])
    pipe = sync.parse_pipeline(html["material"], s["as_of"]) if html.get("material") else None
    if pipe is not None:
        raw["pipeline"] = pipe
        src = "로그인 페이지의 발주 목록"
    else:
        raw["pipeline"] = [o for o in raw.get("pipeline", []) if Order.from_dict(o).arrival > to_date(s["as_of"])]
        src = "기존 state.json (발주 목록은 로그인해야 보임 — 새로 넣은 발주는 record 로 기록할 것)"
    for p in C.PRODUCTS:                                    # 지난 날짜 계획 정리
        raw["plans"][p] = {d: n for d, n in raw["plans"].get(p, {}).items() if to_date(d) > to_date(s["as_of"])}
    save_state(raw)
    add_demand(sync.demand_from_ledger(led))
    print(f"as_of {s['as_of']} 운영 후: 자재 {s['material']}  완제품 {s['fg']}")
    print(f"입고 예정 발주 ({src}): {raw['pipeline']}")
    print(f"입력된 생산: {raw['plans']}")


def sync_from_text(raw: dict, text: str):
    """장부 복사 텍스트 → 재고·수요 갱신. 발주 목록은 state.json(record 로 기록한 것)을 쓰고,
    장부의 입고(MATERIAL_PURCHASE) 줄과 맞는지 검사한다."""
    led = sync.parse_ledger_text(text)
    s = sync.state_from_ledger(led)
    as_of = to_date(s["as_of"])
    prev = to_date(raw["as_of"])
    pipe = [Order.from_dict(o) for o in raw.get("pipeline", [])]
    warn = []
    for d, m, kind, q in sync.purchases(led):              # 장부 입고 vs 기록된 발주
        if d <= prev:
            continue
        exp = sum(o.qty for o in pipe if o.arrival == d and o.material == m and o.kind == kind)
        if exp != q:
            warn.append(f"{d} {m} {kind}: 장부 입고 {q:,} ≠ 기록된 발주 {exp:,}")
    for o in pipe:
        if prev < o.arrival <= as_of and not any(d == o.arrival and m == o.material and k == o.kind
                                                  for d, m, k, _ in sync.purchases(led)):
            warn.append(f"{o.arrival} {o.material} {o.kind} {o.qty:,}: 기록엔 있는데 장부에 입고가 없음")
    # ---- 입력 검증: 장부의 실제 생산·할인이 기록(record)한 계획과 같은가
    days_new = sorted({d for d in led["Date"] if prev < d <= as_of})
    if prev < as_of and (as_of - prev).days > len(days_new):
        warn.append(f"동기화 빈 날: {prev} 이후 {(as_of - prev).days}일 중 장부에 {len(days_new)}일만 보임 — 장부 전체를 복사했는지 확인")
    for d in days_new:
        g = led[led["Date"] == d]
        for p in C.PRODUCTS:
            made = int(g.loc[g["Action"] == f"PRODUCTION_{p}", "qty"].sum()) // C.JOB_SIZE
            plan = raw.get("plans", {}).get(p, {}).get(d.isoformat())
            if plan is not None and int(plan) != made:
                mat = ", ".join(f"{m} {int(g.loc[g['Action'] == f'MATERIAL_INVENTORY_{m}', 'qty'].sum()):,}" for m in C.MATERIALS)
                warn.append(f"{d} {p} 생산 {made} jobs ≠ 계획 {plan} jobs  (자재 부족이면 정상일 수 있음: 운영 후 {mat}) "
                            "— Production 화면 Auto 가 켜졌거나 입력이 저장 안 됐는지 확인")
            sale = g[g["Action"] == f"SALES_{p}"]
            dc = float(sale["Description"].str.extract(r"dc ([\d.]+)")[0].astype(float).max()) if len(sale) else 0.0
            want = float(raw.get("discounts", {}).get(p, {}).get(d.isoformat(), 0.0))
            if dc > 0:
                sold = int(sale["qty"].sum())
                short = int(g.loc[g["Action"] == f"STOCKOUT_{p}", "qty"].sum())
                print(f"📌 할인 실험 {d} {p}: dc {dc:.2f}, 판매 {sold:,} (결품 {short:,}). 수요 차트의 {d} 실제값 V를 보고 "
                      f"탄력성 e = ({sold + short:,}/V − 1)/{dc:.2f} 로 계산 → ksh/config.py DISCOUNT_ELASTICITY")
            if abs(dc - want) > 1e-6:
                warn.append(f"{d} {p} 할인 장부 dc {dc:.2f} ≠ 기록 {want:.2f} — Sales 화면 입력 날짜 확인")
    raw.update(s)
    raw["pipeline"] = [o.to_dict() for o in pipe if o.arrival > as_of]
    for p in C.PRODUCTS:
        raw["plans"][p] = {d: n for d, n in raw.get("plans", {}).get(p, {}).items() if to_date(d) > as_of}
    save_state(raw)
    add_demand(sync.demand_from_ledger(led))
    print(f"as_of {s['as_of']} 운영 후: 자재 {s['material']}  완제품 {s['fg']}")
    print(f"입고 예정 발주: {raw['pipeline']}")
    print(f"입력된 생산: {raw['plans']}")
    if warn:
        print("⚠️ 기록과 장부가 다름 — 게임 화면에서 확인할 것:")
        print("\n".join("  - " + w for w in warn))
    else:
        print("✓ 장부의 입고·생산·할인이 기록과 모두 일치")


# ------------------------------------------------------------------ 새 라운드
def cmd_new_round(a):
    """새 라운드 state.json 초기화 (기존 파일은 백업). as_of = 첫 발주 가능일 전날, 초기 자재 보유."""
    from ksh.planner import first_order_day
    from ksh.data import DATA
    path = DATA / "state.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        (DATA / f"state_{old.get('round', 'old')}_final.json").write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    fod = first_order_day(a.round)
    raw = {"round": a.round, "as_of": add(fod, -1).isoformat(), "material": dict(C.INIT_MATERIAL),
           "fg": {p: 0 for p in C.PRODUCTS}, "pipeline": [], "plans": {p: {} for p in C.PRODUCTS},
           "_note": "as_of 날짜 20시 운영이 끝난 뒤 상태. 라운드 전에는 초기 자재(라운드 시작 전날 무상 입고)를 보유로 본다."}
    save_state(raw)
    print(f"{a.round} 시작 준비: 첫 발주 가능일 {fod} → 그날 'python run.py today' (주간계획 + 선발주)")


# ------------------------------------------------------------------ 교대
def cmd_handoff(a):
    import zipfile
    from ksh.data import DATA, ROOT
    raw = load_state()
    as_of = to_date(raw["as_of"])
    nxt = [add(as_of, i) for i in range(1, 8)]
    L = [f"# 인수인계 메모 — {raw['round']} / {as_of} 운영 후 기준", "",
         "## 지금 상태",
         f"- 자재: " + ", ".join(f"{m} {v:,}" for m, v in raw["material"].items()),
         f"- 완제품: " + ", ".join(f"{p} {v:,}" for p, v in raw["fg"].items()), "",
         "## 도착 예정 발주 (게임 Material 목록과 같아야 함)"]
    for o in sorted((Order.from_dict(x) for x in raw.get("pipeline", [])), key=lambda o: o.arrival):
        L.append(f"- {o.material} {o.kind} {o.qty:,} (발주 {o.order_date} → 도착 {o.arrival})")
    L += ["", "## 입력된 생산계획 (다음 7일)", "| 날짜 | P1 jobs | P2 jobs |", "|---|---|---|"]
    for d in nxt:
        L.append(f"| {d} | {raw['plans'].get('P1', {}).get(d.isoformat(), '-')} | {raw['plans'].get('P2', {}).get(d.isoformat(), '-')} |")
    outs = sorted(OUTPUTS.glob("today_*.md"))
    L += ["", f"## 마지막 입력안: {outs[-1].name if outs else '없음'}", "",
          "## 받은 사람 할 일",
          "1. 이 압축을 풀고, 넘긴 사람은 자기 폴더를 더 이상 쓰지 않는다",
          "2. 다음 날 16시 이후 장부 복사 → `python run.py sync --ledger-text inbox/ledger.txt` → '✓ 모두 일치' 확인",
          "3. 경고가 뜨면 넘긴 사람에게 바로 확인", "4. 운영 절차는 OPERATOR_GUIDE.md"]
    (ROOT / "HANDOFF.md").write_text("\n".join(L), encoding="utf-8")
    # 이름 규칙: KSH_IOG_YYYYMMDD (마지막으로 today 를 돌린 날짜). zip 이름 = 압축 안 폴더 이름
    tag = outs[-1].stem.replace("today_", "").replace("-", "") if outs else as_of.strftime("%Y%m%d")
    name = f"KSH_IOG_{tag}"
    out = ROOT.parent / f"{name}.zip"
    skip = {"__pycache__", ".pytest_cache", "archive"}
    bad = [str(f.relative_to(ROOT)) for f in ROOT.rglob("*")
           if not (set(f.relative_to(ROOT).parts) & skip) and not str(f.relative_to(ROOT)).isascii()]
    if bad:
        print("⚠️ 영어가 아닌 파일·폴더 이름이 있어 압축하지 않음 (맥↔윈도우에서 이름이 깨짐). 영어로 바꾼 뒤 다시 실행:")
        print("\n".join("  - " + b for b in bad))
        return
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ROOT.rglob("*"):
            if f.is_file() and not (set(f.relative_to(ROOT).parts) & skip) and not f.name.startswith(".") and f.suffix != ".pyc":
                z.write(f, Path(name) / f.relative_to(ROOT)); n += 1
    print("\n".join(L))
    print(f"\n압축: {out} ({n}개 파일) → 다음 담당자에게 전달")


# ------------------------------------------------------------------ 팀원 예측
def cmd_forecast(a):
    import csv
    from ksh.calendar import has_demand, next_week
    from ksh.forecast import last_known
    raw = load_state()
    today = to_date(a.date) if a.date else add(to_date(raw["as_of"]), 1)
    hist = load_history()
    if a.template:
        week = next_week(today)
        path = Path("inbox") / f"forecast_{today}.csv"
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "product", "value", "참고_마지막종가"])
            for p in C.PRODUCTS:
                _, v = last_known(hist, p, today)
                for d in week:
                    if has_demand(p, d):
                        w.writerow([d.isoformat(), p, "", int(v)])
        print(f"양식: {path}  (value 칸만 채우기. P1=삼성전자 종가, P2=BTC 종가. 빈칸은 naive)")
        return
    import pandas as pd
    src = pd.read_csv(a.load)
    src = src[pd.to_numeric(src["value"], errors="coerce").notna()]
    out = Path("data") / "external_forecast.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["date", "product", "value", "submitted"])
    new = pd.DataFrame({"date": src["date"], "product": src["product"], "value": src["value"].astype(float),
                        "submitted": today.isoformat()})
    pd.concat([old, new]).to_csv(out, index=False)
    print(f"등록 {len(new)}개 (제출일 {today}) → {out}")


def cmd_accuracy(a):
    """팀원 예측 vs naive(제출일 마지막 종가). 실제값이 나온 날만. 결과로 반영 비율 w 를 정해 data/ext_weight.json 에 저장."""
    import pandas as pd
    from ksh.forecast import last_known
    path = Path("data") / "external_forecast.csv"
    if not path.exists():
        print("등록된 팀원 예측 없음"); return
    ext = pd.read_csv(path)
    hist = load_history()
    act = {(to_date(r.date), r.product): float(r.demand) for r in hist.itertuples(index=False)}
    rows = []
    for r in ext.itertuples(index=False):
        d, sub = to_date(r.date), to_date(r.submitted)
        if (d, r.product) not in act:
            continue
        _, naive = last_known(hist, r.product, sub)
        y = act[(d, r.product)]
        rows.append({"date": d, "product": r.product, "actual": y, "team": r.value, "naive": naive,
                     "e_team": r.value - y, "e_naive": naive - y})
    if not rows:
        print("아직 실제값이 나온 예측이 없음"); return
    df = pd.DataFrame(rows).drop_duplicates(["date", "product"], keep="last")
    lines = ["# 팀원 예측 정확도", "", "| 제품 | 개수 | 팀원 MAPE | naive MAPE | 반영 비율 w |", "|---|---|---|---|---|"]
    weights = {}
    for p, g in df.groupby("product"):
        mt = (g["e_team"].abs() / g["actual"]).mean()
        mn = (g["e_naive"].abs() / g["actual"]).mean()
        # 최소제곱 결합 가중치 (예측 결합 이론), 표본이 적으면 0.5 쪽으로 당김
        diff = g["e_naive"] - g["e_team"]
        w_opt = float((g["e_naive"] * diff).sum() / max((diff ** 2).sum(), 1e-9))
        n = len(g)
        w = min(max((n * w_opt + 5 * C.EXT_WEIGHT.get(p, 0.5)) / (n + 5), 0.0), 1.0)   # 표본 적으면 설정값 쪽으로
        weights[p] = round(w, 2)
        lines.append(f"| {p} | {n} | {mt:.2%} | {mn:.2%} | {w:.2f} |")
    lines += ["", "| 날짜 | 제품 | 실제 | 팀원 | naive |", "|---|---|---|---|---|"]
    for r in df.sort_values(["product", "date"]).itertuples(index=False):
        lines.append(f"| {r.date} | {r.product} | {r.actual:,.0f} | {r.team:,.0f} | {r.naive:,.0f} |")
    (Path("data") / "ext_weight.json").write_text(json.dumps(weights), encoding="utf-8")
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "forecast_accuracy.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:4 + len(weights)]))
    print(f"반영 비율 저장: {weights}")


# ------------------------------------------------------------------ today
def cmd_today(a):
    raw = load_state()
    rnd = a.round or raw["round"]
    today = to_date(a.date) if a.date else add(to_date(raw["as_of"]), 1)
    if add(to_date(raw["as_of"]), 1) != today:
        print(f"⚠️ state.json as_of={raw['as_of']} 인데 오늘={today}. 'python run.py sync' 를 먼저 하세요.")
    if a.demand:
        add_demand([(today, kv.split("=")[0], int(kv.split("=")[1])) for kv in a.demand])
    hist = load_history()
    hist = hist[hist["date"] <= today]
    from ksh.calendar import has_demand, round_bounds as _rb
    r_s, r_e = _rb(rnd)
    missing = [p for p in C.PRODUCTS if has_demand(p, today) and r_s <= today <= r_e
               and not ((hist["product"] == p) & (hist["date"] == today)).any()]
    if missing:
        print(f"⚠️⚠️ 오늘({today}) 수요가 없음: {missing}. 16시 이후 게임 Demand 화면 실제값을 "
              f"`--demand P1=값 P2=값` 으로 넣고 다시 돌리세요. (지금 결과는 하루 전 정보 기준)")
    # 오늘 이미 record 한 발주는 빼고 계산 → 하루에 몇 번을 돌려도 같은 기준의 '전체 권장안'이 나오고,
    # 파일은 today_<날짜>.md / form_<날짜>.json 하나에 덮어써진다 (마지막 실행만 남음). state.json 은 건드리지 않는다.
    raw = dict(raw, pipeline=[o for o in raw.get("pipeline", []) if o.get("order_date") != today.isoformat()])
    st, plans = state_obj(raw), plans_obj(raw)
    lines = [f"# KSH IOG — {today} ({'월화수목금토일'[today.weekday()]}) 입력안", ""]
    if missing:
        lines += [f"> ⚠️ 오늘 수요 {missing} 미입력 상태로 계산함 — `--demand` 로 넣고 다시 돌릴 것", ""]
    form = {"date": today.isoformat(), "round": rnd}
    locked_until = week_of(today)[-1]

    # ---- 토요일(또는 --week): 다음 주 계획
    if today.weekday() == 5 or a.week:
        wp = planner.plan_week(st, hist, today, rnd, plans, n_scen=a.scenarios)
        locked_until = wp.week[-1]
        for p in C.PRODUCTS:
            plans[p].update(wp.jobs[p])
        lines += ["## 1. 다음 주 수요예측 (Demand forecasting 화면, Auto OFF)", "",
                  "| 날짜 | P1 | P2 |", "|---|---|---|"]
        for d in wp.week:
            lines.append(f"| {d} ({'월화수목금토일'[d.weekday()]}) | {W(wp.forecast['P1'][d])} | {W(wp.forecast['P2'][d])} |")
        lines += ["", "P1 휴장일·주말은 0 (정확도 계산에서 빠짐). 값 = 팀원 예측(등록됐으면 그대로), 없으면 마지막 확정 종가(naive).", "",
                  "## 2. 다음 주 생산 (Production 화면, Auto OFF)", "",
                  "| 날짜 | P1 jobs | P2 jobs |", "|---|---|---|"]
        for d in wp.week:
            lines.append(f"| {d} | {wp.jobs['P1'][d]} | {wp.jobs['P2'][d]} |")
        e = wp.expected
        lines += ["", f"기대 비용(시나리오 {a.scenarios}개 평균): 생산 {W(e['prod'])} · 보관 {W(e['hold'])} · "
                      f"결품비 {W(e['short'])} · 못 판 매출 {W(e['lost'])} · 긴급 M2 {W(e['urgent_M2'])}개", "",
                  "## 3. 작업순서 (Job sequence 칸에 그대로 붙여넣기)", ""]
        form["forecast"] = {p: {d.isoformat(): v for d, v in wp.forecast[p].items()} for p in C.PRODUCTS}
        form["production"] = {p: {d.isoformat(): n for d, n in wp.jobs[p].items()} for p in C.PRODUCTS}
        form["sequence"] = {p: {} for p in C.PRODUCTS}
        for p in C.PRODUCTS:
            for d in wp.week:
                n = wp.jobs[p][d]
                if n <= 0:
                    continue
                P = ptable_for(p, d, n)
                sec = a.ig_seconds_p1 if p == "P1" else a.ig_seconds        # P1은 하한 시간대에 못 닿는 날이 많아 더 오래 탐색
                seq, ms, info = best_sequence(P, seconds=sec)
                s_ms, n_ms, lb = spt(P)[1], neh(P)[1], lower_bound(P)
                form["sequence"][p][d.isoformat()] = to_input_string(seq)
                lines += [f"### {d} {p} — {n} jobs: makespan {W(ms)} (SPT {W(s_ms)} · NEH {W(n_ms)} · 하한 {W(lb)}, "
                          f"인건비 {ms // 100}시간)", "", "```", to_input_string(seq), "```", ""]
                print(f"  {d} {p} {n} jobs → makespan {ms} (SPT {s_ms}, NEH {n_ms}, LB {lb})", flush=True)

    # ---- 자재 (매일)
    mp = planner.plan_materials(st, hist, today, rnd, plans, n_scen=min(a.scenarios, 1000), locked_until=locked_until)
    key = {("M1", "normal"): "M1 Normal", ("M2", "normal"): "M2 Normal", ("M2", "urgent"): "M2 Urgent",
           ("M3", "normal"): "M3 Normal"}
    vals = {k: 0 for k in key.values()}
    for m, pl in mp.items():
        for kind, q in pl.today_orders().items():
            vals[key[(m, kind)]] += q
    form["material"] = vals
    lines += ["## 4. 오늘 자재 발주 (Material 화면, Auto OFF)", "", "| 칸 | 값 | 도착 |", "|---|---|---|"]
    for (m, kind), name in key.items():
        lines.append(f"| {name} | **{W(vals[name])}** | {add(today, C.LEAD[(m, kind)])} |")
    lines += ["", "### 앞으로의 발주 계획 (매일 다시 계산 — 참고용)", "", "| 자재 | 발주일 | 종류 | 수량 | 도착 |", "|---|---|---|---|---|"]
    for m, pl in mp.items():
        for arr, kind, od, q, _ in pl.arrivals:
            lines.append(f"| {m} | {od} | {kind} | {W(q)} | {arr} |")
    risky = [(m, d, p) for m, pl in mp.items() for d, p in zip(pl.days, pl.stockout_prob) if p >= 0.02 and d <= locked_until]
    if risky:
        lines += ["", "⚠️ 확정된 주인데 자재 부족 확률이 있는 날:"] + [f"- {m} {d}: {p:.0%}" for m, d, p in risky]

    # ---- 할인
    dem_today = {p: int(hist[(hist["product"] == p) & (hist["date"] == today)]["demand"].sum()) for p in C.PRODUCTS}
    if any(dem_today.values()):
        fg_av = {p: st.fg[p] + plans[p].get(today, 0) * C.JOB_SIZE for p in C.PRODUCTS}
        disc = planner.plan_discount(fg_av, dem_today, today, rnd)
        form["discount"] = {p: r for p, (r, g) in disc.items()}
        lines += ["", "## 5. 할인 (Sales 화면)", ""] + [
            f"- {p}: {'할인 없음' if r == 0 else f'{r:.0%} (기대 이득 {W(g)}원)'}" for p, (r, g) in disc.items()]

    lines += ["", "## 입력 전 체크리스트", "",
              "- [ ] Material / Production / Demand / Sales 화면 **Auto OFF** (켜져 있으면 입력이 무시됨)",
              "- [ ] 입력 화면의 날짜가 맞는지 (자재 = 오늘, 할인 = 내일 판매분)",
              "- [ ] 저장 후 목록에 값이 보이는지 확인 → `python run.py record` (할인 넣었으면 `--discount P1=0.0x`)",
              "- [ ] 다음 날 16시: 장부 복사 → `python run.py sync --ledger-text inbox/ledger.txt` 경고 0개 확인"]
    OUTPUTS.mkdir(exist_ok=True)
    md = OUTPUTS / f"today_{today}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    (OUTPUTS / f"form_{today}.json").write_text(json.dumps(form, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {md}")


# ------------------------------------------------------------------ record
def cmd_record(a):
    raw = load_state()
    today = to_date(a.date) if a.date else add(to_date(raw["as_of"]), 1)
    form = json.loads((OUTPUTS / f"form_{today}.json").read_text(encoding="utf-8"))
    mat = dict(form.get("material", {}))
    for kv in a.override or []:
        k, v = kv.split("=")
        mat[k.replace("_", " ")] = int(v)
    # 같은 날 record 를 다시 돌려도(16시 이후 재입력 등) 발주가 중복 기록되지 않도록 그날 기록을 먼저 지운다
    raw["pipeline"] = [o for o in raw.get("pipeline", []) if o.get("order_date") != today.isoformat()]
    for name, q in mat.items():
        if q > 0:
            m, kind = name.split()
            raw.setdefault("pipeline", []).append({"material": m, "order_date": today.isoformat(), "qty": int(q),
                                                   "kind": kind.lower()})
    if form.get("production") and (today.weekday() == 5 or a.with_production):
        for p, byday in form["production"].items():
            raw.setdefault("plans", {}).setdefault(p, {}).update(byday)
    elif form.get("production"):
        print("ℹ️ 생산계획은 토요일에만 기록 (오늘 것은 초안). 기록하려면 --with-production")
    for kv in a.discount or []:                          # 예: --discount P1=0.02  (게임 규칙: 다음 날 판매에 적용)
        p, r = kv.split("=")
        raw.setdefault("discounts", {}).setdefault(p, {})[add(today, 1).isoformat()] = float(r)
    save_state(raw)
    print("기록 완료:", {"자재": mat, "생산": form.get("production", {})})


# ------------------------------------------------------------------ replay / bench
def cmd_replay(a):
    from ksh.policies import BaselinePolicy, KshPolicy
    from ksh.replay import replay, windows
    hist = load_history()
    ws = windows(hist)
    idx = [int(i) for i in a.windows.split(",")] if a.windows else range(len(ws))
    diffs = []
    for i in idx:
        s, e = ws[i]
        b = replay(BaselinePolicy(), hist, s, e)
        k = replay(KshPolicy(n_week=500, n_mat=300), hist, s, e)
        diffs.append(k["net"] - b["net"])
        print(f"{i:2d} {s}~{e}  기존 {b['net'] / 1e6:7.1f}M  새 {k['net'] / 1e6:7.1f}M  차이 {diffs[-1] / 1e6:+6.1f}M", flush=True)
    print(f"평균 차이 {np.mean(diffs) / 1e6:+.1f}M, 이긴 구간 {sum(d > 0 for d in diffs)}/{len(diffs)}")


def cmd_bench(a):
    from ksh.schedule import iterated_greedy
    P = ptable_for(a.product, dt.date(2026, 10, 5 + C.WEEKDAYS.index(a.day)), a.jobs)
    print("SPT", spt(P)[1], "NEH", neh(P)[1], "하한", lower_bound(P))
    s, v, info = best_sequence(P, seconds=a.seconds)
    print("IG-pLS(병렬)", v, info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync"); s.add_argument("--fetch", action="store_true"); s.add_argument("--html-dir"); s.add_argument("--round")
    s.add_argument("--ledger-text", help="장부 화면 복사 텍스트 파일")
    fc = sub.add_parser("forecast"); fc.add_argument("--template", action="store_true"); fc.add_argument("--load"); fc.add_argument("--date")
    sub.add_parser("accuracy")
    nr = sub.add_parser("new-round"); nr.add_argument("round")
    t = sub.add_parser("today"); t.add_argument("--date"); t.add_argument("--round"); t.add_argument("--demand", nargs="*")
    t.add_argument("--week", action="store_true", help="토요일이 아니어도 다음 주 계획 초안 만들기")
    t.add_argument("--ig-seconds", type=float, default=20.0); t.add_argument("--ig-seconds-p1", type=float, default=90.0)
    t.add_argument("--scenarios", type=int, default=2000)
    r = sub.add_parser("record"); r.add_argument("--date"); r.add_argument("--override", nargs="*", help="예: M2_Urgent=350000")
    r.add_argument("--discount", nargs="*", help="오늘 Sales 화면에 넣은 할인 (다음 날 적용). 예: P1=0.02")
    r.add_argument("--with-production", action="store_true", help="토요일이 아닌 날에 입력한 주간 생산계획도 기록")
    sub.add_parser("handoff", help="교대용 압축 파일 + 인수인계 메모 만들기")
    rp = sub.add_parser("replay"); rp.add_argument("--windows")
    b = sub.add_parser("bench"); b.add_argument("--product", default="P1"); b.add_argument("--day", default="thu")
    b.add_argument("--jobs", type=int, default=280); b.add_argument("--seconds", type=float, default=20)
    a = ap.parse_args()
    {"sync": cmd_sync, "today": cmd_today, "record": cmd_record, "replay": cmd_replay, "bench": cmd_bench,
     "forecast": cmd_forecast, "accuracy": cmd_accuracy, "new-round": cmd_new_round, "handoff": cmd_handoff}[a.cmd](a)


if __name__ == "__main__":
    main()

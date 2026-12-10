"""결정론적 도구 모음 (LLM 없이 동작).

LangGraph 노드가 호출하며, 호출 내역은 trace 의 steps 로 남는다.
- Geo: 지역 → 이동시간 (data/travel_times.json, 예제용 가상 값)
- find_conflicts: 겹침 + 이동시간(+버퍼) 부족 검사
- policy_violations / location_check: 사용자 선호(preferences.json) 위반 검사
- find_alternatives / find_focus_blocks: 바로 쓸 수 있는 대안 슬롯 생성
"""
from __future__ import annotations

from datetime import datetime, timedelta, time as dtime

FMT = "%Y-%m-%dT%H:%M"
DOW = "월화수목금토일"
UNKNOWN_TRAVEL_MIN = 30  # 지역을 모를 때 가정값 (assumed=True 로 표시됨)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, FMT)


def iso(d: datetime) -> str:
    return d.strftime(FMT)


def pretty(d: datetime) -> str:
    return f"{d.month}/{d.day}({DOW[d.weekday()]}) {d:%H:%M}"


def pretty_range(s: datetime, e: datetime) -> str:
    return f"{pretty(s)}~{e:%H:%M}"


def hhmm(s: str) -> dtime:
    h, m = s.split(":")
    return dtime(int(h), int(m))


def norm(s: str | None) -> str:
    return "".join((s or "").split())


def by_id(calendar: list[dict], event_id: str | None) -> dict | None:
    return next((e for e in calendar if e["id"] == event_id), None)


class Geo:
    def __init__(self, matrix: dict):
        self.m = {k: v for k, v in matrix.items() if not k.startswith("_")}
        self.regions = list(self.m)

    def region_of(self, loc: str | None) -> str | None:
        for r in self.regions:
            if loc and r in loc:
                return r
        return None

    def minutes(self, a: str | None, b: str | None) -> tuple[int, bool]:
        """(편도 분, 가정 여부)"""
        ra, rb = self.region_of(a), self.region_of(b)
        if ra is None or rb is None:
            return UNKNOWN_TRAVEL_MIN, True
        if ra == rb:
            return 0, False
        return self.m.get(ra, {}).get(rb, self.m.get(rb, {}).get(ra, UNKNOWN_TRAVEL_MIN)), False


# ---------------------------------------------------------------- 검사 도구
def find_conflicts(start, end, loc, calendar, prefs, geo, ignore_id=None) -> list[dict]:
    """후보 구간 [start,end] 이 기존 일정과 겹치거나, 이동시간+버퍼가 모자란지 검사."""
    out = []
    buf = prefs["travel_buffer_min"]
    for e in calendar:
        if e["id"] == ignore_id:
            continue
        s, en = parse_dt(e["start"]), parse_dt(e["end"])
        if start < en and s < end:
            out.append({"type": "overlap", "with": e["id"], "title": e["title"],
                        "kind": e.get("kind"), "detail": f"{pretty_range(s, en)} 와 겹침"})
            continue
        gap = (start - en).total_seconds() / 60 if en <= start else (s - end).total_seconds() / 60
        travel, assumed = geo.minutes(loc, e.get("location"))
        need = travel + buf if travel > 0 else 0
        if gap < need:
            out.append({"type": "travel_gap", "with": e["id"], "title": e["title"],
                        "kind": e.get("kind"), "need_min": need, "gap_min": int(gap),
                        "detail": f"{e['title']}({pretty_range(s, en)})와 이동 {travel}분+여유 {buf}분 필요, 간격 {int(gap)}분"
                                  + (" [이동시간 가정값]" if assumed else "")})
    return out


def policy_violations(start, end, kind, prefs) -> list[str]:
    v = []
    if kind == "work":
        ws, we = hhmm(prefs["work_hours"]["start"]), hhmm(prefs["work_hours"]["end"])
        if start.time() < ws or end.time() > we or end.date() != start.date():
            v.append(f"근무시간 밖({prefs['work_hours']['start']}~{prefs['work_hours']['end']})")
        if DOW[start.weekday()] in prefs["exclude"].get("no_meeting_weekdays", []):
            v.append(f"회의 제외 요일({DOW[start.weekday()]})")
    for pb in prefs["exclude"].get("protected_blocks", []):
        ps = datetime.combine(start.date(), hhmm(pb["start"]))
        pe = datetime.combine(start.date(), hhmm(pb["end"]))
        if start < pe and ps < end:
            v.append(f"보호 시간대({pb['title']} {pb['start']}~{pb['end']}) 침범")
    return v


def location_check(new_loc: str, prefs, geo) -> dict:
    region = geo.region_of(new_loc)
    home = prefs["home_region"]
    t, assumed = geo.minutes(home, new_loc)
    reasons, hard, soft = [], False, False
    if t > prefs["max_one_way_travel_min"]:
        hard = True
        reasons.append(f"{home}→{region or '미상'} 편도 {t}분 > 허용 {prefs['max_one_way_travel_min']}분")
    if region and region not in prefs["preferred_regions"]:
        soft = True
        reasons.append(f"선호 지역({', '.join(prefs['preferred_regions'])}) 밖: {region}")
    return {"region": region, "travel_min": t, "assumed": assumed, "hard": hard, "soft": soft, "reasons": reasons}


# ---------------------------------------------------------------- 대안 생성
def _day_range(kind: str, prefs) -> tuple[dtime, dtime]:
    if kind == "work":
        return hhmm(prefs["work_hours"]["start"]), hhmm(prefs["work_hours"]["end"])
    return dtime(8, 0), dtime(22, 0)


def find_alternatives(duration_min, loc, kind, around: datetime, calendar, prefs, geo,
                      ignore_id=None, exclude_starts=(), k=3, horizon_days=3, min_spacing_min=90) -> list[dict]:
    """around 에 가까운 순으로, 충돌·선호 위반 없는 슬롯 k개 (서로 min_spacing 이상 떨어뜨림)."""
    lo, hi = _day_range(kind, prefs)
    cands = []
    for off in range(horizon_days + 1):
        day = around.date() + timedelta(days=off)
        t = datetime.combine(day, lo)
        last = datetime.combine(day, hi)
        while t + timedelta(minutes=duration_min) <= last:
            end = t + timedelta(minutes=duration_min)
            if t not in exclude_starts and t > around - timedelta(days=1):
                if not policy_violations(t, end, kind, prefs) and \
                        not find_conflicts(t, end, loc, calendar, prefs, geo, ignore_id):
                    cands.append({"start": t, "end": end, "score": abs((t - around).total_seconds()) / 60})
            t += timedelta(minutes=30)
    cands.sort(key=lambda c: (c["score"], c["start"]))
    picked = []
    for c in cands:
        if all(abs((c["start"] - p["start"]).total_seconds()) / 60 >= min_spacing_min for p in picked):
            picked.append(c)
        if len(picked) == k:
            break
    return [{"start": iso(c["start"]), "end": iso(c["end"]), "label": pretty_range(c["start"], c["end"]),
             "distance_min": int(c["score"])} for c in picked]


def find_focus_blocks(now: datetime, due: datetime, need_min: int, loc: str, calendar, prefs, geo,
                      earliest: datetime | None = None) -> list[dict]:
    """마감 전 집중 블록(들). 빠른 순으로 채우고, 블록 사이 30분 휴식, 마감 안전마진 확보."""
    margin = timedelta(minutes=prefs["deadline_safety_margin_min"])
    max_block = prefs["focus_block_max_min"]
    cursor = earliest or (now + timedelta(minutes=30))
    cursor = cursor.replace(second=0, microsecond=0)
    cursor += timedelta(minutes=(-cursor.minute) % 30)
    remaining, blocks, tmp = need_min, [], [dict(e) for e in calendar]
    lo, hi = _day_range("work", prefs)
    while remaining > 0 and cursor + timedelta(minutes=30) <= due - margin:
        placed = False
        d = min(remaining, max_block)
        while d >= 30 and not placed:
            end = cursor + timedelta(minutes=d)
            same_day = cursor.date() == end.date()
            if same_day and cursor.time() >= lo and end.time() <= hi and end <= due - margin \
                    and not policy_violations(cursor, end, "work", prefs) \
                    and not find_conflicts(cursor, end, loc, tmp, prefs, geo):
                blocks.append({"start": iso(cursor), "end": iso(end), "minutes": d, "label": pretty_range(cursor, end)})
                tmp.append({"id": f"_f{len(blocks)}", "title": "집중", "start": iso(cursor), "end": iso(end),
                            "location": loc, "kind": "work"})
                remaining -= d
                cursor = end + timedelta(minutes=30)
                placed = True
            d -= 30
        if not placed:
            cursor += timedelta(minutes=30)
    return blocks if remaining <= 0 else []

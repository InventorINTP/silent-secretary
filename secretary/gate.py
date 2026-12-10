"""침묵(SILENT) 게이트: '묻기 전에 먼저 판단'의 핵심.

반환 verdict
- SILENT : 사용자를 방해하지 않는다 (광고 / 이미 반영 / 이미 처리 / 너무 이른 마감 / 무관)
- HOLD   : 지금은 판단할 근거가 부족 → 아무 행동도 하지 않고 보류, 후속 정보 대기
- ACT    : 실제로 영향이 있는 변화 → 분석·대안 생성·승인 요청 단계로 진행
"""
from __future__ import annotations

from .memory import DecisionMemory
from .tools import by_id, norm, parse_dt


def plan_for(category: str | None) -> list[str]:
    """카테고리별 기본 실행 계획(규칙 폴백 및 오프라인 정책 모델이 사용)."""
    mid = {"deadline": ["마감 전 집중 블록 탐색", "일정 등록안 작성"],
           "correction": ["이전 판단 대체", "정정 내용으로 재평가", "필요 시 대안·초안 작성"],
           }.get(category, ["대안 슬롯 탐색", "대안 일정표·회신 초안 작성"])
    return ["캘린더 조회", "충돌·선호 검사"] + mid + ["사용자 승인 요청(Approve/Reject)", "승인 시에만 실행, 결과 trace 기록"]


def fingerprint(ex: dict) -> str:
    if ex["source"] == "task_deadline":
        return f"deadline|{ex['title']}|{ex['due']}"
    return f"change|{ex['cal_ref']}|{norm(ex['new_location'])}|{ex['new_start']}|{ex['new_end']}"


def _v(verdict, code, reason, **kw):
    return {"verdict": verdict, "reason_code": code, "reason": reason, **kw}


def evaluate(ex: dict, calendar: list[dict], prefs: dict, memory: DecisionMemory, now) -> dict:
    fp = fingerprint(ex)

    # ---------------- 할 일 마감
    if ex["source"] == "task_deadline":
        if ex.get("status") == "done":
            return _v("SILENT", "task_done", "이미 완료된 할 일")
        hours = (parse_dt(ex["due"]) - now).total_seconds() / 3600
        if hours < 0:
            return _v("HOLD", "overdue", "마감이 이미 지났음 — 자동 계획 불가, 사용자 판단 필요")
        if hours > prefs["deadline_alert_hours"]:
            return _v("SILENT", "deadline_far", f"마감까지 {hours:.0f}시간 > 알림 기준 {prefs['deadline_alert_hours']}시간")
        prev = memory.handled(fp)
        if prev:
            return _v("SILENT", "already_handled", f"이미 처리됨({prev['event_id']}: {prev['outcome']})")
        return _v("ACT", "deadline_imminent", f"마감까지 {hours:.1f}시간 — 작업 시간 확보 필요", category="deadline", fingerprint=fp)

    # ---------------- 일정 변경 / 공지 메일
    cal = by_id(calendar, ex["cal_ref"]) if ex["cal_ref"] else None
    if cal is None:
        if ex["is_promo"]:
            return _v("SILENT", "promo", "광고/프로모션 (제외 키워드·발신자 규칙)")
        if ex["change_signal"]:
            return _v("HOLD", "info_insufficient", "변경 신호는 있으나 대상 일정·새 시각/장소를 특정할 수 없음")
        return _v("SILENT", "irrelevant", "캘린더와 무관한 메일")

    diffs = {}
    if ex["new_start"] and (ex["new_start"] != cal["start"] or ex["new_end"] != cal["end"]):
        diffs["time"] = (f"{cal['start']}~{cal['end'][11:]}", f"{ex['new_start']}~{ex['new_end'][11:]}")
    if ex["new_location"]:
        nl, cl = norm(ex["new_location"]), norm(cal["location"])
        if not (nl == cl or nl in cl):
            diffs["location"] = (cal["location"], ex["new_location"])
    if not diffs:
        return _v("SILENT", "already_applied", "캘린더에 이미 같은 내용이 반영되어 있음(실질 변화 없음)")

    prev = memory.handled(fp)
    if prev:
        return _v("SILENT", "already_handled", f"같은 건을 이미 처리함({prev['event_id']}: {prev['outcome']})")

    if ex["is_correction"]:
        prior = memory.latest_for(ex["cal_ref"])
        return _v("ACT", "correction", "정정 공지 — 이전 판단을 대체하고 재평가",
                  category="correction", diffs=diffs, fingerprint=fp,
                  supersedes=prior["event_id"] if prior else None)

    cat = "time_change" if "time" in diffs else "location_change"
    return _v("ACT", "effective_change", "캘린더와 달라지는 실질 변경", category=cat, diffs=diffs, fingerprint=fp)

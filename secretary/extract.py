"""입력 이벤트 → 공통 extraction 구조. 이메일은 규칙(정규식) 기반으로 파싱한다.

실제 서비스에서는 이 단계를 LLM 구조화 출력으로 바꿀 수 있지만, 재현성을 위해
예제 재생 모드는 LLM 없이도 같은 결과가 나오도록 규칙 기반으로 구현했다.
"""
from __future__ import annotations

import re
from datetime import timedelta

from .tools import by_id, iso, parse_dt

CHANGE_WORDS = ("변경", "조정", "연기", "취소", "이동", "정정")

_RE_CORRECTION_LOC = re.compile(r"(?:이|가)\s*아니라\s*([^\n.]+?)(?:입니다|이에요|임|으로|로\s*정정)")
_RE_LOC_CHANGE = re.compile(r"장소(?:는|가|:)?\s*:?\s*([^\n.]+?)\s*(?:으로|로)\s*(?:변경|이동)")
_RE_LOC_STATE = re.compile(r"장소(?:는|:)\s*([^\n.]+?)\s*(?:입니다|이에요|임)")
_RE_TIME_SHIFT = re.compile(r"(\d{1,2}:\d{2})\s*(?:→|->|에서)\s*(\d{1,2}:\d{2})")
_RE_DATE = re.compile(r"(\d{1,2})월\s*(\d{1,2})일")


def _match_calendar(text: str, calendar: list[dict]) -> dict | None:
    hits = [e for e in calendar if e["title"] in text]
    return max(hits, key=lambda e: len(e["title"])) if hits else None


def _is_promo(sender: str, text: str, prefs: dict) -> bool:
    ex = prefs["exclude"]
    return any(s in sender for s in ex["senders"]) or any(k in text for k in ex["keywords"])


def extract(event: dict, calendar: list[dict], prefs: dict) -> dict:
    ex = {"source": event["type"], "cal_ref": None, "new_location": None, "new_start": None,
          "new_end": None, "is_correction": False, "is_promo": False, "change_signal": False,
          "sender": event.get("from") or event.get("organizer_email"), "title": event.get("title")}

    if event["type"] == "calendar_update":
        cal = by_id(calendar, event["ref_event_id"])
        ex["cal_ref"] = event["ref_event_id"]
        ch = event.get("changes", {})
        ex["new_location"] = ch.get("location")
        ex["new_start"] = ch.get("start")
        ex["new_end"] = ch.get("end")
        if ex["new_start"] and not ex["new_end"] and cal:  # 시작만 오면 기존 길이 유지
            dur = parse_dt(cal["end"]) - parse_dt(cal["start"])
            ex["new_end"] = iso(parse_dt(ex["new_start"]) + dur)
        ex["change_signal"] = True
        ex["title"] = cal["title"] if cal else None
        ex["sender"] = event.get("organizer_email")
        return ex

    if event["type"] == "task_deadline":
        ex.update(due=event["due"], estimated_min=event.get("estimated_min", 60),
                  status=event.get("status", "open"))
        return ex

    # ---- email
    text = f"{event.get('subject', '')}\n{event.get('body', '')}"
    cal = _match_calendar(text, calendar)
    ex["is_correction"] = "정정" in event.get("subject", "")
    ex["change_signal"] = any(w in text for w in CHANGE_WORDS)
    ex["is_promo"] = _is_promo(event.get("from", ""), text, prefs)
    if cal:
        ex["cal_ref"] = cal["id"]
        ex["title"] = cal["title"]
        for rx in (_RE_CORRECTION_LOC, _RE_LOC_CHANGE, _RE_LOC_STATE):
            m = rx.search(text)
            if m:
                ex["new_location"] = m.group(1).strip()
                break
        m = _RE_TIME_SHIFT.search(text)
        if m:
            old_start = parse_dt(cal["start"])
            h, mi = (int(x) for x in m.group(2).split(":"))
            d = _RE_DATE.search(text)
            day = old_start.replace(month=int(d.group(1)), day=int(d.group(2))) if d else old_start
            ns = day.replace(hour=h, minute=mi)
            ex["new_start"] = iso(ns)
            ex["new_end"] = iso(ns + (parse_dt(cal["end"]) - old_start))
    return ex

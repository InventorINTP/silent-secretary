"""처리 이력 메모리: '이미 처리된 건' 판별과 정정(correction) 연결에 사용."""
from __future__ import annotations

HANDLED = {"PROCESSED", "CORRECTED", "REJECTED"}


class DecisionMemory:
    def __init__(self):
        self.decisions: list[dict] = []

    def add(self, d: dict) -> None:
        self.decisions.append(d)

    def handled(self, fingerprint: str) -> dict | None:
        for d in reversed(self.decisions):
            if d["fingerprint"] == fingerprint and d["outcome"] in HANDLED and not d.get("superseded_by"):
                return d
        return None

    def latest_for(self, cal_ref: str) -> dict | None:
        for d in reversed(self.decisions):
            if d["cal_ref"] == cal_ref and d["outcome"] in HANDLED and not d.get("superseded_by"):
                return d
        return None

    def supersede(self, old_event_id: str, new_event_id: str) -> None:
        for d in self.decisions:
            if d["event_id"] == old_event_id:
                d["superseded_by"] = new_event_id

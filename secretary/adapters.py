"""외부 행동 어댑터 + 승인 가드.

외부 효과(메일 발송, 캘린더 수정/생성)는 이 파일의 메서드로만 일어나고,
모든 메서드는 `ApprovalGrant` 없이 호출하면 ApprovalRequired 로 즉시 실패한다.
Grant 는 LangGraph 의 interrupt 에 사용자가 'approve' 로 응답한 뒤에만 만들어진다 (graph.py 의 execute 노드).

예제 재생 모드이므로 실제 전송은 하지 않는다:
- 메일  → out/outbox/<event_id>_<n>.txt 로 저장
- 캘린더 → 메모리 사본만 수정 후 out/calendar_after.json 으로 저장
실서비스 연동(Gmail/Google Calendar)은 같은 시그니처의 어댑터로 교체하면 된다.
"""
from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from pathlib import Path


class ApprovalRequired(PermissionError):
    """승인 없이 외부 행동을 시도했을 때."""


def _j(action: dict) -> str:
    return json.dumps(action, sort_keys=True, ensure_ascii=False)


def actions_hash(actions: list[dict]) -> str:
    return hashlib.sha256("\n".join(_j(a) for a in actions).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ApprovalGrant:
    event_id: str
    decision: str
    actions_hash: str
    action_jsons: tuple

    @classmethod
    def issue(cls, event_id: str, decision: str, actions: list[dict]) -> "ApprovalGrant":
        return cls(event_id, decision, actions_hash(actions), tuple(_j(a) for a in actions))

    def authorizes(self, action: dict) -> bool:
        actions = [json.loads(x) for x in self.action_jsons]
        return (self.decision == "approve" and self.actions_hash == actions_hash(actions)
                and _j(action) in self.action_jsons)


def requires_grant(fn):
    @wraps(fn)
    def wrapper(self, action: dict, grant: ApprovalGrant | None = None):
        if not isinstance(grant, ApprovalGrant) or not grant.authorizes(action):
            raise ApprovalRequired(f"{fn.__name__}: 사용자 승인(Approve) 없이 외부 행동을 실행할 수 없습니다.")
        return fn(self, action, grant)
    return wrapper


class CalendarStore:
    def __init__(self, events: list[dict]):
        self.events = deepcopy(events)

    def snapshot(self) -> list[dict]:
        return deepcopy(self.events)

    @requires_grant
    def update_event(self, action: dict, grant: ApprovalGrant) -> dict:
        ev = next(e for e in self.events if e["id"] == action["event_id"])
        before = {k: ev.get(k) for k in action["changes"]}
        ev.update(action["changes"])
        return {"type": "update_event", "event_id": ev["id"], "before": before, "after": action["changes"]}

    @requires_grant
    def create_event(self, action: dict, grant: ApprovalGrant) -> dict:
        new_id = f"n{sum(1 for e in self.events if e['id'].startswith('n')) + 1}"
        self.events.append({"id": new_id, **action["event"]})
        return {"type": "create_event", "event_id": new_id, "event": action["event"]}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.events, ensure_ascii=False, indent=2), encoding="utf-8")


class Outbox:
    def __init__(self, directory: Path):
        self.dir = directory
        self.count = 0

    @requires_grant
    def send_email(self, action: dict, grant: ApprovalGrant) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.count += 1
        path = self.dir / f"{grant.event_id}_{self.count}.txt"
        path.write_text(f"To: {action['to']}\nSubject: {action['subject']}\n\n{action['body']}\n", encoding="utf-8")
        return {"type": "send_email", "to": action["to"], "subject": action["subject"],
                "simulated": True, "saved_to": os.path.relpath(path)}

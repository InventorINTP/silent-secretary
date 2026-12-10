"""사용자 승인(Approve/Reject/Defer) 제공자.

- scripted     : data/approvals_script.json (심사용 재현 모드, 기본값)
- interactive  : 터미널에서 직접 a/r/d 입력
- approve-all / reject-all / defer-all : 테스트·시연용
decide() 는 {"decision": approve|reject|defer, "reason": str, "by": mode} 를 돌려준다.
"""
from __future__ import annotations

import json
from pathlib import Path


class ScriptedApprover:
    mode = "scripted"

    def __init__(self, path: Path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.script = {k: v for k, v in raw.items() if not k.startswith("_")}

    def decide(self, payload: dict) -> dict:
        d = self.script.get(payload["event_id"], {"decision": "defer", "reason": "스크립트에 응답 없음 → 안전하게 보류"})
        return {"decision": d["decision"], "reason": d.get("reason", ""), "by": self.mode}


class FixedApprover:
    def __init__(self, decision: str):
        self.decision, self.mode = decision, f"{decision}-all"

    def decide(self, payload: dict) -> dict:
        return {"decision": self.decision, "reason": "", "by": self.mode}


class InteractiveApprover:
    mode = "interactive"

    def decide(self, payload: dict) -> dict:
        print("\n" + "=" * 70)
        print(f"[승인 요청] {payload['event_id']} — {payload['summary']}")
        for a in payload["actions"]:
            print(f"  · {a['type']}: {a.get('describe', '')}")
        if payload.get("alt_schedule_md"):
            print("\n" + payload["alt_schedule_md"])
        if payload.get("draft"):
            d = payload["draft"]
            print(f"\n--- 회신 초안 ---\nTo: {d['to']}\nSubject: {d['subject']}\n\n{d['body']}\n-----------------")
        while True:
            ans = input("승인? [a]pprove / [r]eject / [d]efer(보류) > ").strip().lower()[:1]
            if ans in ("a", "r", "d"):
                break
        reason = input("사유(선택, 엔터로 건너뜀) > ").strip() if ans != "a" else ""
        return {"decision": {"a": "approve", "r": "reject", "d": "defer"}[ans], "reason": reason, "by": self.mode}


def make_approver(mode: str, script_path: Path):
    if mode == "scripted":
        return ScriptedApprover(script_path)
    if mode == "interactive":
        return InteractiveApprover()
    return FixedApprover({"approve-all": "approve", "reject-all": "reject", "defer-all": "defer"}[mode])

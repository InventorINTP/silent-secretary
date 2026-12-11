"""재생(replay) 러너 + 콘솔 로그 + trace JSON 저장 + 선호 비교."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from langgraph.types import Command

from .adapters import CalendarStore, Outbox
from .approval import make_approver
from .graph import Runtime, build_graph
from .memory import DecisionMemory
from .tools import Geo

ICON = {"PROCESSED": "✅ 정상 처리", "SILENT": "🔇 침묵(SILENT)", "HOLD": "⏸  보류(HOLD)",
        "REJECTED": "🚫 승인 거절", "CORRECTED": "♻️  정정 반영"}


def load_json(path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_replay(events_path, calendar_path, prefs_path, travel_path, approval_mode="scripted",
               approvals_path=None, out_dir="out", refiner_factory=None, verbose=True, tag="",
               judge_mode="deep-agent", judge_model=None, judge_kwargs=None) -> dict:
    prefs, events = load_json(prefs_path), load_json(events_path)
    out = Path(out_dir)
    rt = Runtime(prefs=prefs, geo=Geo(load_json(travel_path)), cal=CalendarStore(load_json(calendar_path)),
                 outbox=Outbox(out / "outbox"), memory=DecisionMemory())
    if refiner_factory:
        rt.refiner = refiner_factory(rt.cal.snapshot)
    if judge_mode == "deep-agent":
        from .deep_judge import DeepJudge
        rt.judge = DeepJudge(rt, model=judge_model, **(judge_kwargs or {}))  # subagent_model·require_audit_for_silence 등
    graph = build_graph(rt)
    approver = make_approver(approval_mode, approvals_path)
    events = sorted(events, key=lambda e: e["received_at"])  # 수신 시각 순으로 재생

    if verbose:
        print(f"\n▶ 재생 시작: 이벤트 {len(events)}건 | 선호 파일 {Path(prefs_path).name} | 승인 모드 {approver.mode}"
              f" | 판단 엔진 {rt.judge.label if rt.judge else 'rules-only'}\n")
    for i, ev in enumerate(events, 1):
        cfg = {"configurable": {"thread_id": f"{tag}{ev['id']}"}}
        graph.invoke({"event": ev, "steps": []}, cfg)
        snap = graph.get_state(cfg)
        while snap.next:  # interrupt 대기 중 → 사용자 응답을 받아 재개
            payload = snap.tasks[0].interrupts[0].value
            graph.invoke(Command(resume=approver.decide(payload)), cfg)
            snap = graph.get_state(cfg)
        if verbose:
            print_entry(rt.entries[-1], i, len(events))

    rt.cal.save(out / "calendar_after.json")
    counts = Counter(e["outcome"] for e in rt.entries)
    trace = {"project": "silent-secretary", "prefs_file": Path(prefs_path).name, "approval_mode": approver.mode,
             "llm_used": bool(rt.refiner) or bool(judge_model),
             "judge_engine": rt.judge.label if rt.judge else "rules-only", "event_count": len(rt.entries), "outcome_counts": dict(counts),
             "entries": rt.entries}
    return trace


def save_trace(trace: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")


def print_entry(e: dict, i: int, n: int) -> None:
    print(f"━━ [{i}/{n}] {e['event_id']} · {e['received_at']} · {e['event_type']}")
    print(f"   시나리오 : {e['scenario']}")
    print(f"   입력     : {e['summary']}")
    for s in e["steps"]:
        print(f"   · {s['node']:<9}{s['tool']:<19} {s['detail']}")
    dl = e.get("deliverables")
    if dl and dl.get("alt_schedule_md"):
        print("   ┌─ 결과물: 대안/요약 표")
        for line in dl["alt_schedule_md"].splitlines():
            print("   │ " + line)
        if dl.get("draft"):
            print("   ├─ 회신 초안 (To: " + dl["draft"]["to"] + ")")
            for line in dl["draft"]["body"].splitlines():
                print("   │ " + line)
        print("   └─")
    ap = e["approval"]
    if ap.get("requested"):
        print(f"   🔐 승인 요청 → 사용자 응답: {ap['decision'].upper()}" + (f" — {ap['reason']}" if ap.get("reason") else ""))
    for x in e["executed_actions"]:
        print(f"   ⚙️  실행(시뮬레이션): {x['type']} " + (x.get("saved_to") or json.dumps(x.get("after") or x.get("event"), ensure_ascii=False)))
    extra = f"  (이전 판단 {e['supersedes']} 대체)" if e.get("supersedes") else ""
    print(f"   ⇒ 결과   : {ICON[e['outcome']]}{extra}\n")


def print_summary(trace: dict) -> None:
    print("═" * 72)
    print("요약:", " | ".join(f"{ICON[k]} {v}" for k, v in trace["outcome_counts"].items()))
    print("═" * 72)


def compare_traces(a: dict, b: dict) -> str:
    """같은 이벤트에 대해 두 선호 파일의 판단 차이를 표로 보여 준다."""
    def key_result(e):
        an = e.get("analysis") or {}
        if an.get("blocks") is not None:
            return "집중 블록: " + ", ".join(x["label"] for x in an["blocks"])
        if an.get("needs_alternatives"):
            if an.get("location_check") and an["location_check"]["hard"] and not an.get("conflicts"):
                return f"장소 {an['proposed']['location']} 이동 초과 → 옵션표·회신 초안"
            st = next((x["detail"] for x in e["steps"] if x["tool"] == "find_alternatives"), "")
            return "충돌 → 회신 초안, " + st
        if an.get("proposed"):
            return "충돌 없음 → 캘린더 동기화"
        return e["gate"]["reason_code"]
    rows = ["| 이벤트 | " + a["prefs_file"] + " | " + b["prefs_file"] + " |", "|---|---|---|"]
    for ea, eb in zip(a["entries"], b["entries"]):
        ra = f"{ea['outcome']} / {key_result(ea)}"
        rb = f"{eb['outcome']} / {key_result(eb)}"
        mark = "" if ra == rb else " ◀ 다름"
        rows.append(f"| {ea['event_id']} | {ra} | {rb}{mark} |")
    return "\n".join(rows)

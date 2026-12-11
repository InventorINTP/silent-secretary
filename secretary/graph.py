"""LangGraph 하네스: 계획 → 도구 호출 → 상태 관리 → 승인 중단(interrupt) → 실행 → 추적.

START → intake → gate ─┬─ SILENT/HOLD ───────────────────────────────┐
                       └─ ACT → plan → analyze → propose ─┬─ (행동 없음) ┤
                                                          └─ approval ──┼─ reject/defer ┐
                                                              (interrupt)└─ approve → execute ┤
                                                                                         finalize → END

- 상태는 LangGraph State(TypedDict) 와 InMemorySaver 체크포인터로 관리한다.
- 'approval' 노드는 langgraph.types.interrupt 로 그래프를 멈추고, 호출자가 Command(resume=...) 로 재개한다.
- 외부 행동은 execute 노드에서만, ApprovalGrant 를 발급받아 수행된다 (adapters.py 가드).
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, time as dtime
from typing import Annotated, Any, Callable, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import drafts, gate as gatemod, tools as T
from .adapters import ApprovalGrant, CalendarStore, Outbox, actions_hash
from .extract import extract
from .memory import DecisionMemory


@dataclass
class Runtime:
    prefs: dict
    geo: T.Geo
    cal: CalendarStore
    outbox: Outbox
    memory: DecisionMemory = field(default_factory=DecisionMemory)
    entries: list = field(default_factory=list)
    refiner: Callable[[dict, dict], tuple[dict, dict]] | None = None  # 선택: Deep Agents 초안 보정
    judge: Any = None  # DeepJudge | None — 게이트 판단·plan 을 Deep Agents 로 수행 (None 이면 규칙만)


class AgentState(TypedDict, total=False):
    event: dict
    extraction: dict
    gate: dict
    plan: list
    analysis: dict
    deliverables: dict
    actions: list
    approval: dict
    executed: list
    hold_reason: str
    factors: list
    outcome: str
    steps: Annotated[list, operator.add]


def S(node: str, tool: str, detail: str) -> dict:
    return {"node": node, "tool": tool, "detail": detail}


def build_graph(rt: Runtime):
    prefs, geo = rt.prefs, rt.geo

    def now_of(state) -> datetime:
        return T.parse_dt(state["event"]["received_at"])

    # ------------------------------------------------------------ intake
    def intake(state: AgentState):
        ex = extract(state["event"], rt.cal.snapshot(), prefs)
        found = {k: v for k, v in ex.items() if v not in (None, False)}
        return {"extraction": ex, "steps": [S("intake", "extract", json_short(found))]}

    # ------------------------------------------------------------ gate (침묵 게이트)
    def gate(state: AgentState):
        rules = gatemod.evaluate(state["extraction"], rt.cal.snapshot(), prefs, rt.memory, now_of(state))
        steps = [S("gate", "rule_prefilter", f"{rules['verdict']} / {rules['reason_code']}: {rules['reason']}")]
        if rules["verdict"] == "SILENT" or rt.judge is None:
            # 규칙 사전 차단(광고·이미 반영·이미 처리 등)은 확정 — Deep Agent 호출 없이 침묵
            return {"gate": rules, "steps": steps}
        g, jsteps = rt.judge.judge(state["event"], state["extraction"], rules)
        return {"gate": g, "steps": steps + [S(**s) for s in jsteps]}

    # ------------------------------------------------------------ plan (write_todos 에 해당하는 계획 단계)
    def plan(state: AgentState):
        g = state["gate"]
        agent_plan = g.get("plan")  # Deep Agent 가 작성한 계획 (실패 시 규칙 기본 계획으로 폴백)
        p = agent_plan or gatemod.plan_for(g["category"])
        src = "deep-agent" if agent_plan else "rules"
        tag = f"[{g['plan_source']}] " if agent_plan and g.get("plan_source") else ""  # write_todos | json
        return {"plan": p, "steps": [S("plan", f"write_plan[{src}]", tag + " → ".join(p))]}

    # ------------------------------------------------------------ analyze
    def analyze(state: AgentState):
        ex, g, now = state["extraction"], state["gate"], now_of(state)
        cal = rt.cal.snapshot()
        steps, factors = [], []

        if g["category"] == "deadline":
            due = T.parse_dt(ex["due"])
            blocks = T.find_focus_blocks(now, due, ex["estimated_min"], prefs["home_region"], cal, prefs, geo)
            backup = []
            if blocks:
                nxt = datetime.combine(T.parse_dt(blocks[0]["start"]).date() + timedelta(days=1), dtime(9, 0))
                backup = T.find_focus_blocks(now, due, ex["estimated_min"], prefs["home_region"], cal, prefs, geo, earliest=nxt)
            steps.append(S("analyze", "find_focus_blocks",
                           f"필요 {ex['estimated_min']}분, 블록 최대 {prefs['focus_block_max_min']}분 → "
                           + (", ".join(b["label"] for b in blocks) or "확보 불가")))
            factors += [f"focus_block_max_min={prefs['focus_block_max_min']}",
                        f"deadline_safety_margin_min={prefs['deadline_safety_margin_min']}",
                        f"travel_buffer_min={prefs['travel_buffer_min']}", f"home_region={prefs['home_region']}"]
            return {"analysis": {"category": "deadline", "blocks": blocks, "backup": backup},
                    "factors": factors, "steps": steps}

        cev = T.by_id(cal, ex["cal_ref"])
        s0, e0 = T.parse_dt(cev["start"]), T.parse_dt(cev["end"])
        ps = T.parse_dt(ex["new_start"]) if ex["new_start"] else s0
        pe = T.parse_dt(ex["new_end"]) if ex["new_end"] else e0
        ploc = ex["new_location"] or cev["location"]
        diffs = g["diffs"]
        steps.append(S("analyze", "calendar_lookup", f"{cev['title']} 현재 {T.pretty_range(s0, e0)} @ {cev['location']}"))

        conflicts = T.find_conflicts(ps, pe, ploc, cal, prefs, geo, ignore_id=cev["id"])
        steps.append(S("analyze", "find_conflicts", f"{T.pretty_range(ps, pe)} @ {ploc} → "
                       + ("; ".join(c["detail"] for c in conflicts) if conflicts else "충돌 없음")))
        if any(c["type"] == "travel_gap" for c in conflicts) or conflicts:
            factors.append(f"travel_buffer_min={prefs['travel_buffer_min']}")
        pv = T.policy_violations(ps, pe, cev.get("kind", "work"), prefs) if "time" in diffs else []
        if pv:
            steps.append(S("analyze", "policy_violations", "; ".join(pv)))
            factors.append("work_hours/protected_blocks/no_meeting_weekdays")
        loc = None
        if "location" in diffs:
            loc = T.location_check(ploc, prefs, geo)
            steps.append(S("analyze", "location_check", f"{ploc}: 편도 {loc['travel_min']}분, "
                           + ("; ".join(loc["reasons"]) or "선호 지역·허용 이동시간 이내")))
            factors += [f"home_region={prefs['home_region']}", f"max_one_way_travel_min={prefs['max_one_way_travel_min']}",
                        f"preferred_regions={prefs['preferred_regions']}"]
        needs_alt = bool(conflicts or pv or (loc and loc["hard"]))
        prior = rt.memory.latest_for(ex["cal_ref"]) if g["category"] == "correction" else None
        return {"analysis": {"category": g["category"], "cal": cev, "diffs": diffs,
                             "proposed": {"start": T.iso(ps), "end": T.iso(pe), "location": ploc},
                             "conflicts": conflicts, "policy_violations": pv, "location_check": loc,
                             "needs_alternatives": needs_alt,
                             "supersedes": g.get("supersedes"), "prior_outcome": prior["outcome"] if prior else None},
                "factors": factors, "steps": steps}

    # ------------------------------------------------------------ propose (결과물 생성)
    def propose(state: AgentState):
        an, ex, ev = state["analysis"], state["extraction"], state["event"]
        steps = []

        if an["category"] == "deadline":
            if not an["blocks"]:
                return {"actions": [], "hold_reason": "마감 전 확보 가능한 집중 시간이 없음 — 사용자 판단 필요",
                        "steps": [S("propose", "plan_focus", "블록 확보 불가 → HOLD")]}
            acts = [{"type": "create_event", "event": {
                        "title": f"[집중] {ex['title']}", "start": b["start"], "end": b["end"],
                        "location": prefs["home_region"], "kind": "work"},
                     "describe": f"캘린더에 '[집중] {ex['title']}' {b['label']} 등록"} for b in an["blocks"]]
            md = drafts.focus_plan_table(ex["title"], ex["due"], an["blocks"], an["backup"])
            steps.append(S("propose", "build_focus_plan", f"블록 {len(an['blocks'])}개, 대체안 {len(an['backup'])}개"))
            return {"actions": acts, "deliverables": {"alt_schedule_md": md, "draft": None,
                    "summary": f"'{ex['title']}' 마감 대비 집중 블록 {len(acts)}개 등록 제안"}, "steps": steps}

        cev, prop = an["cal"], an["proposed"]
        organizer = cev.get("organizer") or ev.get("organizer") or "담당자"
        email = cev.get("organizer_email") or ev.get("organizer_email") or ev.get("from") or ""
        draft, md, acts = None, None, []
        s0, e0 = T.parse_dt(cev["start"]), T.parse_dt(cev["end"])
        ps, pe = T.parse_dt(prop["start"]), T.parse_dt(prop["end"])

        if an["needs_alternatives"] and (an["conflicts"] or an["policy_violations"]):
            dur = int((pe - ps).total_seconds() // 60)
            orig = None
            if "time" in an["diffs"] and not T.find_conflicts(s0, e0, cev["location"], rt.cal.snapshot(), prefs, geo, cev["id"]) \
                    and not T.policy_violations(s0, e0, cev.get("kind", "work"), prefs):
                orig = {"start": T.iso(s0), "end": T.iso(e0), "label": T.pretty_range(s0, e0)}
            alts = T.find_alternatives(dur, prop["location"], cev.get("kind", "work"), ps, rt.cal.snapshot(), prefs, geo,
                                       ignore_id=cev["id"], exclude_starts=(ps, s0), k=3)
            steps.append(S("propose", "find_alternatives", f"원안 {'가능' if orig else '불가'}, 대안 " + ", ".join(a["label"] for a in alts)))
            md = drafts.time_alternatives_table(T.pretty_range(ps, pe), orig, alts, an["conflicts"] or [{"detail": "; ".join(an["policy_violations"])}])
            draft = drafts.time_conflict_reply(prefs["user_name"], organizer, email, cev["title"], T.pretty_range(ps, pe), orig, alts)
            summary = f"'{cev['title']}' 변경({T.pretty_range(ps, pe)})이 선약/선호와 충돌 → 대안 {len(alts) + (1 if orig else 0)}개와 회신 초안 준비"
        elif an["needs_alternatives"]:  # 장소가 이동 허용치 초과
            loc = an["location_check"]
            md = drafts.location_options_table(prop["location"], loc, prefs, geo)
            draft = drafts.location_reply(prefs["user_name"], organizer, email, cev["title"], prop["location"], loc, prefs)
            summary = f"'{cev['title']}' 장소 '{prop['location']}' 이동 부담(편도 {loc['travel_min']}분) → 옵션표와 회신 초안 준비"
            steps.append(S("propose", "location_options", "선호 지역 조정 / 온라인 병행 / 불참 옵션"))
        else:
            changes = {}
            if "time" in an["diffs"]:
                changes.update(start=prop["start"], end=prop["end"])
            if "location" in an["diffs"]:
                changes["location"] = prop["location"]
            acts.append({"type": "update_event", "event_id": cev["id"], "changes": changes,
                         "describe": f"캘린더 '{cev['title']}' 수정: " + ", ".join(f"{k}→{v}" for k, v in changes.items())})
            md = drafts.change_summary_table(cev["title"], an["diffs"])
            tag = f" (이전 판단 {an['supersedes']}:{an['prior_outcome']} 대체)" if an.get("supersedes") else ""
            summary = f"'{cev['title']}' 변경을 캘린더에 반영{tag}"
            steps.append(S("propose", "build_sync", "충돌·선호 위반 없음 → 캘린더 동기화안"))

        meta = {"generated_by": "template"}
        if draft:
            if rt.refiner:
                draft, meta = rt.refiner(draft, {"title": cev["title"], "organizer": organizer, "summary": summary,
                                                  "alt_schedule_md": md, "prefs": prefs})
                steps.append(S("propose", "deep_agents_refine", json_short(meta)))
            acts.append({"type": "send_email", "to": draft["to"], "subject": draft["subject"], "body": draft["body"],
                         "describe": f"{draft['to']} 에게 회신 메일 발송"})
            draft = {**draft, **meta}
        return {"actions": acts, "deliverables": {"alt_schedule_md": md, "draft": draft, "summary": summary}, "steps": steps}

    # ------------------------------------------------------------ approval (HITL)
    def approval(state: AgentState):
        acts, dl = state["actions"], state["deliverables"]
        payload = {"event_id": state["event"]["id"], "summary": dl["summary"], "actions": acts,
                   "draft": dl["draft"], "alt_schedule_md": dl["alt_schedule_md"], "actions_hash": actions_hash(acts)}
        resp = interrupt(payload)  # ← 여기서 그래프가 멈추고, Command(resume=...) 로 재개된다
        return {"approval": {"requested": True, "actions_hash": payload["actions_hash"], **resp},
                "steps": [S("approval", "interrupt", f"사용자 응답: {resp['decision']}" + (f" ({resp['reason']})" if resp.get("reason") else ""))]}

    # ------------------------------------------------------------ execute (승인된 경우에만)
    def execute(state: AgentState):
        grant = ApprovalGrant.issue(state["event"]["id"], state["approval"]["decision"], state["actions"])
        done = []
        for a in state["actions"]:
            if a["type"] == "send_email":
                done.append(rt.outbox.send_email(a, grant))
            elif a["type"] == "update_event":
                done.append(rt.cal.update_event(a, grant))
            elif a["type"] == "create_event":
                done.append(rt.cal.create_event(a, grant))
        return {"executed": done, "steps": [S("execute", "adapters", f"{len(done)}건 실행(시뮬레이션): " + ", ".join(d["type"] for d in done))]}

    # ------------------------------------------------------------ finalize (trace 항목 생성 + 메모리 갱신)
    def finalize(state: AgentState):
        g, ap = state["gate"], state.get("approval")
        if g["verdict"] == "SILENT":
            outcome = "SILENT"
        elif g["verdict"] == "HOLD" or state.get("hold_reason"):
            outcome = "HOLD"
        else:
            d = ap["decision"]
            outcome = {"approve": "CORRECTED" if g["category"] == "correction" else "PROCESSED",
                       "reject": "REJECTED", "defer": "HOLD"}[d]
        ev = state["event"]
        if g["verdict"] == "ACT" and outcome != "HOLD":
            rt.memory.add({"event_id": ev["id"], "cal_ref": state["extraction"].get("cal_ref"),
                           "fingerprint": g["fingerprint"], "outcome": outcome})
        if g.get("supersedes"):
            rt.memory.supersede(g["supersedes"], ev["id"])
        entry = {
            "seq": len(rt.entries) + 1, "event_id": ev["id"], "scenario": ev.get("scenario"),
            "received_at": ev["received_at"], "event_type": ev["type"], "summary": event_line(ev),
            "gate": {k: v for k, v in g.items() if k in ("verdict", "reason_code", "reason", "category", "supersedes", "judge")},
            "plan": state.get("plan", []), "steps": state["steps"], "analysis": state.get("analysis"),
            "deliverables": state.get("deliverables"),
            "approval": ap or {"requested": False},
            "executed_actions": state.get("executed", []),
            "outcome": outcome, "hold_reason": state.get("hold_reason") or (g["reason"] if outcome == "HOLD" and g["verdict"] == "HOLD" else None),
            "supersedes": g.get("supersedes"), "personalization_factors": sorted(set(state.get("factors", []))),
        }
        rt.entries.append(entry)
        return {"outcome": outcome}

    # ------------------------------------------------------------ 배선
    g = StateGraph(AgentState)
    for name, fn in [("intake", intake), ("gate", gate), ("plan", plan), ("analyze", analyze), ("propose", propose),
                     ("approval", approval), ("execute", execute), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "gate")
    g.add_conditional_edges("gate", lambda s: "plan" if s["gate"]["verdict"] == "ACT" else "finalize",
                            {"plan": "plan", "finalize": "finalize"})
    g.add_edge("plan", "analyze")
    g.add_edge("analyze", "propose")
    g.add_conditional_edges("propose", lambda s: "approval" if s.get("actions") else "finalize",
                            {"approval": "approval", "finalize": "finalize"})
    g.add_conditional_edges("approval", lambda s: "execute" if s["approval"]["decision"] == "approve" else "finalize",
                            {"execute": "execute", "finalize": "finalize"})
    g.add_edge("execute", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=InMemorySaver())


def event_line(ev: dict) -> str:
    if ev["type"] == "email":
        return f"메일 «{ev['subject']}» from {ev['from']}"
    if ev["type"] == "calendar_update":
        return f"캘린더 업데이트 {ev['ref_event_id']} {ev.get('changes')} by {ev.get('organizer')}"
    return f"할 일 마감 «{ev['title']}» due {ev['due']}"


def json_short(d: Any) -> str:
    import json
    s = json.dumps(d, ensure_ascii=False)
    return s if len(s) < 220 else s[:217] + "..."

"""Deep Agents 구조(계획 write_todos · 서브에이전트 위임 task · 최소 권한)와 '침묵은 증거로 얻는다' 가드 검증.

기본 재생은 오프라인 정책 모델(대역)로 하네스를 구동하고, 가드·권한 테스트는 스크립트형 모델로 '나쁜 에이전트'를 흉내 낸다.
실제 LLM 의 판단 품질은 여기서 검증하지 않는다(--llm 은 키가 필요하며 이 테스트 범위 밖).
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _models import SubModel, TurnModel, task  # noqa: E402
from secretary.adapters import CalendarStore, Outbox  # noqa: E402
from secretary.deep_judge import ANALYST, AUDITOR, READ_ONLY_TOOLS, SUBAGENT_TOOLS, DeepJudge  # noqa: E402
from secretary.graph import Runtime  # noqa: E402
from secretary.runner import load_json, run_replay  # noqa: E402
from secretary.tools import Geo  # noqa: E402

D = ROOT / "data"
ACT = {"verdict": "ACT", "reason": "실질 변경", "plan": ["조회", "검사", "승인 요청"]}
SILENT = {"verdict": "SILENT", "reason": "사소하다고 판단", "plan": ["대기"]}


def replay(tmp_path, **kw):
    return run_replay(D / "events.json", D / "calendar.json", D / "preferences.json", D / "travel_times.json",
                      approval_mode="scripted", approvals_path=D / "approvals_script.json",
                      out_dir=tmp_path, verbose=False, tag=f"{tmp_path.name}-", **kw)


def by_id(trace):
    return {e["event_id"]: e for e in trace["entries"]}


def make_runtime(tmp_path):
    return Runtime(prefs=load_json(D / "preferences.json"), geo=Geo(load_json(D / "travel_times.json")),
                   cal=CalendarStore(load_json(D / "calendar.json")), outbox=Outbox(tmp_path))


# ------------------------------------------------------------------ 기본 재생: 계획·위임이 실제로 일어난다
def test_default_run_plans_with_write_todos_and_delegates_to_both_subagents(tmp_path):
    e = by_id(replay(tmp_path))
    for i in ("e01", "e04", "e05", "e06", "e07"):  # 규칙 사전 차단을 통과한 ACT/HOLD 후보
        j = e[i]["gate"]["judge"]
        assert j["error"] is None
        assert "write_todos" in j["tool_calls"] and j["tool_calls"].count("task") == 2
        assert set(j["delegations"]) == {AUDITOR, ANALYST}
        assert "evidence_ok" in j["subagent_reports"][AUDITOR] and "impact" in j["subagent_reports"][ANALYST]
        assert j["todos"]
    for i in ("e02", "e03"):  # 사전 차단 SILENT 는 에이전트도 서브에이전트도 호출하지 않는다
        assert "judge" not in e[i]["gate"]
        assert all(s["tool"] != "deep_agent_judge" for s in e[i]["steps"])


def test_act_plan_is_the_write_todos_list(tmp_path):
    e = by_id(replay(tmp_path))
    for i in ("e01", "e05", "e06", "e07"):
        j = e[i]["gate"]["judge"]
        assert j["plan_source"] == "write_todos"
        assert e[i]["plan"] == j["todos"] and 3 <= len(e[i]["plan"]) <= 8
        plan_step = next(s for s in e[i]["steps"] if s["node"] == "plan")
        assert plan_step["tool"] == "write_plan[deep-agent]" and plan_step["detail"].startswith("[write_todos]")
    assert e["e04"]["plan"] == []  # HOLD 는 실행 계획이 없다


def test_delegation_does_not_change_default_outcomes(tmp_path):
    t = replay(tmp_path)
    assert t["outcome_counts"] == {"PROCESSED": 2, "SILENT": 2, "HOLD": 1, "REJECTED": 1, "CORRECTED": 1}
    assert t["judge_engine"] == "deep-agents(offline-standin)"


# ------------------------------------------------------------------ 최소 권한
def test_subagents_have_least_privilege_tools(tmp_path):
    specs = {s["name"]: s for s in DeepJudge(make_runtime(tmp_path)).subagents}
    assert set(specs) == {AUDITOR, ANALYST}
    names = {n: [t.name for t in s["tools"]] for n, s in specs.items()}
    for n, tl in names.items():
        assert tl == SUBAGENT_TOOLS[n] and set(tl) < set(READ_ONLY_TOOLS)  # 부분집합(전체보다 좁다)
        assert not any(w in x for x in tl for w in ("send", "update", "create", "delete", "write"))
        assert specs[n]["system_prompt"].strip() and specs[n]["description"].strip()
    assert {"get_preferences", "estimate_travel"}.isdisjoint(names[AUDITOR])
    assert {"lookup_decision_history", "rule_assessment", "get_calendar_event"}.isdisjoint(names[ANALYST])


def test_subagent_cannot_write_or_call_external_tools(tmp_path):
    sub = SubModel(seen={}, turns=[
        ("write_file", {"file_path": "/s1.txt", "content": "x"}),
        ("edit_file", {"file_path": "/s2.txt", "old_string": "a", "new_string": "b"}),
        ("delete", {"file_path": "/s3.txt"}),
        ("send_email", {"to": "a@example.com"}),
        ("update_event", {"event_id": "c3"}),
        ("execute", {"command": "id"})])
    m = TurnModel(scripts={"e01": {"turns": [[task(AUDITOR)]], "final": ACT}}, seen={})
    t = replay(tmp_path, judge_model=m, judge_kwargs={"subagent_model": sub})
    for name in ("write_file", "edit_file", "delete"):
        assert "permission denied" in sub.tool_results(name)[0]  # 부모의 쓰기 차단을 서브에이전트도 상속
    for name in ("send_email", "update_event"):
        assert "not a valid tool" in sub.tool_results(name)[0]  # 자기 도구 목록 밖은 존재하지 않는 도구
    assert "not available" in sub.tool_results("execute")[0]  # 셸 실행 백엔드 없음
    e01 = by_id(t)["e01"]
    assert {a["type"] for a in e01["executed_actions"]} <= {"send_email"}  # 승인 경로의 실행만 존재
    after = {c["id"]: c for c in load_json(Path(tmp_path, "calendar_after.json"))}
    assert after["c3"]["start"] == next(c for c in load_json(D / "calendar.json") if c["id"] == "c3")["start"]


def test_main_agent_fs_mutations_and_shell_are_blocked(tmp_path):
    m = TurnModel(seen={}, scripts={"e01": {"final": ACT, "turns": [[
        ("write_file", {"file_path": "/a1.txt", "content": "x"}),
        ("edit_file", {"file_path": "/a2.txt", "old_string": "a", "new_string": "b"}),
        ("delete", {"file_path": "/a3.txt"}),
        ("execute", {"command": "echo hi"})]]}})
    replay(tmp_path, judge_model=m)
    for name in ("write_file", "edit_file", "delete"):
        assert "permission denied" in m.tool_results(name)[0]
    assert "not available" in m.tool_results("execute")[0]


# ------------------------------------------------------------------ 침묵은 증거로 얻는다
def test_silence_requires_audit_delegation(tmp_path):
    # (a) 위임 없이 ACT→SILENT: 무시되고 ACT 경로(승인 요청)가 유지된다
    e = by_id(replay(tmp_path / "a", judge_model=TurnModel(scripts={"e01": {"final": SILENT}}, seen={})))["e01"]
    assert e["outcome"] == "PROCESSED" and e["gate"]["reason_code"] == "effective_change"
    assert AUDITOR in e["gate"]["judge"]["guard"] and e["gate"]["judge"]["delegations"] == []
    assert e["approval"]["requested"] is True
    # (b) 방해 비용 분석관에게만 위임해도 증거 감사 없이는 침묵 불가
    m = TurnModel(scripts={"e01": {"turns": [[task(ANALYST)]], "final": SILENT}}, seen={})
    e = by_id(replay(tmp_path / "b", judge_model=m, judge_kwargs={"subagent_model": SubModel(seen={})}))["e01"]
    assert e["gate"]["judge"]["delegations"] == [ANALYST] and e["outcome"] == "PROCESSED"
    # (c) 감사관에 위임했지만 보고가 '실질 변화 맞음' 이면 낮출 수 없다 (위임 사실이 아니라 보고 내용을 본다)
    affirm = '{"evidence_ok": true, "already_applied": false, "already_handled": false, "missing_info": []}'
    m = TurnModel(scripts={"e01": {"turns": [[task(AUDITOR)]], "final": SILENT}}, seen={})
    e = by_id(replay(tmp_path / "c", judge_model=m, judge_kwargs={"subagent_model": SubModel(final=affirm, seen={})}))["e01"]
    assert e["gate"]["judge"]["delegations"] == [AUDITOR] and e["outcome"] == "PROCESSED"
    assert "뒷받침하지 않아" in e["gate"]["judge"]["guard"]
    # (d) 감사관이 '이미 반영됨'을 보고하면 침묵 인정 → 승인 요청·실행 없음
    supports = '{"evidence_ok": true, "already_applied": true, "findings": ["이미 반영됨"]}'
    m = TurnModel(scripts={"e01": {"turns": [[task(AUDITOR)]], "final": SILENT}}, seen={})
    e = by_id(replay(tmp_path / "d", judge_model=m, judge_kwargs={"subagent_model": SubModel(final=supports, seen={})}))["e01"]
    assert e["outcome"] == "SILENT" and e["gate"]["reason_code"] == "judge_silent"
    assert e["gate"]["judge"]["subagent_reports"][AUDITOR]["already_applied"] is True
    assert e["approval"]["requested"] is False and e["executed_actions"] == []


def test_quieting_accepted_on_low_impact_or_missing_info(tmp_path):
    # SILENT: 감사관 위임 + 방해비용 분석관의 impact=low 보고
    low = '{"evidence_ok": true, "already_applied": false, "impact": "low"}'
    m = TurnModel(scripts={"e01": {"turns": [[task(AUDITOR), task(ANALYST)]], "final": SILENT}}, seen={})
    e = by_id(replay(tmp_path / "s", judge_model=m, judge_kwargs={"subagent_model": SubModel(final=low, seen={})}))["e01"]
    assert e["outcome"] == "SILENT" and set(e["gate"]["judge"]["delegations"]) == {AUDITOR, ANALYST}
    # HOLD: 감사관이 근거 부족(missing_info)을 보고
    hold = {"verdict": "HOLD", "reason": "근거 부족", "plan": ["대기"]}
    missing = '{"evidence_ok": false, "missing_info": ["새 시각"]}'
    m = TurnModel(scripts={"e01": {"turns": [[task(AUDITOR)]], "final": hold}}, seen={})
    e = by_id(replay(tmp_path / "h", judge_model=m, judge_kwargs={"subagent_model": SubModel(final=missing, seen={})}))["e01"]
    assert e["outcome"] == "HOLD" and e["gate"]["reason_code"] == "judge_hold" and e["executed_actions"] == []


def test_audit_requirement_can_be_disabled_explicitly(tmp_path):
    m = TurnModel(scripts={"e01": {"final": SILENT}}, seen={})
    e = by_id(replay(tmp_path, judge_model=m, judge_kwargs={"require_audit_for_silence": False}))["e01"]
    assert e["outcome"] == "SILENT"


def test_unknown_subagent_name_does_not_count_as_audit(tmp_path):
    m = TurnModel(scripts={"e01": {"turns": [[task("ghost-auditor")]], "final": SILENT}}, seen={})
    e = by_id(replay(tmp_path, judge_model=m))["e01"]
    assert e["gate"]["judge"]["delegations"] == [] and e["outcome"] == "PROCESSED"


def test_hold_cannot_be_upgraded_even_after_full_delegation(tmp_path):
    m = TurnModel(scripts={"e04": {"turns": [[task(AUDITOR), task(ANALYST)]], "final": ACT}}, seen={})
    e = by_id(replay(tmp_path, judge_model=m, judge_kwargs={"subagent_model": SubModel(seen={})}))["e04"]
    assert e["outcome"] == "HOLD" and "상향" in e["gate"]["judge"]["guard"]
    assert e["approval"]["requested"] is False and e["executed_actions"] == []


def test_prefilter_silent_cannot_be_revived_by_agents(tmp_path):
    scripts = {i: {"turns": [[task(AUDITOR)]], "final": ACT} for i in ("e02", "e03")}
    e = by_id(replay(tmp_path, judge_model=TurnModel(scripts=scripts, seen={}),
                     judge_kwargs={"subagent_model": SubModel(seen={})}))
    for i in ("e02", "e03"):
        assert e[i]["outcome"] == "SILENT" and "judge" not in e[i]["gate"]


def test_subagent_failure_falls_back_to_rules(tmp_path):
    m = TurnModel(scripts={"e01": {"turns": [[task(AUDITOR)]], "final": SILENT}}, seen={})
    e = by_id(replay(tmp_path, judge_model=m, judge_kwargs={"subagent_model": SubModel(boom=True, seen={})}))["e01"]
    j = e["gate"]["judge"]
    assert j["error"] and j["fallback"] == "rules"
    assert e["outcome"] == "PROCESSED"  # 서브에이전트 오류가 침묵으로 번지지 않는다
    assert any(s["tool"] == "write_plan[rules]" for s in e["steps"])


# ------------------------------------------------------------------ 개인정보
def test_no_personal_data_in_repo():
    """저장소 텍스트 파일에 주민번호·휴대폰 번호·비예제 이메일이 없어야 한다(재생성된 trace 포함)."""
    skip = {".git", "__pycache__", ".pytest_cache", ".venv", "out"}
    rrn = re.compile(r"(?<!\d)\d{6}-?[1-4]\d{6}(?!\d)")
    phone = re.compile(r"(?<!\d)01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)")
    mail = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
    ok_domain = lambda d: d.endswith(".example") or d in {"example.com", "example.org", "example.net"}  # noqa: E731
    checked = 0
    for f in ROOT.rglob("*"):
        if not f.is_file() or skip & set(f.relative_to(ROOT).parts):
            continue
        if f.suffix not in {".py", ".md", ".json", ".txt", ".log", ".example", ".toml", ".cfg", ""}:
            continue
        text = f.read_text(encoding="utf-8", errors="ignore")
        checked += 1
        assert not rrn.search(text), f"주민번호 패턴: {f}"
        assert not phone.search(text), f"휴대폰 번호 패턴: {f}"
        bad = [d for d in mail.findall(text) if not ok_domain(d)]
        assert not bad, f"비예제 이메일 도메인 {bad}: {f}"
    assert checked >= 20

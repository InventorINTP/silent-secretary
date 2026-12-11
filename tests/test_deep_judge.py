"""Deep Agents 게이트 판단 계층 검증 (기존 test_agent.py 10개와 별개)."""
import json
import re
import sys
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secretary.deep_judge import READ_ONLY_TOOLS, DeepJudge  # noqa: E402
from secretary.runner import run_replay  # noqa: E402

D = ROOT / "data"


class ScriptedModel(BaseChatModel):
    """이벤트 id 별로 정해진 최종 답을 내는 테스트용 모델. try_write=True 면 먼저 write_file 을 시도."""
    answers: dict = {}
    try_write: bool = False
    seen: list = []

    @property
    def _llm_type(self):
        return "scripted-test"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        eid = re.search(r"이벤트 (e\d+)", next(m.content for m in messages if isinstance(m, HumanMessage))).group(1)
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if self.try_write and not tool_msgs:
            msg = AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"file_path": "/x.txt", "content": "x"}, "id": f"w-{eid}"}])
        else:
            self.seen.extend(m.content for m in tool_msgs)
            ans = self.answers.get(eid, "이건 JSON 이 아님")
            msg = AIMessage(content=ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False))
        return ChatResult(generations=[ChatGeneration(message=msg)])


def replay(tmp_path, **kw):
    return run_replay(D / "events.json", D / "calendar.json", D / "preferences.json", D / "travel_times.json",
                      approval_mode="scripted", approvals_path=D / "approvals_script.json",
                      out_dir=tmp_path, verbose=False, tag=f"{tmp_path.name}-", **kw)


def by_id(trace):
    return {e["event_id"]: e for e in trace["entries"]}


def test_agent_runs_only_for_act_or_hold_candidates(tmp_path):
    e = by_id(replay(tmp_path))
    for i in ("e02", "e03"):  # 규칙 사전 차단 → Deep Agent 호출 없음
        assert "judge" not in e[i]["gate"]
        assert all(s["tool"] != "deep_agent_judge" for s in e[i]["steps"])
    for i in ("e01", "e04", "e05", "e06", "e07"):
        j = e[i]["gate"]["judge"]
        assert j["engine"].startswith("deep-agents") and {"get_event_context", "rule_assessment"} <= set(j["tool_calls"])
        assert j["error"] is None and j["agrees_with_rules"] is True
        assert any(s["tool"].startswith("write_plan[deep-agent]") for s in e[i]["steps"] if s["node"] == "plan") or e[i]["outcome"] == "HOLD"


def test_only_read_only_tools_and_fs_write_denied(tmp_path):
    from secretary.graph import Runtime
    from secretary.adapters import CalendarStore, Outbox
    from secretary.runner import load_json
    from secretary.tools import Geo
    rt = Runtime(prefs=load_json(D / "preferences.json"), geo=Geo(load_json(D / "travel_times.json")),
                 cal=CalendarStore(load_json(D / "calendar.json")), outbox=Outbox(tmp_path))
    names = {t.name for t in DeepJudge(rt)._build_tools()}
    assert names == set(READ_ONLY_TOOLS)
    assert not any(w in n for n in names for w in ("send", "update", "create", "delete", "write"))
    m = ScriptedModel(answers={}, try_write=True, seen=[])
    replay(tmp_path, judge_model=m)
    assert any("permission denied" in str(x) for x in m.seen)  # 가상 파일시스템 쓰기도 차단


def test_agent_may_downgrade_act_to_silent(tmp_path):
    # v3: 낮춤(=침묵 결정)은 evidence-auditor 에 위임했고 그 보고가 낮춤을 뒷받침할 때만 인정된다 (그 외는 test_deep_agents_structure.py)
    from _models import SubModel, TurnModel, task
    reply = {"verdict": "SILENT", "reason": "사소한 변경으로 판단", "plan": ["대기"]}
    m = TurnModel(scripts={"e01": {"turns": [[task("evidence-auditor")]], "final": reply}}, seen={})
    supports = '{"evidence_ok": true, "already_applied": true, "findings": ["이미 반영됨"]}'  # 감사관이 낮춤을 뒷받침
    t = replay(tmp_path, judge_model=m, judge_kwargs={"subagent_model": SubModel(final=supports, seen={})})
    e = by_id(t)["e01"]
    assert e["outcome"] == "SILENT" and e["gate"]["reason_code"] == "judge_silent"
    assert e["approval"]["requested"] is False and e["executed_actions"] == []


def test_agent_cannot_upgrade_hold_to_act(tmp_path):
    ans = {"e04": {"verdict": "ACT", "reason": "그냥 진행", "plan": ["a", "b", "c"]}}
    e = by_id(replay(tmp_path, judge_model=ScriptedModel(answers=ans, seen=[])))["e04"]
    assert e["outcome"] == "HOLD" and "상향" in e["gate"]["judge"]["guard"]
    assert e["executed_actions"] == []


def test_invalid_agent_output_falls_back_to_rules(tmp_path):
    t = replay(tmp_path, judge_model=ScriptedModel(answers={}, seen=[]))  # 전부 JSON 아님
    e = by_id(t)
    assert e["e01"]["outcome"] == "PROCESSED" and e["e01"]["gate"]["judge"]["error"]
    assert e["e01"]["gate"]["judge"]["fallback"] == "rules"
    assert any(s["tool"] == "write_plan[rules]" for s in e["e01"]["steps"])


def test_rules_only_mode_matches_default_outcomes(tmp_path):
    a = {k: v["outcome"] for k, v in by_id(replay(tmp_path / "a")).items()}
    b = by_id(replay(tmp_path / "b", judge_mode="rules"))
    assert a == {k: v["outcome"] for k, v in b.items()}
    assert all("judge" not in v["gate"] for v in b.values())

"""오프라인 정책 모델 — Deep Agents 하네스를 API 키 없이 구동하기 위한 결정론적 '모델 대역'.

중요: 이것들은 LLM 이 아니다. LangChain 채팅 모델 인터페이스만 흉내 내는 스크립트형 정책이며,
Deep Agents 의 에이전트 루프(모델 → 도구 호출 → 도구 결과 → 최종 답), `write_todos` 계획 도구,
`task` 서브에이전트 위임, 도구 권한 검사는 실제 하네스가 돌린다.

판정관(OfflinePolicyModel)
- 1라운드: 이벤트 맥락·선호 조회
- 2라운드: 규칙 평가·처리 이력·대상 일정 조회
- 3라운드: write_todos 로 계획 작성 + 두 서브에이전트에 task 위임(병렬)
- 4라운드: 보고를 읽고 최종 JSON(verdict/plan) 작성 (규칙 평가를 채택)
서브에이전트 대역(OfflineAuditorModel, OfflineCostAnalystModel)은 자기에게 허용된 읽기 전용 도구만 호출해 보고 JSON 을 만든다.
`python run.py --llm` 으로 실제 모델을 쓰면 이 대역 대신 사용자의 LLM 이 같은 도구·같은 서브에이전트로 직접 판단한다.
"""
from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .gate import plan_for
from .tools import parse_dt


class _Standin(BaseChatModel):
    def bind_tools(self, tools, **kwargs):  # 도구 스키마는 필요 없다(호출할 도구가 고정)
        return self

    @staticmethod
    def _rounds(messages) -> int:
        return sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)

    @staticmethod
    def _by_name(messages) -> dict:
        return {m.name: m.content for m in messages if isinstance(m, ToolMessage)}

    @staticmethod
    def _call(name, args, rounds, i):
        return {"name": name, "args": args, "id": f"offline-{name}-{rounds}-{i}"}

    @staticmethod
    def _wrap(msg) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=msg)])


class OfflinePolicyModel(_Standin):
    @property
    def _llm_type(self) -> str:
        return "offline-policy-standin"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        rounds = self._rounds(messages)
        out = self._by_name(messages)
        c = lambda name, args, i: self._call(name, args, rounds, i)  # noqa: E731

        if rounds == 0:
            msg = AIMessage(content="", tool_calls=[c("get_event_context", {}, 0), c("get_preferences", {}, 1)])
        elif rounds == 1:
            ref = json.loads(out["get_event_context"])["extraction"].get("cal_ref")
            calls = [c("rule_assessment", {}, 0), c("lookup_decision_history", {"cal_ref": ref or ""}, 1)]
            if ref:
                calls.append(c("get_calendar_event", {"event_id": ref}, 2))
            msg = AIMessage(content="", tool_calls=calls)
        elif rounds == 2:
            rule = json.loads(out["rule_assessment"])
            plan = plan_for(rule.get("category")) if rule["verdict"] == "ACT" else ["보류: 후속 공지/정보가 올 때까지 대기, 외부 행동 없음"]
            msg = AIMessage(content="", tool_calls=[
                c("write_todos", {"todos": [{"content": s, "status": "pending"} for s in plan]}, 0),
                c("task", {"description": "이 이벤트가 실질 변화인지·이미 처리되었는지·근거가 충분한지 감사하라.",
                           "subagent_type": "evidence-auditor"}, 1),
                c("task", {"description": "지금 알릴 때의 방해 비용과 침묵할 때의 손실을 분석하라.",
                           "subagent_type": "interruption-cost-analyst"}, 2)])
        else:
            rule = json.loads(out["rule_assessment"])
            verdict = rule["verdict"]
            plan = plan_for(rule.get("category")) if verdict == "ACT" else ["보류: 후속 공지/정보가 올 때까지 대기, 외부 행동 없음"]
            reports = {}
            for m in messages:
                if isinstance(m, ToolMessage) and m.name == "task":
                    try:
                        reports[m.tool_call_id.split("-")[-1]] = json.loads(m.content)
                    except ValueError:
                        pass
            aud, cost = reports.get("1", {}), reports.get("2", {})
            msg = AIMessage(content=json.dumps({
                "verdict": verdict, "reason_code": rule["reason_code"],
                "reason": f"[오프라인 정책] 조회·위임(감사 evidence_ok={aud.get('evidence_ok')}, 방해비용 impact={cost.get('impact')}) "
                          f"후 규칙 평가 채택 — {rule['reason']}",
                "plan": plan}, ensure_ascii=False))
        return self._wrap(msg)


class OfflineAuditorModel(_Standin):
    """evidence-auditor 대역: 허용된 읽기 전용 도구만 호출해 증거 감사 보고 JSON 을 만든다."""

    @property
    def _llm_type(self) -> str:
        return "offline-auditor-standin"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        rounds, out = self._rounds(messages), self._by_name(messages)
        c = lambda name, args, i: self._call(name, args, rounds, i)  # noqa: E731
        if rounds == 0:
            return self._wrap(AIMessage(content="", tool_calls=[c("get_event_context", {}, 0), c("rule_assessment", {}, 1)]))
        if rounds == 1:
            ref = json.loads(out["get_event_context"])["extraction"].get("cal_ref")
            return self._wrap(AIMessage(content="", tool_calls=[c("lookup_decision_history", {"cal_ref": ref or ""}, 0)]))
        rule, hist = json.loads(out["rule_assessment"]), json.loads(out["lookup_decision_history"])
        rc = rule.get("reason_code")
        report = {"evidence_ok": rule["verdict"] == "ACT",
                  "already_applied": rc == "already_applied", "already_handled": rc == "already_handled",
                  "missing_info": ["대상 일정 또는 새 시각/장소"] if rc == "info_insufficient" else [],
                  "findings": [f"규칙 평가 {rule['verdict']}/{rc}", f"관련 처리 이력 {len(hist)}건"]}
        return self._wrap(AIMessage(content=json.dumps(report, ensure_ascii=False)))


class OfflineCostAnalystModel(_Standin):
    """interruption-cost-analyst 대역: 선호·이벤트만 보고 영향도를 휴리스틱으로 추정한다(LLM 판단 아님)."""

    @property
    def _llm_type(self) -> str:
        return "offline-cost-analyst-standin"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        rounds, out = self._rounds(messages), self._by_name(messages)
        if rounds == 0:
            return self._wrap(AIMessage(content="", tool_calls=[self._call("get_event_context", {}, 0, 0),
                                                                  self._call("get_preferences", {}, 0, 1)]))
        ctx, prefs = json.loads(out["get_event_context"]), json.loads(out["get_preferences"])
        ex = ctx["extraction"]
        if ex.get("source") == "task_deadline":
            hours = (parse_dt(ex["due"]) - parse_dt(ctx["now"])).total_seconds() / 3600
            impact = "high" if hours <= prefs.get("deadline_alert_hours", 48) / 2 else "medium"
            silence, reversible = f"마감까지 {hours:.0f}시간 — 알리지 않으면 작업 시간 확보 기회를 놓침", False
        else:
            impact = "medium"
            silence, reversible = "알리지 않으면 변경된 일정/장소를 모르고 지나칠 수 있음", True
        report = {"impact": impact, "cost_of_interrupting": "사용자 승인 1회 요청 (승인 전 외부 행동 없음)",
                  "cost_of_silence": silence, "reversible": reversible}
        return self._wrap(AIMessage(content=json.dumps(report, ensure_ascii=False)))

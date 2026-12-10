"""오프라인 정책 모델 — Deep Agents 하네스를 API 키 없이 구동하기 위한 결정론적 '모델 대역'.

중요: 이것은 LLM 이 아니다. LangChain 채팅 모델 인터페이스만 흉내 내는 스크립트형 정책이며,
Deep Agents 의 에이전트 루프(모델 → 도구 호출 → 도구 결과 → 최종 답)는 실제 하네스가 돌린다.
- 1라운드: 이벤트 맥락·선호 조회
- 2라운드: 대상 일정·처리 이력·규칙 평가 조회
- 3라운드: 조회 결과로 최종 JSON(verdict/plan) 작성 (규칙 평가를 채택)
`python run.py --llm` 으로 실제 모델을 쓰면 이 대역 대신 사용자의 LLM 이 같은 도구로 직접 판단한다.
"""
from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .gate import plan_for


class OfflinePolicyModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "offline-policy-standin"

    def bind_tools(self, tools, **kwargs):  # 도구 스키마는 필요 없다(호출할 도구가 고정)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        rounds = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        out = {m.name: m.content for m in messages if isinstance(m, ToolMessage)}

        def call(name, args, i):
            return {"name": name, "args": args, "id": f"offline-{rounds}-{i}"}

        if rounds == 0:
            msg = AIMessage(content="", tool_calls=[call("get_event_context", {}, 0), call("get_preferences", {}, 1)])
        elif rounds == 1:
            ref = json.loads(out["get_event_context"])["extraction"].get("cal_ref")
            calls = [call("rule_assessment", {}, 0), call("lookup_decision_history", {"cal_ref": ref or ""}, 1)]
            if ref:
                calls.append(call("get_calendar_event", {"event_id": ref}, 2))
            msg = AIMessage(content="", tool_calls=calls)
        else:
            rule = json.loads(out["rule_assessment"])
            verdict = rule["verdict"]
            plan = plan_for(rule.get("category")) if verdict == "ACT" else ["보류: 후속 공지/정보가 올 때까지 대기, 외부 행동 없음"]
            msg = AIMessage(content=json.dumps({
                "verdict": verdict, "reason_code": rule["reason_code"],
                "reason": f"[오프라인 정책] 캘린더·이력·선호 조회 후 규칙 평가 채택 — {rule['reason']}",
                "plan": plan}, ensure_ascii=False))
        return ChatResult(generations=[ChatGeneration(message=msg)])

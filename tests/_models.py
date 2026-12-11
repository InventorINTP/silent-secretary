"""테스트 전용 채팅 모델: 정해진 '턴 스크립트'(도구 호출들 → 최종 답)를 재생한다. LLM 이 아니다."""
import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def task(subagent_type: str, description: str = "감사/분석하라"):
    return ("task", {"description": description, "subagent_type": subagent_type})


class TurnModel(BaseChatModel):
    """판정관 대역. scripts[event_id] = {"turns": [[(tool, args), ...], ...], "final": dict|str}.

    turns 를 순서대로 한 턴씩 실행(도구 호출)하고, 끝나면 final 을 최종 답으로 낸다.
    seen 에는 받은 ToolMessage 가 {tool_call_id: (tool_name, content)} 로 쌓인다(권한 거부 등 검사용).
    """
    scripts: dict = {}
    default_final: str = "이건 JSON 이 아님"
    seen: dict = {}

    @property
    def _llm_type(self):
        return "scripted-turns-test"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        eid = re.search(r"이벤트 (e\d+)", next(m.content for m in messages if isinstance(m, HumanMessage))).group(1)
        for m in messages:
            if isinstance(m, ToolMessage):
                self.seen[m.tool_call_id] = (m.name, str(m.content))
        sc = self.scripts.get(eid, {})
        turns = sc.get("turns", [])
        n = sum(1 for m in messages if isinstance(m, AIMessage))
        if n < len(turns):
            calls = [{"name": nm, "args": a, "id": f"{eid}-t{n}-{i}"} for i, (nm, a) in enumerate(turns[n])]
            msg = AIMessage(content="", tool_calls=calls)
        else:
            fin = sc.get("final", self.default_final)
            msg = AIMessage(content=fin if isinstance(fin, str) else json.dumps(fin, ensure_ascii=False))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def tool_results(self, name: str) -> list[str]:
        return [c for n, c in self.seen.values() if n == name]


class SubModel(BaseChatModel):
    """서브에이전트 대역: turns 를 한 번 실행하고(예: 금지된 도구 시도) final 보고를 낸다. boom=True 면 예외."""
    turns: list = []
    final: str = '{"evidence_ok": true, "findings": ["stub"]}'
    boom: bool = False
    seen: dict = {}

    @property
    def _llm_type(self):
        return "scripted-sub-test"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        if self.boom:
            raise RuntimeError("subagent exploded")
        for m in messages:
            if isinstance(m, ToolMessage):
                self.seen[m.tool_call_id] = (m.name, str(m.content))
        if not any(isinstance(m, AIMessage) for m in messages) and self.turns:
            calls = [{"name": nm, "args": a, "id": f"sub-{i}"} for i, (nm, a) in enumerate(self.turns)]
            msg = AIMessage(content="", tool_calls=calls)
        else:
            msg = AIMessage(content=self.final)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def tool_results(self, name: str) -> list[str]:
        return [c for n, c in self.seen.values() if n == name]

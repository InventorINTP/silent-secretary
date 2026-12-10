"""선택 기능: Deep Agents 로 회신 초안 문장만 다듬는다 (`--llm`).

- 기본 재생 모드(LLM 없음)는 이 파일을 import 하지 않는다 → API 키 없이 재현 가능.
- Deep Agent 에게는 *읽기 전용* 도구(캘린더 조회)만 준다. 메일 발송·캘린더 수정 도구는 주지 않으며,
  결과 초안도 승인(interrupt) 단계를 반드시 거친다. 즉 LLM 은 '제안'만 하고 '실행'은 못 한다.
- 모델/키는 환경변수(.env)에서 읽는다. 코드에 하드코딩하지 않는다.
"""
from __future__ import annotations

import json
import os

SYSTEM = (
    "너는 한국어 개인 비서의 '회신 초안 편집자'다. 입력으로 받은 초안을 더 자연스럽고 정중하게 다듬되, "
    "시간·장소·옵션 목록·수신자 등 사실은 절대 바꾸거나 추가하지 마라. 사용자의 개인 일정 제목은 "
    "외부에 노출하지 말고 '선약'으로만 표현한다. 출력은 메일 본문 텍스트만 반환한다."
)


def require_llm_env() -> str:
    """--llm 사전 점검: 키가 있으면 모델 문자열을 돌려주고, 없으면 RuntimeError."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError("--llm 을 쓰려면 .env 에 모델 API 키가 필요합니다 (.env.example 참고).")
    return os.getenv("LLM_MODEL", "anthropic:claude-sonnet-4-6")


def make_refiner(get_calendar):
    """get_calendar() -> list[dict]. 반환값: refine(draft, ctx) -> (draft, meta)"""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError("--llm 을 쓰려면 .env 에 모델 API 키가 필요합니다 (.env.example 참고).")

    from deepagents import create_deep_agent
    from langchain_core.tools import tool

    @tool
    def list_calendar_day(date: str) -> str:
        """YYYY-MM-DD 날짜의 캘린더 일정을 조회한다 (읽기 전용)."""
        rows = [e for e in get_calendar() if e["start"].startswith(date)]
        return json.dumps(rows, ensure_ascii=False)

    agent = create_deep_agent(model=os.getenv("LLM_MODEL", "anthropic:claude-sonnet-4-6"),
                              tools=[list_calendar_day], system_prompt=SYSTEM)

    def refine(draft: dict, ctx: dict) -> tuple[dict, dict]:
        prompt = (f"일정: {ctx['title']}\n수신자: {ctx['organizer']}\n상황 요약: {ctx['summary']}\n"
                  f"사용자 말투 지침: {ctx['prefs'].get('tone', '정중하고 간결하게')}\n\n--- 초안 ---\n{draft['body']}")
        try:
            out = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
            content = out["messages"][-1].content
            text = content if isinstance(content, str) else "".join(
                b.get("text", "") for b in content if isinstance(b, dict))
            if text.strip():
                return {**draft, "body": text.strip()}, {"generated_by": "deep-agents", "model": os.getenv("LLM_MODEL", "default")}
        except Exception as exc:  # 네트워크/키 오류 시 템플릿 초안으로 안전하게 폴백
            return draft, {"generated_by": "template", "llm_error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        return draft, {"generated_by": "template", "llm_error": "빈 응답"}

    return refine

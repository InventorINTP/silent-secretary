"""Deep Agents 기반 게이트 판단 + 계획(plan) 단계.

`create_deep_agent` 로 만든 에이전트가 **읽기 전용 도구**(캘린더·처리 이력·선호·이동시간·규칙 평가 조회)를
호출해 이벤트를 판단하고 {verdict, reason, plan} JSON 을 돌려준다.

안전 설계
- 규칙 기반 사전 차단(광고·이미 반영·이미 처리 등 SILENT)은 이 에이전트 *이전*에 확정된다. 에이전트는 되살릴 수 없다.
- 에이전트는 ACT/HOLD 후보만 본다. 허용 변경: ACT→HOLD/SILENT 로 '낮추기'. HOLD→ACT '올리기'는 근거 데이터가
  없으므로 금지(HOLD 유지).
- 커스텀 도구는 전부 읽기 전용. Deep Agents 내장 가상 파일시스템 쓰기는 FilesystemPermission(deny write)로 차단.
  메일 발송·캘린더 수정 도구는 아예 주지 않는다 (외부 행동은 graph.py 의 approval→execute 에서만).
- 출력이 JSON 스키마에 맞지 않거나 예외가 나면 규칙 판정으로 폴백하고 trace 에 error 를 남긴다.
- 모델: 기본은 키 없이 재현되는 OfflinePolicyModel(대역). `--llm` 이면 실제 LLM.
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from . import tools as T
from .gate import plan_for

READ_ONLY_TOOLS = ["get_event_context", "list_calendar_day", "get_calendar_event", "lookup_decision_history",
                   "get_preferences", "estimate_travel", "rule_assessment"]

SYSTEM = """너는 한국어 개인 비서의 '침묵 게이트 판정관'이다. 사용자가 묻기 전에, 이 이벤트가 사용자를 방해할 가치가
있는지 판단한다. 반드시 읽기 전용 도구로 근거를 조회한 뒤 판단하라(최소: get_event_context, rule_assessment).
- verdict: ACT(실질 영향 있음, 대안/초안 준비) | HOLD(정보 부족, 아무것도 하지 않고 대기) | SILENT(알릴 필요 없음)
- 광고·이미 반영·이미 처리된 건은 이미 사전 차단되었다. 네가 보는 것은 통과한 후보뿐이다.
- 확신이 없으면 ACT 로 올리지 말고 HOLD. 파일 쓰기나 외부 전송은 할 수 없고 하려 하지 마라.
- 마지막 메시지는 아래 JSON 하나만 출력한다(설명·코드펜스 금지):
  {"verdict":"ACT|HOLD|SILENT","reason_code":"snake_case","reason":"한 문장 근거","plan":["단계1","단계2",...]}
  plan 은 ACT 일 때 3~8단계(조회→검사→대안/초안→승인 요청→승인 시 실행), 그 외에는 대기 사유 1단계."""


class DeepJudge:
    def __init__(self, rt, model=None, label: str | None = None):
        from deepagents import create_deep_agent
        from deepagents.middleware.filesystem import FilesystemPermission

        self.rt, self.ctx = rt, {}
        self.offline = model is None
        if model is None:
            from .offline_model import OfflinePolicyModel
            model = OfflinePolicyModel()
        self.label = label or ("deep-agents(offline-standin)" if self.offline else f"deep-agents({model})")
        self.agent = create_deep_agent(
            model=model, tools=self._build_tools(), system_prompt=SYSTEM,
            permissions=[FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")])

    # ---- 읽기 전용 도구 (self.ctx 에 현재 이벤트 맥락이 들어 있다)
    def _build_tools(self):
        rt = self.rt

        @tool
        def get_event_context() -> str:
            """현재 판단 대상 이벤트의 원본과 추출 결과(extraction), 수신 시각을 조회한다. (읽기 전용)"""
            ev = {k: v for k, v in self.ctx["event"].items() if k != "scenario"}
            return json.dumps({"event": ev, "extraction": self.ctx["extraction"], "now": self.ctx["event"]["received_at"]},
                              ensure_ascii=False)

        @tool
        def list_calendar_day(date: str) -> str:
            """YYYY-MM-DD 날짜의 캘린더 일정 목록을 조회한다. (읽기 전용)"""
            return json.dumps([e for e in rt.cal.snapshot() if e["start"].startswith(date)], ensure_ascii=False)

        @tool
        def get_calendar_event(event_id: str) -> str:
            """캘린더 일정 하나를 id 로 조회한다. 없으면 null. (읽기 전용)"""
            return json.dumps(T.by_id(rt.cal.snapshot(), event_id), ensure_ascii=False)

        @tool
        def lookup_decision_history(cal_ref: str = "") -> str:
            """이미 처리한 판단 이력을 조회한다. cal_ref(캘린더 일정 id)를 주면 해당 일정 관련만. (읽기 전용)"""
            rows = [{k: d.get(k) for k in ("event_id", "cal_ref", "outcome", "superseded_by")}
                    for d in rt.memory.decisions if not cal_ref or d["cal_ref"] == cal_ref]
            return json.dumps(rows, ensure_ascii=False)

        @tool
        def get_preferences() -> str:
            """사용자 선호(지역·이동 허용치·버퍼·근무시간·보호 시간대 등)를 조회한다. (읽기 전용)"""
            return json.dumps({k: v for k, v in rt.prefs.items() if not k.startswith("_")}, ensure_ascii=False)

        @tool
        def estimate_travel(from_place: str, to_place: str) -> str:
            """두 장소 사이 예상 편도 이동 분(예제용 가상 값)을 조회한다. (읽기 전용)"""
            m, assumed = rt.geo.minutes(from_place, to_place)
            return json.dumps({"minutes": m, "assumed": assumed}, ensure_ascii=False)

        @tool
        def rule_assessment() -> str:
            """결정론적 규칙 엔진의 참고 평가(verdict/category/diffs)를 조회한다. 참고용이며 따를 의무는 없다. (읽기 전용)"""
            r = self.ctx["rules"]
            return json.dumps({k: r.get(k) for k in ("verdict", "reason_code", "reason", "category", "diffs", "supersedes")},
                              ensure_ascii=False)

        return [get_event_context, list_calendar_day, get_calendar_event, lookup_decision_history,
                get_preferences, estimate_travel, rule_assessment]

    # ---- 판단
    def judge(self, event: dict, extraction: dict, rules: dict) -> tuple[dict, list[dict]]:
        """rules(규칙 평가: ACT/HOLD 후보)를 받아 최종 gate dict 와 trace steps 를 돌려준다."""
        self.ctx = {"event": event, "extraction": extraction, "rules": rules}
        meta = {"engine": self.label, "tool_calls": [], "agrees_with_rules": None, "error": None}
        try:
            res = self.agent.invoke({"messages": [{"role": "user", "content": (
                f"이벤트 {event['id']}({event['type']})가 사용자에게 알릴 가치가 있는지 판단하고 plan 을 작성하라.")}]},
                config={"recursion_limit": 40})
            meta["tool_calls"] = [tc["name"] for m in res["messages"] if isinstance(m, AIMessage) for tc in (m.tool_calls or [])]
            out = self._parse(res["messages"][-1].content)
        except Exception as exc:  # 네트워크·키·파싱 오류 → 규칙 판정 폴백
            meta["error"] = f"{type(exc).__name__}: {str(exc)[:140]}"
            out = None

        final = dict(rules)
        if out is None:
            meta["fallback"] = "rules"
            final["plan"] = None
        else:
            v = out["verdict"]
            note = None
            if rules["verdict"] == "HOLD" and v == "ACT":
                v, note = "HOLD", "에이전트가 HOLD→ACT 상향을 시도했으나 근거 데이터가 없어 HOLD 유지"
            meta["agrees_with_rules"] = (v == rules["verdict"])
            if note:
                meta["guard"] = note
            final.update(verdict=v, plan=out["plan"])
            if v != rules["verdict"]:
                final.update(reason_code=f"judge_{v.lower()}", reason=out["reason"])
            else:
                final["reason"] = out["reason"]
        final["judge"] = meta
        steps = [{"node": "gate", "tool": "deep_agent_judge",
                  "detail": f"{meta['engine']} | 도구 호출 {len(meta['tool_calls'])}회({', '.join(dict.fromkeys(meta['tool_calls']))})"
                            + (f" | 폴백: {meta['error']}" if meta["error"] else f" | 규칙과 {'일치' if meta['agrees_with_rules'] else '불일치'}"
                               + (f" | {meta['guard']}" if meta.get('guard') else ""))}]
        return final, steps

    @staticmethod
    def _parse(content) -> dict:
        text = content if isinstance(content, str) else "".join(b.get("text", "") for b in content if isinstance(b, dict))
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("JSON 없음")
        d = json.loads(m.group(0))
        if d.get("verdict") not in ("ACT", "HOLD", "SILENT") or not isinstance(d.get("reason"), str):
            raise ValueError("스키마 불일치")
        plan = d.get("plan")
        if d["verdict"] == "ACT":
            if not (isinstance(plan, list) and 2 <= len(plan) <= 10 and all(isinstance(x, str) for x in plan)):
                raise ValueError("ACT 인데 plan 이 유효하지 않음")
        else:
            plan = plan if isinstance(plan, list) and all(isinstance(x, str) for x in plan) else ["대기"]
        return {"verdict": d["verdict"], "reason": d["reason"], "plan": plan}

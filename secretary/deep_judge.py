"""Deep Agents 기반 게이트 판단 + 계획(write_todos) + 서브에이전트 위임(task).

`create_deep_agent` 로 만든 판정관이 **읽기 전용 도구**로 근거를 모으고, 두 전문 서브에이전트에게 `task` 로 위임한 뒤
{verdict, reason_code, reason, plan} JSON 을 돌려준다.

구조 (Deep Agents 의 세 축을 모두 사용)
- 계획  : `TodoListMiddleware` 가 주는 `write_todos`. 판정관이 계획을 먼저 세우고, ACT 일 때 그 목록이 곧 plan 이 된다.
- 위임  : `task` 로 호출하는 서브에이전트 2개 — evidence-auditor(증거 감사), interruption-cost-analyst(방해 비용).
          각자 *더 좁은* 읽기 전용 도구 목록과 자기 시스템 프롬프트를 가지며 컨텍스트가 격리된다.
- 도구  : 커스텀 도구는 전부 읽기 전용 7개. 메일 발송·캘린더 수정 도구는 아예 없다.

안전 설계 (프롬프트가 아니라 코드로 강제)
- 규칙 기반 사전 차단(광고·이미 반영·이미 처리 등 SILENT)은 이 에이전트 *이전*에 확정된다. 에이전트는 되살릴 수 없다.
- HOLD→ACT '올리기'는 근거 데이터가 없으므로 금지(HOLD 유지).
- ACT→HOLD/SILENT '낮추기'(= 사용자를 방해하지 않기로 하는 결정)는 evidence-auditor 에게 실제로 위임한 기록이 있을
  때만 인정한다. 오탐 침묵(false silence) 이 침묵 비서의 가장 큰 위험이므로, 침묵은 증거로 '얻어야' 한다.
- Deep Agents 내장 가상 파일시스템 쓰기(write_file/edit_file/delete)는 FilesystemPermission(deny write)로 차단.
  서브에이전트도 이 차단을 상속하고, 자기 도구 목록 밖의 도구는 호출할 수 없다. `execute` 는 샌드박스 백엔드가 없어 불가.
- 출력이 JSON 스키마에 맞지 않거나 예외가 나면 규칙 판정으로 폴백하고 trace 에 error 를 남긴다.
- 모델: 기본은 키 없이 재현되는 오프라인 정책 모델(대역). `--llm` 이면 실제 LLM(서브에이전트는 메인 모델 상속).
"""
from __future__ import annotations

import json
import re

from langchain.agents.middleware import TodoListMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from . import tools as T

READ_ONLY_TOOLS = ["get_event_context", "list_calendar_day", "get_calendar_event", "lookup_decision_history",
                   "get_preferences", "estimate_travel", "rule_assessment"]

AUDITOR = "evidence-auditor"
ANALYST = "interruption-cost-analyst"

# 서브에이전트별 최소 권한 도구 목록 (READ_ONLY_TOOLS 의 부분집합이어야 한다 — 테스트로 강제)
SUBAGENT_TOOLS = {
    AUDITOR: ["get_event_context", "list_calendar_day", "get_calendar_event", "lookup_decision_history", "rule_assessment"],
    ANALYST: ["get_event_context", "get_preferences", "estimate_travel", "list_calendar_day"],
}

SUBAGENT_DESCRIPTIONS = {
    AUDITOR: "이 이벤트가 정말 실질 변화인지(이미 반영/이미 처리 아님), 판단 근거 정보가 충분한지 읽기 전용으로 감사한다. "
             "ACT 후보를 HOLD/SILENT 로 낮추려면 반드시 먼저 호출해야 한다.",
    ANALYST: "사용자를 지금 방해했을 때의 비용과 침묵했을 때의 비용(영향도·되돌림 가능성)을 사용자 선호 기준으로 분석한다.",
}

SUBAGENT_PROMPTS = {
    AUDITOR: """너는 '증거 감사관'이다. 최종 verdict 는 내리지 않는다. 읽기 전용 도구로만 확인하고 JSON 하나만 반환한다.
확인 항목: ① 캘린더/처리 이력과 비교해 실질 변화가 있는가 ② 이미 반영·이미 처리된 건이 아닌가 ③ 판단에 필요한 정보가 빠지지 않았는가.
출력(설명·코드펜스 금지): {"evidence_ok":true|false,"already_applied":bool,"already_handled":bool,"missing_info":["..."],"findings":["한 문장 근거",...]}""",
    ANALYST: """너는 '방해 비용 분석관'이다. 최종 verdict 는 내리지 않는다. 읽기 전용 도구로만 확인하고 JSON 하나만 반환한다.
확인 항목: ① 알리지 않았을 때의 손실(영향도) ② 알렸을 때의 방해 비용(사용자 선호·근무시간) ③ 되돌릴 수 있는 일인가.
출력(설명·코드펜스 금지): {"impact":"high|medium|low","cost_of_interrupting":"한 문장","cost_of_silence":"한 문장","reversible":true|false}""",
}

SYSTEM = """너는 한국어 개인 비서의 '침묵 게이트 판정관'이다. 사용자가 묻기 전에, 이 이벤트가 사용자를 방해할 가치가
있는지 판단한다. 절차는 반드시 이 순서를 따른다.
1) write_todos 로 판단 계획을 먼저 세운다. ACT 로 판정하면 이 목록이 그대로 실행 계획이 되므로 3~8단계
   (조회→검사→대안/초안→승인 요청→승인 시 실행)로 쓴다.
2) 읽기 전용 도구로 근거를 조회한다(최소: get_event_context, rule_assessment).
3) task 도구로 전문 서브에이전트에게 위임한다: evidence-auditor(증거 감사), interruption-cost-analyst(방해 비용 분석).
   ACT 후보를 SILENT/HOLD 로 낮추려면 evidence-auditor 보고가 필수다. 보고 없이 낮추면 코드가 낮춤을 무시한다.
4) 마지막 메시지는 아래 JSON 하나만 출력한다(설명·코드펜스 금지).
- verdict: ACT(실질 영향 있음, 대안/초안 준비) | HOLD(정보 부족, 아무것도 하지 않고 대기) | SILENT(알릴 필요 없음)
- 광고·이미 반영·이미 처리된 건은 이미 사전 차단되었다. 네가 보는 것은 통과한 후보뿐이다.
- 확신이 없으면 ACT 로 올리지 말고 HOLD. 파일 쓰기나 외부 전송은 할 수 없고 하려 하지 마라.
  {"verdict":"ACT|HOLD|SILENT","reason_code":"snake_case","reason":"한 문장 근거","plan":["단계1","단계2",...]}
  plan 은 ACT 일 때 3~8단계, 그 외에는 대기 사유 1단계."""


class DeepJudge:
    def __init__(self, rt, model=None, label: str | None = None, subagent_model=None,
                 require_audit_for_silence: bool = True):
        from deepagents import create_deep_agent
        from deepagents.middleware.filesystem import FilesystemPermission

        self.rt, self.ctx = rt, {}
        self.offline = model is None
        self.require_audit = require_audit_for_silence
        if model is None:
            from .offline_model import OfflineAuditorModel, OfflineCostAnalystModel, OfflinePolicyModel
            model = OfflinePolicyModel()
            sub_models = {AUDITOR: OfflineAuditorModel(), ANALYST: OfflineCostAnalystModel()}
        else:  # 실제/테스트 모델: subagent_model 이 없으면 서브에이전트는 메인 모델을 상속
            sub_models = {AUDITOR: subagent_model, ANALYST: subagent_model}
        self.label = label or ("deep-agents(offline-standin)" if self.offline else f"deep-agents({model})")

        tool_list = self._build_tools()
        self.subagents = self._build_subagents({t.name: t for t in tool_list}, sub_models)
        self.agent = create_deep_agent(
            model=model, tools=tool_list, subagents=self.subagents, system_prompt=SYSTEM,
            middleware=[TodoListMiddleware()],  # write_todos (이 버전은 기본 도구에 없어 명시 추가)
            permissions=[FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")])

    # ---- 서브에이전트: 이름·설명·프롬프트·좁은 도구 목록. model 이 None 이면 키 자체를 넣지 않아 메인 모델을 상속한다.
    @staticmethod
    def _build_subagents(by_name: dict, sub_models: dict) -> list[dict]:
        specs = []
        for name, names in SUBAGENT_TOOLS.items():
            spec = {"name": name, "description": SUBAGENT_DESCRIPTIONS[name], "system_prompt": SUBAGENT_PROMPTS[name],
                    "tools": [by_name[n] for n in names]}
            if sub_models.get(name) is not None:
                spec["model"] = sub_models[name]
            specs.append(spec)
        return specs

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
        meta = {"engine": self.label, "tool_calls": [], "delegations": [], "subagent_reports": {}, "todos": [],
                "plan_source": None, "agrees_with_rules": None, "error": None}
        try:
            res = self.agent.invoke({"messages": [{"role": "user", "content": (
                f"이벤트 {event['id']}({event['type']})가 사용자에게 알릴 가치가 있는지 판단하고 plan 을 작성하라.")}]},
                config={"recursion_limit": 60})
            msgs = res["messages"]
            meta["tool_calls"] = [tc["name"] for m in msgs if isinstance(m, AIMessage) for tc in (m.tool_calls or [])]
            meta["delegations"], meta["subagent_reports"] = self._delegations(msgs)
            meta["todos"] = [str(t.get("content", "")).strip() for t in (res.get("todos") or []) if isinstance(t, dict)]
            out = self._parse(msgs[-1].content)
        except Exception as exc:  # 네트워크·키·파싱 오류 → 규칙 판정 폴백
            meta["error"] = f"{type(exc).__name__}: {str(exc)[:140]}"
            out = None

        final = dict(rules)
        if out is None:
            meta["fallback"] = "rules"
            final["plan"], final["plan_source"] = None, None
        else:
            v, guards, trusted = out["verdict"], [], True
            if rules["verdict"] == "HOLD" and v == "ACT":
                v, trusted = "HOLD", False
                guards.append("에이전트가 HOLD→ACT 상향을 시도했으나 근거 데이터가 없어 HOLD 유지")
            if self.require_audit and rules["verdict"] == "ACT" and v in ("HOLD", "SILENT"):
                if AUDITOR not in meta["delegations"]:
                    guards.append(f"에이전트가 ACT→{v} 낮춤을 시도했으나 {AUDITOR} 위임 근거가 없어 ACT 유지(침묵은 증거로 얻어야 함)")
                    v, trusted = "ACT", False
                elif not self._supports_quieting(v, meta["subagent_reports"]):
                    guards.append(f"에이전트가 ACT→{v} 낮춤을 시도했으나 서브에이전트 보고가 이를 뒷받침하지 않아 ACT 유지")
                    v, trusted = "ACT", False
            meta["agrees_with_rules"] = (v == rules["verdict"])
            if guards:
                meta["guard"] = " | ".join(guards)

            plan, plan_src = None, None
            if trusted:
                todos = meta["todos"]
                if v == "ACT" and 3 <= len(todos) <= 8:
                    plan, plan_src = todos, "write_todos"  # Deep Agents 계획 도구가 만든 목록이 실행 계획
                elif v == "ACT":
                    plan, plan_src = out["plan"], "json"  # todos 가 없거나 길이가 맞지 않으면 JSON plan
                else:
                    plan = out["plan"]  # HOLD/SILENT 는 실행 계획이 없다(대기 사유만) → plan_source 없음
            final.update(verdict=v, plan=plan, plan_source=plan_src)  # plan=None 이면 graph 가 규칙 기본 plan 사용
            meta["plan_source"] = plan_src
            if trusted:  # 가드가 막은 경우엔 에이전트의 사유를 쓰지 않고 규칙 사유를 유지
                if v != rules["verdict"]:
                    final.update(reason_code=f"judge_{v.lower()}", reason=out["reason"])
                else:
                    final["reason"] = out["reason"]
        final["judge"] = meta

        dele = ", ".join(meta["delegations"]) or "없음"
        steps = [{"node": "gate", "tool": "deep_agent_judge",
                  "detail": f"{meta['engine']} | 도구 호출 {len(meta['tool_calls'])}회({', '.join(dict.fromkeys(meta['tool_calls']))})"
                            f" | 위임: {dele} | 계획 출처: {meta['plan_source'] or '-'}"
                            + (f" | 폴백: {meta['error']}" if meta["error"] else f" | 규칙과 {'일치' if meta['agrees_with_rules'] else '불일치'}"
                               + (f" | {meta['guard']}" if meta.get('guard') else ""))}]
        return final, steps

    @staticmethod
    def _delegations(msgs) -> tuple[list[str], dict]:
        """실제로 응답까지 받은 유효한 `task` 위임만 센다(존재하지 않는 서브에이전트 이름은 무시)."""
        asked = {tc["id"]: (tc.get("args") or {}).get("subagent_type")
                 for m in msgs if isinstance(m, AIMessage) for tc in (m.tool_calls or []) if tc["name"] == "task"}
        names, reports = [], {}
        for m in msgs:
            if isinstance(m, ToolMessage) and m.tool_call_id in asked and asked[m.tool_call_id] in SUBAGENT_TOOLS:
                name = asked[m.tool_call_id]
                if name not in names:
                    names.append(name)
                text = m.content if isinstance(m.content, str) else str(m.content)
                mm = re.search(r"\{.*\}", text, re.S)
                try:
                    reports[name] = json.loads(mm.group(0)) if mm else text[:200]
                except ValueError:
                    reports[name] = text[:200]
        return names, reports

    @staticmethod
    def _supports_quieting(target: str, reports: dict) -> bool:
        """서브에이전트 보고가 'ACT 후보를 낮추는' 결정을 실제로 뒷받침하는가 (보고 내용을 본다).
        - HOLD   : 감사관이 근거 부족을 보고(evidence_ok=false 또는 missing_info 존재)
        - SILENT : 감사관이 이미 반영/이미 처리됨을 보고, 또는 방해비용 분석관이 영향도 low 를 보고
        감사관이 '실질 변화 맞음'이라고 보고한 건은 낮출 수 없다."""
        a, c = reports.get(AUDITOR), reports.get(ANALYST)
        if not isinstance(a, dict):
            return False
        if target == "HOLD":
            return a.get("evidence_ok") is False or bool(a.get("missing_info"))
        return bool(a.get("already_applied") or a.get("already_handled")) or (isinstance(c, dict) and c.get("impact") == "low")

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

# 🔇 Silent Secretary — "묻기 전에 판단하고, 승인 전엔 움직이지 않는" 일정 비서

일정 변경 · 공지 메일 · 할 일 마감 이벤트를 **먼저 감지·판단**하고, 중요한 변화에만 **대안 일정표/회신 초안**을 만들어 올립니다.
메일 발송·캘린더 수정 같은 **외부 행동은 사용자 승인(Approve/Reject) 전에는 코드 수준에서 실행되지 않으며**,
광고·이미 반영된 건 같은 불필요한 알림은 **침묵(SILENT)** 으로 걸러냅니다.

- 실시간 API 불필요: `data/` 의 예제 이벤트를 **재생(replay)** 하여 키 없이 바로 재현됩니다.
- 하네스: **LangGraph** (StateGraph + 체크포인터 + `interrupt` 기반 Human-in-the-loop)
- 핵심 판단: **Deep Agents** (`create_deep_agent`)가 게이트 판단·계획·위임을 수행 (`secretary/deep_judge.py`)
  - **계획**: `write_todos` — ACT 일 때 에이전트가 쓴 todo 목록이 곧 실행 plan
  - **위임**: `task` 로 서브에이전트 2개 호출 — `evidence-auditor`(증거 감사), `interruption-cost-analyst`(방해 비용). 각자 더 좁은 읽기 전용 도구만 가짐
  - **침묵은 증거로 얻는다**: ACT 후보를 SILENT/HOLD 로 낮추는 결정은 `evidence-auditor` 에 위임했고 그 **보고 내용이 낮춤을 뒷받침**할 때만 인정 (코드로 강제)
- 광고·이미 반영·이미 처리 같은 SILENT 는 규칙 사전 차단이 먼저 확정 → Deep Agent 는 ACT/HOLD 후보만 판단

---

## 1. 빠른 실행 (API 키 없이 1분)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py                                          # 7개 이벤트 재생 (승인 응답은 data/approvals_script.json)
python run.py --approvals interactive                  # 직접 a/r/d 로 승인·거절·보류
python run.py --compare-prefs data/preferences_alt.json  # 선호 파일 바꾸면 판단이 어떻게 달라지는지 비교
python run.py --llm                                    # 실제 LLM 으로 판단·초안 (.env 키 필요, 아래 7절 참고)
python run.py --judge rules                            # Deep Agents 없이 규칙만(비교용)
pytest -q                                              # 자동 검증 30개 (기존 10 + Deep Agent 계층 6 + 구조·가드·개인정보 14)
```

결과물: 콘솔 로그, `traces/trace.json`(핵심 실행 로그), `out/outbox/*.txt`(승인된 메일 — 실제 전송 아님), `out/calendar_after.json`.
샘플 실행 로그 전문: [`traces/example_run.log`](traces/example_run.log)

`--llm` 은 `.env.example` 을 `.env` 로 복사해 키를 넣어야 동작합니다. 키가 없으면 안내 메시지와 함께 종료합니다. 기본 재생은 키 없이 **오프라인 정책 모델**로 Deep Agents 를 구동합니다(7절).

## 2. 폴더 구조

```
silent-secretary/
├── README.md  requirements.txt  .env.example  .gitignore
├── run.py                      # CLI 진입점 (재생 / 승인 모드 / 선호 비교 / --llm)
├── data/
│   ├── events.json             # 5개 시나리오(7개 이벤트)
│   ├── calendar.json           # 기존 캘린더
│   ├── preferences.json        # ★ 사용자 선호 (이걸 바꾸면 판단이 바뀜)
│   ├── preferences_alt.json    # 비교용 선호
│   ├── travel_times.json       # 지역 간 이동시간 (예제용 가상 값)
│   └── approvals_script.json   # 재현용 승인 응답 스크립트
├── secretary/
│   ├── graph.py                # LangGraph 하네스 (계획·도구호출·상태·interrupt·실행·trace)
│   ├── gate.py                 # 규칙 사전 차단 + 후보 판정(SILENT/HOLD/ACT), 기본 plan
│   ├── deep_judge.py           # ★ Deep Agents 게이트 판단 — write_todos 계획 + 서브에이전트 2개 위임 + 침묵 가드 (읽기 전용 도구 7개, 쓰기 deny)
│   ├── offline_model.py        # 키 없이 Deep Agents 루프를 돌리는 결정론적 모델 대역(판정관 + 서브에이전트 2개)
│   ├── extract.py              # 메일/캘린더/할 일 → 공통 구조 (규칙 기반)
│   ├── tools.py                # 충돌 검사, 이동시간, 대안 슬롯, 집중 블록
│   ├── drafts.py               # 대안 일정표 · 회신 초안 템플릿
│   ├── adapters.py             # 외부 행동 어댑터 + 승인 가드(ApprovalGrant)
│   ├── approval.py             # scripted / interactive / *-all 승인 제공자
│   ├── memory.py               # 처리 이력(이미 처리된 건, 정정 연결)
│   ├── llm_layer.py            # (선택) --llm 키 점검 + Deep Agents 초안 보정
│   └── runner.py               # 재생 루프, 콘솔 출력, trace 저장, 선호 비교
├── tests/test_agent.py         # 기존 10개 (그대로)
├── tests/test_deep_judge.py    # Deep Agent 계층 6개 (1개는 '위임 후 낮춤 허용'으로 갱신)
├── tests/test_deep_agents_structure.py  # 계획·위임·최소 권한·침묵 가드·개인정보 14개
├── tests/_models.py            # 테스트 전용 스크립트형 모델(LLM 아님)
└── traces/                     # trace.json, trace_alt.json, example_run.log
```

## 3. 아키텍처

```mermaid
flowchart LR
  E[이벤트 재생<br/>메일·캘린더·할 일] --> I[intake<br/>구조화]
  I --> RP{rule_prefilter<br/>광고·이미 반영·이미 처리}
  RP -- SILENT 확정 --> F[finalize<br/>trace·메모리]
  RP -- ACT/HOLD 후보 --> DA[[Deep Agent 판정관<br/>읽기 전용 도구]]
  DA <-. task .-> SA[[서브에이전트 2개<br/>evidence-auditor · interruption-cost-analyst]]
  DA -- SILENT/HOLD<br/>(감사관 위임 필요) --> F
  DA -- ACT + plan --> P[plan] --> A[analyze<br/>충돌·선호 검사] --> R[propose<br/>대안표·회신 초안]
  R --> H{{approval<br/>interrupt}}
  H -- approve --> X[execute<br/>ApprovalGrant 필요] --> F
  H -- reject/defer --> F
```

| 노드 | 하는 일 |
|---|---|
| `gate` (1단계 규칙) | 광고·이미 반영·이미 처리·너무 이른 마감 → **SILENT 확정**(Deep Agent 호출 없음), 정보 부족 → HOLD 후보, 실질 변화 → ACT 후보 |
| `gate` (2단계 Deep Agent) | `create_deep_agent` 가 `write_todos` 로 계획을 세우고, 읽기 전용 도구로 조회하고, `task` 로 두 서브에이전트에 위임한 뒤 ACT/HOLD/SILENT 를 JSON 으로 판정. 허용: ACT→HOLD/SILENT 낮추기(**evidence-auditor 위임 + 보고가 뒷받침할 때만**). 금지: HOLD→ACT 올리기, SILENT 되살리기. 오류·스키마 불일치·서브에이전트 예외 시 규칙 판정으로 폴백 |
| `plan` | ACT 일 때 `write_todos` 목록(3~8단계)을 plan 으로 채택, 아니면 JSON plan, 실패 시 규칙 기본 plan. trace 의 `write_plan[deep-agent]` + `[write_todos]` 표기로 구분 |
| `analyze` | 겹침 + **이동시간·버퍼 부족** 검사, 근무시간·보호 시간대·선호 지역·이동 허용치 검사 |
| `propose` | 원안 유지 가능 여부 + 대안 슬롯 3개, 회신 초안, 집중 블록 계획 |
| `approval` | `langgraph.types.interrupt` 로 그래프를 멈추고 사용자 응답으로 재개 |
| `execute` | 승인된 행동만 실행. `ApprovalGrant` 없이 어댑터 호출 시 `ApprovalRequired` 로 실패 |
| `finalize` | trace 항목 생성, 처리 이력 갱신, 정정 시 이전 판단을 `superseded` 처리 |

## 4. 시나리오 (`data/events.json`)

| ID | 시나리오 | 게이트 | 승인 | 결과 |
|---|---|---|---|---|
| e01 | 팀장이 프로젝트 리뷰를 15:30로 변경 → 선약(16:00)과 겹침 | ACT | approve | ✅ PROCESSED — 원안 유지+대안 3개 표, 회신 초안, 메일 발송 |
| e02 | `(광고) 연말 특가 쿠폰` | SILENT(promo) | – | 🔇 SILENT |
| e03 | "장소는 판교 오피스 3층 회의실" — 캘린더에 이미 동일 | SILENT(already_applied) | – | 🔇 SILENT |
| e04 | "다음 주 일정 변경 예정, 세부는 추후 공지" | HOLD(info_insufficient) | – | ⏸ HOLD |
| e05 | 스터디 장소가 일산으로 변경 → 편도 70분 > 허용 50분 | ACT | **reject** | 🚫 REJECTED — 옵션표·초안은 만들었지만 아무것도 실행 안 됨 |
| e06 | "[정정] 일산이 아니라 분당 북카페" | ACT(correction) | approve | ♻️ CORRECTED — e05 판단 대체, 캘린더 장소 갱신 |
| e07 | 할 일 «분기 보고서» 마감 33시간 전 | ACT | approve | ✅ PROCESSED — 집중 블록 등록 + 다음 날 대체 계획 |

## 5. 심사 기준 매핑

| 기준 | 구현 위치 | 확인 방법 |
|---|---|---|
| 유용성·판단 정확성 (55) | `gate.py`(규칙 사전 차단: 캘린더 **실제 차이(diff)**·처리 이력) + `deep_judge.py`(Deep Agent 판정) | e02·e03·e04, `tests::test_silent_gate_reasons`, `test_deep_judge.py` |
| 작업 완수 (20) | `tools.py`+`drafts.py` — 조회→판단→**대안 일정표 + 바로 보낼 수 있는 초안** | e01·e05·e07 콘솔 로그, `out/outbox/e01_1.txt` |
| 개인화 (15) | `preferences.json` 의 지역·이동 허용치·버퍼·근무시간·보호 시간대·집중 블록 길이 | `python run.py --compare-prefs data/preferences_alt.json` |
| 통제·추적 (10) | `adapters.py` 가드 + `interrupt` + `traces/trace.json` | `tests::test_guard_*`, `test_rejection_has_no_side_effects` |

### 개인화 비교 결과 (실제 실행 출력)

| 이벤트 | preferences.json | preferences_alt.json |
|---|---|---|
| e01 | 원안 가능, 대안 13:30 / 18:00 / 11:00 | 원안 **불가**(버퍼 40분), 대안 13:30 / 11:00 / 09:30 |
| e05 | 이동 초과 → 옵션표·회신 초안 | 충돌 없음 → 캘린더 동기화 |
| e07 | 09:30~11:30 (120분 1블록) | 09:30~10:30 + 17:00~18:00 (60분 2블록) |

(e05의 `REJECTED` 는 같은 승인 스크립트를 재사용했기 때문이며, 제안 내용 자체가 달라진 것이 비교 포인트입니다.)

## 6. trace JSON (`traces/trace.json`)

항목당: `event_id, scenario, gate{verdict,reason_code,reason}, plan, steps[도구 호출], analysis, deliverables, approval{decision,reason,actions_hash}, executed_actions, outcome, supersedes, personalization_factors`.
게이트 항목에는 `gate.judge{engine, tool_calls[], delegations[], subagent_reports{}, todos[], plan_source, agrees_with_rules, error, guard}` 가 추가로 남습니다(규칙 사전 차단 건에는 없음).
결과 분포(재현 실행): PROCESSED 2 · SILENT 2 · HOLD 1 · REJECTED 1 · CORRECTED 1 (총 7건, 요구한 5종 포함).
실행 로그에는 실시간 시각 대신 이벤트 수신 시각(시뮬레이션)만 쓰므로 **매 실행 결과가 동일**합니다.

## 7. 설계 선택과 한계 (솔직하게)

- **Deep Agents 가 하는 일**: 게이트 판단·계획·위임은 `create_deep_agent` 로 수행합니다. 커스텀 도구는 읽기 전용 7개(`get_event_context`, `list_calendar_day`, `get_calendar_event`, `lookup_decision_history`, `get_preferences`, `estimate_travel`, `rule_assessment`)이고, 서브에이전트는 그중 더 좁은 부분집합(감사관 5개, 비용 분석관 4개)만 가집니다. 메일 발송·캘린더 수정 도구는 주지 않고, 내장 가상 파일시스템의 `write_file`/`edit_file`/`delete` 는 `FilesystemPermission(deny write)` 로 막았으며 서브에이전트도 이를 상속합니다. `execute` 는 샌드박스 백엔드가 없어 동작하지 않습니다(모두 테스트로 확인). 실행은 여전히 `approval → execute` 에서만 일어납니다.
- **침묵 가드**: 사용자를 방해하지 않기로 하는 결정(ACT→HOLD/SILENT)은 오탐 침묵의 위험이 가장 크므로, `evidence-auditor` 에게 실제로 위임(응답까지 수신)한 기록이 없거나, 그 보고가 낮춤을 뒷받침하지 않으면 코드가 낮춤을 무시하고 ACT 경로를 유지합니다. 뒷받침의 기준은 HOLD = 감사관이 근거 부족(`evidence_ok=false`/`missing_info`) 보고, SILENT = 감사관이 이미 반영·처리됨 보고 또는 방해비용 분석관이 영향도 `low` 보고입니다. 존재하지 않는 서브에이전트 이름은 위임으로 세지 않습니다. 단, 보고의 *진위*는 검증하지 못합니다(서브에이전트가 틀린 보고를 하면 통과) — 아래 한계 참고. 이 요구는 `DeepJudge(require_audit_for_silence=False)` 로 끌 수 있습니다(기본 켜짐).
- **기본 재생의 '모델'은 LLM 이 아닙니다**: 키 없이 재현되도록 `offline_model.py` 의 결정론적 정책 모델(판정관 1 + 서브에이전트 2)이 Deep Agents 루프를 구동합니다. `write_todos`·`task` 위임·도구 권한 검사·JSON 판정까지 실제 하네스를 통과하지만, 판정 내용은 규칙 평가를 채택하고 서브에이전트 보고는 trace 설명용이므로 *기본 모드의 판단 결과는 규칙 엔진과 같습니다*. 모델이 독립적으로 판단하는 모드는 `--llm`(실제 LLM)뿐이며, trace 의 `judge_engine`/`gate.judge.engine` 에 어느 쪽인지 기록됩니다.
- **`--llm` 은 실제 키로 실행해 보지 못했습니다.** 가짜 모델/오프라인 모델로 배선(도구 바인딩·호출·응답 파싱·폴백)만 검증했습니다. 실제 모델이 JSON 형식을 어기면 규칙 판정으로 폴백합니다.
- 이 버전(`deepagents 0.7.49`)의 기본 도구에는 `write_todos` 가 없어 `TodoListMiddleware` 를 명시적으로 추가했습니다. todo 가 3~8개가 아니면 JSON plan 으로 폴백합니다.
- **가드는 보고의 '내용'을 보지만 '진위'는 모릅니다**: 서브에이전트(LLM)가 틀린 보고를 하면 그 보고를 근거로 낮춤이 통과할 수 있습니다. 완화책은 낮춤 방향만 열어 두는 비대칭(올리기 금지), 규칙 사전 차단 우선, 모든 위임·보고의 trace 기록이며, 보고 진위 검증은 하지 않았습니다.
- **메일 파싱은 정규식**: 예제 문장 패턴(장소 변경/정정/`10:00 → 14:00`)에 맞춘 규칙 기반입니다. 실서비스에서는 LLM 구조화 출력으로 교체해야 합니다.
- **이동시간은 가상 값** (`travel_times.json`). 실제 소요시간이 아닙니다.
- **승인 가드는 아키텍처 수준의 안전장치**입니다. 같은 프로세스에서 `ApprovalGrant` 를 직접 위조하는 코드까지 막지는 않습니다.
- **외부 연동은 없음**: 메일은 `out/outbox/` 에 저장, 캘린더는 메모리 사본만 수정합니다. Gmail/Google Calendar 어댑터는 `adapters.py` 와 같은 시그니처로 교체하는 확장 지점입니다.
- **개인정보**: 외부로 나가는 초안에는 개인 일정 제목(예: 병원 예약)을 쓰지 않고 '선약'으로만 표기합니다.
- 기준일: 2026-12-11, `langgraph 1.3.2`, `deepagents 0.7.49`, Python 3.13.18 에서 실행·테스트했습니다(pytest 30개 통과). 이전 기준(2026-12-10, deepagents 0.7.48, 16개)에서 구조·가드 테스트를 추가했습니다.

## 8. 참고 문서

- Deep Agents 개요: https://docs.langchain.com/oss/python/deepagents/overview
- `create_deep_agent` 레퍼런스: https://reference.langchain.com/python/deepagents/graph/create_deep_agent
- Deep Agents 커스터마이징(모델 `provider:model` 형식): https://docs.langchain.com/oss/python/deepagents/customization

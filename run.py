#!/usr/bin/env python3
"""Silent Secretary — 이벤트 재생 실행기.

예)
  python run.py                                  # 기본: scripted 승인으로 재현 실행
  python run.py --approvals interactive          # 터미널에서 직접 Approve/Reject
  python run.py --prefs data/preferences_alt.json
  python run.py --compare-prefs data/preferences_alt.json
  python run.py --llm                            # (선택) Deep Agents 로 회신 문장 다듬기, API 키 필요
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from secretary.runner import compare_traces, print_summary, run_replay, save_trace  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", default=ROOT / "data/events.json")
    p.add_argument("--calendar", default=ROOT / "data/calendar.json")
    p.add_argument("--prefs", default=ROOT / "data/preferences.json")
    p.add_argument("--travel", default=ROOT / "data/travel_times.json")
    p.add_argument("--approvals", default="scripted",
                   choices=["scripted", "interactive", "approve-all", "reject-all", "defer-all"])
    p.add_argument("--approvals-file", default=ROOT / "data/approvals_script.json")
    p.add_argument("--out", default=ROOT / "out", help="outbox/·calendar_after.json 저장 위치")
    p.add_argument("--trace", default=ROOT / "traces/trace.json")
    p.add_argument("--compare-prefs", metavar="ALT_PREFS", help="다른 선호 파일로도 재생해 판단 차이를 비교")
    p.add_argument("--llm", action="store_true",
                   help="실제 LLM 사용: Deep Agents 게이트 판단·plan + 회신 초안 다듬기 (.env 키 필요). 없으면 오프라인 정책 모델")
    p.add_argument("--judge", choices=["deep-agent", "rules"], default="deep-agent",
                   help="게이트 판단 엔진. rules = Deep Agents 없이 규칙만(비교·디버그용)")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    refiner_factory, judge_model = None, None
    if a.llm:
        from secretary.llm_layer import make_refiner, require_llm_env
        try:
            judge_model = require_llm_env()  # 키 유무를 실행 전에 확인
        except RuntimeError as exc:
            sys.exit(f"[설정 필요] {exc}")
        refiner_factory = make_refiner

    kw = dict(events_path=a.events, calendar_path=a.calendar, travel_path=a.travel, approval_mode=a.approvals,
              approvals_path=a.approvals_file, refiner_factory=refiner_factory,
              judge_mode=a.judge, judge_model=judge_model)
    trace = run_replay(prefs_path=a.prefs, out_dir=a.out, verbose=not a.quiet, **kw)
    save_trace(trace, a.trace)
    print_summary(trace)
    print(f"trace 저장: {a.trace}  |  outbox/캘린더 결과: {a.out}")

    if a.compare_prefs:
        alt_out = Path(a.out) / "alt"
        alt = run_replay(prefs_path=a.compare_prefs, out_dir=alt_out, verbose=False, tag="alt-", **kw)
        alt_trace = Path(a.trace).with_name("trace_alt.json")
        save_trace(alt, alt_trace)
        print("\n■ 선호 파일 비교 (같은 이벤트·같은 승인 스크립트)\n")
        print(compare_traces(trace, alt))
        print(f"\n비교용 trace: {alt_trace}")


if __name__ == "__main__":
    main()

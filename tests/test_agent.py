"""pytest -q  — 심사 항목별 자동 검증(재현성·침묵 게이트·승인 가드·개인화·trace)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secretary.adapters import ApprovalGrant, ApprovalRequired, CalendarStore, Outbox  # noqa: E402
from secretary.runner import load_json, run_replay  # noqa: E402

D = ROOT / "data"


def replay(tmp_path, prefs="preferences.json", mode="scripted"):
    return run_replay(D / "events.json", D / "calendar.json", D / prefs, D / "travel_times.json",
                      approval_mode=mode, approvals_path=D / "approvals_script.json",
                      out_dir=tmp_path, verbose=False, tag=f"{prefs}-{mode}-")


def outcomes(trace):
    return {e["event_id"]: e["outcome"] for e in trace["entries"]}


def test_five_outcome_types_and_trace_size(tmp_path):
    t = replay(tmp_path)
    assert outcomes(t) == {"e01": "PROCESSED", "e02": "SILENT", "e03": "SILENT", "e04": "HOLD",
                           "e05": "REJECTED", "e06": "CORRECTED", "e07": "PROCESSED"}
    assert {"PROCESSED", "SILENT", "HOLD", "REJECTED", "CORRECTED"} <= set(t["outcome_counts"])
    assert len(t["entries"]) >= 5


def test_silent_gate_reasons(tmp_path):
    e = {x["event_id"]: x for x in replay(tmp_path)["entries"]}
    assert e["e02"]["gate"]["reason_code"] == "promo"
    assert e["e03"]["gate"]["reason_code"] == "already_applied"
    assert e["e04"]["gate"]["reason_code"] == "info_insufficient"
    # 침묵/보류는 승인 요청도, 실행도 없어야 한다
    for i in ("e02", "e03", "e04"):
        assert e[i]["approval"]["requested"] is False and e[i]["executed_actions"] == []


def test_deliverables_ready_to_use(tmp_path):
    e = {x["event_id"]: x for x in replay(tmp_path)["entries"]}
    d = e["e01"]["deliverables"]
    assert d["draft"]["to"] == "park.lead@example.com" and "원래 시간 유지" in d["draft"]["body"]
    assert "치과" not in d["draft"]["body"]  # 개인 일정 제목은 외부 초안에 노출 금지
    assert d["alt_schedule_md"].startswith("| 구분")
    assert e["e07"]["analysis"]["blocks"]


def test_rejection_has_no_side_effects(tmp_path):
    t = replay(tmp_path)
    e05 = next(x for x in t["entries"] if x["event_id"] == "e05")
    assert e05["outcome"] == "REJECTED" and e05["executed_actions"] == []
    assert not list(Path(tmp_path, "outbox").glob("e05_*"))
    after = {c["id"]: c for c in load_json(Path(tmp_path, "calendar_after.json"))}
    assert after["c4"]["location"] == "분당 북카페"  # e06(정정)만 반영, e05(일산)는 반영 안 됨


def test_correction_supersedes_previous(tmp_path):
    e06 = next(x for x in replay(tmp_path)["entries"] if x["event_id"] == "e06")
    assert e06["outcome"] == "CORRECTED" and e06["supersedes"] == "e05"


def test_reject_all_changes_nothing(tmp_path):
    t = replay(tmp_path, mode="reject-all")
    assert all(not e["executed_actions"] for e in t["entries"])
    assert load_json(Path(tmp_path, "calendar_after.json")) == load_json(D / "calendar.json")
    assert not list(Path(tmp_path, "outbox").glob("*")) if Path(tmp_path, "outbox").exists() else True


def test_guard_blocks_external_actions_without_approval(tmp_path):
    cal, box = CalendarStore(load_json(D / "calendar.json")), Outbox(tmp_path / "ob")
    act = {"type": "update_event", "event_id": "c1", "changes": {"location": "X"}}
    with pytest.raises(ApprovalRequired):
        cal.update_event(act)  # grant 없음
    rejected = ApprovalGrant.issue("e", "reject", [act])
    with pytest.raises(ApprovalRequired):
        cal.update_event(act, rejected)
    other = ApprovalGrant.issue("e", "approve", [{"type": "update_event", "event_id": "c1", "changes": {"location": "Y"}}])
    with pytest.raises(ApprovalRequired):  # 승인된 내용과 다른 행동은 불가
        cal.update_event(act, other)
    mail = {"type": "send_email", "to": "a@b.c", "subject": "s", "body": "b"}
    with pytest.raises(ApprovalRequired):
        box.send_email(mail)


def test_personalization_changes_decisions(tmp_path):
    a, b = replay(tmp_path / "a"), replay(tmp_path / "b", prefs="preferences_alt.json")
    ea = {x["event_id"]: x for x in a["entries"]}
    eb = {x["event_id"]: x for x in b["entries"]}
    assert ea["e05"]["analysis"]["needs_alternatives"] is True
    assert eb["e05"]["analysis"]["needs_alternatives"] is False
    assert ea["e07"]["analysis"]["blocks"] != eb["e07"]["analysis"]["blocks"]
    assert [s["detail"] for s in ea["e01"]["steps"] if s["tool"] == "find_alternatives"] != \
           [s["detail"] for s in eb["e01"]["steps"] if s["tool"] == "find_alternatives"]


def test_no_hardcoded_secrets():
    pat = re.compile(r"(sk-[A-Za-z0-9]{16,}|api[_-]?key\s*=\s*['\"][^'\"]+['\"])", re.I)
    for f in list((ROOT / "secretary").glob("*.py")) + [ROOT / "run.py"]:
        assert not pat.search(f.read_text(encoding="utf-8")), f
    assert (ROOT / ".env.example").exists()


def test_email_time_shift_parser():
    from secretary.extract import extract
    cal = load_json(D / "calendar.json")
    prefs = load_json(D / "preferences.json")
    ev = {"id": "x", "type": "email", "from": "a@b.c", "subject": "[변경] 팀 주간회의 시간 변경",
          "body": "12월 14일 팀 주간회의가 10:00 → 14:00 로 변경됩니다."}
    ex = extract(ev, cal, prefs)
    assert ex["new_start"] == "2026-12-14T14:00" and ex["new_end"] == "2026-12-14T15:00"

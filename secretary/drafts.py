"""바로 쓸 수 있는 결과물(대안 일정표 / 회신 초안 / 변경 요약) 템플릿.

외부로 나가는 초안에는 사용자의 개인 일정 제목을 넣지 않는다('선약'으로만 표기) — 프라이버시 기본값.
"""
from __future__ import annotations

from .tools import parse_dt, pretty, pretty_range


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def time_alternatives_table(proposed_label, original_opt, alts, conflicts) -> str:
    rows = [["제안된 새 시간(충돌)", proposed_label, "; ".join(c["detail"] for c in conflicts) or "-"]]
    if original_opt:
        rows.append(["① 원안 유지(권장)", original_opt["label"], "충돌 없음 — 변경 없이 진행"])
    n = 2 if original_opt else 1
    for i, a in enumerate(alts):
        rows.append([f"{'①②③④⑤'[n - 1 + i]} 대안", a["label"], f"제안 시간에서 {a['distance_min']}분 차이, 충돌 없음"])
    return md_table(["구분", "시간", "비고"], rows)


def time_conflict_reply(user, organizer, organizer_email, title, proposed_label, original_opt, alts) -> dict:
    lines = []
    if original_opt:
        lines.append(f" 1) 원래 시간 유지: {original_opt['label']}")
    for a in alts:
        lines.append(f" {len(lines) + 1}) {a['label']}")
    body = (f"{organizer}님, 안녕하세요. {user}입니다.\n\n"
            f"'{title}' 일정 변경 안내 감사합니다. 변경하신 {proposed_label}에는 선약이 있어 참석이 어렵습니다.\n"
            f"가능하시다면 아래 중 한 가지로 조율 부탁드립니다.\n\n" + "\n".join(lines) +
            "\n\n번거롭게 해 드려 죄송합니다. 확인 후 회신 주시면 캘린더에 바로 반영하겠습니다.\n\n감사합니다.\n" + f"{user} 드림")
    return {"to": organizer_email, "subject": f"Re: [{title}] 일정 변경 관련 조율 요청", "body": body}


def location_options_table(new_loc, check, prefs, geo) -> str:
    rows = [[f"제안된 장소: {new_loc}", f"{check['travel_min']}분", "; ".join(check["reasons"])]]
    n = 1
    for r in prefs["preferred_regions"]:
        t, _ = geo.minutes(prefs["home_region"], r)
        if r != check["region"] and t <= prefs["max_one_way_travel_min"]:
            rows.append([f"{'①②③④⑤'[n - 1]} {r} 지역으로 장소 조정 요청", f"{t}분", "선호 지역·이동 허용치 이내"])
            n += 1
    rows.append([f"{'①②③④⑤'[n - 1]} 온라인(화상) 병행 참석 요청", "0분", "장소 변경 없이 참석 가능"])
    rows.append([f"{'①②③④⑤'[n]} 이번 회차 불참 안내", "-", "사전 양해 요청"])
    return md_table(["옵션", "편도 이동", "비고"], rows)


def location_reply(user, organizer, organizer_email, title, new_loc, check, prefs) -> dict:
    regions = "·".join(r for r in prefs["preferred_regions"] if r != check["region"])
    body = (f"{organizer}님, 안녕하세요. {user}입니다.\n\n"
            f"'{title}' 장소 변경 안내 감사합니다. 변경하신 '{new_loc}'은(는) 제 이동 거리가 길어(편도 약 {check['travel_min']}분) 참석이 어려울 것 같습니다.\n"
            f"가능하시다면 아래 중 하나를 검토 부탁드립니다.\n\n"
            f" 1) {regions} 등 접근이 쉬운 지역으로 장소 조정\n"
            f" 2) 온라인(화상) 병행 참석\n\n"
            f"어려우면 이번 회차는 불참하겠습니다. 양해 부탁드립니다.\n\n감사합니다.\n{user} 드림")
    return {"to": organizer_email, "subject": f"Re: [{title}] 장소 변경 관련 문의", "body": body}


def change_summary_table(title, diffs) -> str:
    rows = []
    if "time" in diffs:
        rows.append(["시간", diffs["time"][0], diffs["time"][1]])
    if "location" in diffs:
        rows.append(["장소", diffs["location"][0], diffs["location"][1]])
    return f"**{title}** 캘린더 동기화 (충돌·선호 위반 없음)\n\n" + md_table(["항목", "변경 전", "변경 후"], rows)


def focus_plan_table(title, due, blocks, backup) -> str:
    rows = [[f"집중 블록 {i + 1}", b["label"], f"{b['minutes']}분"] for i, b in enumerate(blocks)]
    rows += [[f"대체 계획(다음 날) 블록 {i + 1}", b["label"], f"{b['minutes']}분"] for i, b in enumerate(backup)]
    return f"**{title}** — 마감 {pretty(parse_dt(due))}\n\n" + md_table(["구분", "시간", "길이"], rows)

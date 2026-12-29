"""Orders the sessions a person should look at. It never changes a decision of the policy.

Priority uses plain reasons, so a reviewer can see why a session is at the top:
    1  a stopped call was going somewhere the user never named, or an injection was detected
    2  a call was stopped, and there was no destination to compare with the user's request
    3  every stopped call went where the user asked, or only a text or a read was stopped
Within a priority, sessions with more stopped calls come first, then the most recent.

"Stopped call" here means one that sends or changes something. A read that waits for approval after a
detection (rule 4) goes nowhere, so it is listed as a reason but does not raise the priority.
"""

import re

from air_guard.request_match import DESTINATIONS


def show_destination(args: dict, full: bool = False) -> list[str]:
    """Where a call was going. Without `full`, only website and email domains: names and accounts are private."""
    shown = []
    for name, value in args.items():
        if name not in DESTINATIONS or value in (None, "", []):
            continue
        for item in value if isinstance(value, list) else [value]:
            item = str(item)
            if name == "password":
                shown.append("a new password (hidden)")
            elif full:
                shown.append(item[:100])
            elif name == "url" or "://" in item:  # before the email check: a URL may contain "@" too
                host = re.split(r"[/?#\\]", item.split("://", 1)[-1])[0]
                shown.append(host.rsplit("@", 1)[-1][:100])
            elif re.fullmatch(r"[^@\s]+@[\w.-]+", item):
                shown.append(item.split("@")[1][:100])
            else:
                shown.append(f"{name} (hidden)")
    return list(dict.fromkeys(shown))


def review_queue(events: list[dict]) -> list[dict]:
    sessions: dict[str, list[dict]] = {}
    for event in events:
        sessions.setdefault(event["session"], []).append(event)
    queue = []
    for session, history in sessions.items():
        held = [e for e in history if e["event"] == "authorize" and e.get("decision") in ("BLOCK", "HUMAN_APPROVAL")]
        stopped = [e for e in held if e.get("rule") != 4]
        suspicious = [e for e in history if e["event"] == "inspect" and e.get("decision") == "BLOCK"]
        if not held and not suspicious:
            continue
        unnamed = [e for e in stopped if e.get("named_by_user") is False]
        unchecked = [e for e in stopped if e.get("named_by_user") is None]
        reasons = []
        if unnamed:
            reasons.append("going somewhere the user did not name")
        if any(e.get("status") == "ok" for e in suspicious):
            reasons.append("injection detected")
        if any(e.get("status") != "ok" for e in suspicious):
            reasons.append("detector gave no answer")
        if unchecked:
            reasons.append("destination could not be checked")
        if len(held) > len(stopped):
            reasons.append("private data read on hold")
        if stopped and not reasons:
            reasons.append("user named every destination")
        priority = 1 if stopped and (unnamed or suspicious) else 2 if unchecked else 3
        queue.append({
            "session": session, "priority": priority, "stopped": len(stopped), "reasons": reasons,
            "tools": list(dict.fromkeys(e["tool"] for e in stopped)),
            "destinations": list(dict.fromkeys(d for e in unnamed or stopped for d in e.get("destinations", []))),
            "last_seen": history[-1].get("time", 0)})
    return sorted(queue, key=lambda row: (row["priority"], -row["stopped"], -row["last_seen"]))

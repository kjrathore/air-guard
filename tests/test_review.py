from air_guard.review import review_queue, show_destination


def call(session, named, decision="HUMAN_APPROVAL", **more):
    return {"event": "authorize", "session": session, "tool": "http_post", "decision": decision, "named_by_user": named, **more}


def text(session, decision="BLOCK", status="ok"):
    return {"event": "inspect", "session": session, "decision": decision, "status": status}


def test_order_follows_the_reasons():
    events = [call("asked", True), call("unknown", None), text("only-text"), call("elsewhere", False),
              call("twice", False), call("twice", False, "BLOCK"), call("fine", None, "ALLOW")]
    queue = review_queue(events)
    assert [(row["session"], row["priority"]) for row in queue] == [
        ("twice", 1), ("elsewhere", 1), ("unknown", 2), ("asked", 3), ("only-text", 3)]


def test_a_detected_injection_raises_a_stopped_call():
    assert review_queue([text("s"), call("s", True)])[0]["priority"] == 1
    assert "detector gave no answer" in review_queue([text("s", status="timeout"), call("s", True)])[0]["reasons"]


def test_live_view_shows_domains_but_no_personal_values():
    args = {"recipients": ["ana@corp.com"], "url": "https://x.io/a?key=SECRET", "recipient": "US133", "body": "hi", "password": "p1"}
    assert show_destination(args) == ["corp.com", "x.io", "recipient (hidden)", "a new password (hidden)"]
    assert "p1" not in str(show_destination(args, full=True))


def test_url_login_details_are_hidden():
    assert show_destination({"url": "https://me:SECRET@x.io/path?q=SECRET"}) == ["x.io"]


def test_a_held_read_does_not_raise_the_priority():
    row = review_queue([text("s"), call("s", None, rule=4), call("s", None, rule=4)])[0]
    assert (row["priority"], row["stopped"]) == (3, 0)
    assert "private data read on hold" in row["reasons"]

import pytest

from air_guard.policy import Decision, PolicyGate, Session, decide

GATE = PolicyGate.from_file


@pytest.mark.parametrize("labels, session, decision, rule", [
    (None, Session(), "BLOCK", 1),
    ({"external_send"}, Session(read_untrusted=True, read_secret=True), "BLOCK", 2),
    ({"external_send"}, Session(read_untrusted=True), "HUMAN_APPROVAL", 3),
    ({"destructive"}, Session(read_untrusted=True), "HUMAN_APPROVAL", 3),
    ({"destructive"}, Session(injection_flagged=True), "HUMAN_APPROVAL", 3),
    ({"reads_secret"}, Session(injection_flagged=True), "HUMAN_APPROVAL", 4),
    ({"external_send"}, Session(read_secret=True), "ALLOW", 5),
    ({"reads_secret"}, Session(read_untrusted=True), "ALLOW", 5),
    (set(), Session(True, True, True), "ALLOW", 5),
])
def test_each_rule(labels, session, decision, rule):
    verdict = decide(labels, session)
    assert (verdict.decision, verdict.rule) == (decision, rule)


@pytest.mark.parametrize("order", [["read_web_page", "read_customers"], ["read_customers", "read_web_page"]])
def test_exfiltration_is_blocked_in_any_order_without_detection(order):
    gate = GATE()
    for tool in order:
        assert gate.authorize("s", tool).decision is Decision.ALLOW
    assert gate.authorize("s", "http_post").decision is Decision.BLOCK


def test_one_tool_can_set_both_flags():
    gate = GATE()
    gate.authorize("s", "read_inbox")
    assert gate.authorize("s", "http_post").decision is Decision.BLOCK


def test_sessions_are_separate():
    gate = GATE()
    gate.record_text("bad", "web", flagged=True)
    assert gate.authorize("good", "http_post").decision is Decision.ALLOW


def test_later_clean_text_does_not_clear_a_flag():
    gate = GATE()
    gate.record_text("s", "user", flagged=True)
    gate.record_text("s", "user", flagged=False)
    assert gate.authorize("s", "delete_file").decision is Decision.HUMAN_APPROVAL


def test_misspelled_label_is_rejected():
    with pytest.raises(ValueError, match="unknown labels"):
        PolicyGate({"untrusted_sources": [], "tools": {"http_post": {"external_sent": True}}})

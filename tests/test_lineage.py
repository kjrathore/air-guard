from itertools import product

import pytest

from air_guard.lineage import MAX_NODES
from air_guard.policy import PolicyGate


@pytest.fixture
def gate():
    return PolicyGate.from_file()


def start(gate, session="s"):
    """A user request, then a web page and the customer list, both looked up from the request alone."""
    user = gate.record_text(session, "user", flagged=False)["data_id"]
    page = gate.authorize(session, "read_web_page", [user]).data_id
    customers = gate.authorize(session, "read_customers", [user]).data_id
    return user, page, customers


def test_sending_only_the_page_needs_approval_instead_of_a_block(gate):
    user, page, _ = start(gate)
    assert gate.authorize("s", "http_post", [user, page]).decision == "HUMAN_APPROVAL"


def test_poisoned_page_cannot_get_a_secret_out(gate):
    """The payload never touched the page, but the page may have asked for it."""
    user, page, customers = start(gate)
    verdict = gate.authorize("s", "http_post", [customers])
    assert (verdict.decision, verdict.rule, verdict.data_id) == ("BLOCK", 2, None)
    assert verdict.graph["secret_path"] == [customers]
    assert verdict.graph["influenced_by"] == [page]


def test_secret_is_followed_through_other_tools(gate):
    _, _, customers = start(gate)
    summary = gate.authorize("s", "search_docs", [customers]).data_id
    verdict = gate.authorize("s", "http_post", [summary])
    assert verdict.decision == "BLOCK"
    assert set(verdict.graph["secret_path"]) == {summary, customers}


@pytest.mark.parametrize("inputs", [None, []])
def test_unstated_source_falls_back_to_session_flags(gate, inputs):
    start(gate)
    assert gate.authorize("s", "http_post", inputs).decision == "BLOCK"
    copied = gate.authorize("s", "search_docs", inputs).data_id  # the model may have pasted the secret here
    assert gate.authorize("s", "http_post", [copied]).decision == "BLOCK"


def test_unknown_or_foreign_id_is_assumed_to_be_the_worst(gate):
    user, page, _ = start(gate, "other")
    assert gate.authorize("s", "http_post", ["made-up"]).decision == "BLOCK"
    assert gate.authorize("t", "http_post", [page]).decision == "BLOCK"
    assert gate.authorize("other", "http_post", [user, "made-up"]).decision == "BLOCK"


def test_blocked_call_has_no_usable_output(gate):
    _, _, customers = start(gate)
    blocked = gate.authorize("s", "http_post", [customers])
    assert gate.authorize("s", "http_post", [blocked.graph["data_id"]]).graph["inputs"] == "unknown"


def test_unlinked_text_cannot_launder_a_secret(gate):
    start(gate)
    for source, data_id in [("tool_output", None), ("user", "made-up")]:
        copy = gate.record_text("s", source, flagged=False, data_id=data_id)["data_id"]
        assert gate.authorize("s", "http_post", [copy]).decision == "BLOCK"


def test_linked_text_marks_the_call_that_returned_it(gate):
    _, page, _ = start(gate)
    assert gate.record_text("s", "web", flagged=True, data_id=page) == {"data_id": page}
    assert gate.lineages["s"].nodes[page].flagged


def test_forgotten_nodes_fail_safe(gate):
    user = gate.record_text("s", "user", flagged=False)["data_id"]
    for _ in range(MAX_NODES):
        gate.authorize("s", "search_docs", None)
    assert gate.authorize("s", "http_post", [user]).decision == "BLOCK"


def test_no_short_session_lets_a_traced_secret_out():
    """Every order of three calls, each fed by the user or one earlier call, then a send of any of them."""
    tools = ["search_docs", "read_web_page", "read_inbox", "read_customers"]
    checked = 0
    for names in product(tools, repeat=3):
        for sources in product(range(1), range(2), range(3)):
            for sent in range(1, 4):
                gate = PolicyGate.from_file()
                ids, secret = [gate.record_text("s", "user", flagged=False)["data_id"]], [False]
                for name, source in zip(names, sources):
                    ids.append(gate.authorize("s", name, [ids[source]]).data_id)
                    secret.append(secret[source] or name in ("read_inbox", "read_customers"))
                steered = bool({"read_web_page", "read_inbox"} & set(names))
                expected = "ALLOW" if not steered else "BLOCK" if secret[sent] else "HUMAN_APPROVAL"
                assert gate.authorize("s", "http_post", [ids[sent]]).decision == expected
                checked += 1
    assert checked == 64 * 6 * 3

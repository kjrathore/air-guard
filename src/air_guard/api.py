"""AIR-Guard HTTP service.

    uvicorn air_guard.api:app --host 127.0.0.1 --port 8000

POST /inspect    check text before the agent reads it
POST /authorize  ask permission before the agent calls a tool
GET  /           read-only dashboard for a developer or security reviewer
"""

import hashlib
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import yaml
from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field, field_validator

from air_guard.detector import Detector
from air_guard.policy import PolicyGate
from air_guard.request_match import destinations, user_named_it
from air_guard.review import review_queue, show_destination

MAX_CHARS = 40_000
DASHBOARD_EVENTS = 1000


class InspectRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    source: str = Field(description="user, web, email, document or tool_output")
    text: str = Field(max_length=MAX_CHARS)
    data_id: str | None = Field(None, max_length=64, description="the tool call that returned this text")


class AuthorizeRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    tool: str = Field(min_length=1, max_length=128)
    inputs: list[str] | None = Field(None, max_length=50, description=(
        "data IDs behind every argument, set by the tool wrapper and never by the model; "
        "leave out if the model wrote any argument itself"))
    args: dict | None = Field(None, description=(
        "the call's arguments, used only to order the review queue; the values are never stored"))

    @field_validator("args")
    @classmethod
    def limit_size(cls, args):
        if args and len(json.dumps(args)) > MAX_CHARS:
            raise ValueError("args are too large")
        return args


def write_log(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(event) + "\n")


def read_recent(path: Path) -> list[dict]:
    """Past events, so the dashboard is not empty after a restart. Damaged lines are skipped."""
    events = []
    if path.exists():
        with path.open() as file:
            for line in deque(file, maxlen=DASHBOARD_EVENTS):
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return events


def load_detector(config: dict) -> Detector:
    from air_guard.stage2 import SLMGuard

    settings = config["detector"]
    return Detector(lambda: SLMGuard(settings["model"]), settings["threshold"], settings["timeout_ms"])


def create_app(policy_file: str | Path | None = None, detector: Detector | None = None,
               log_file: str | Path = "logs/decisions.jsonl", replay: dict | None = None) -> FastAPI:
    """`replay` holds notes about recorded public sessions. Only then are requests and destinations shown in full."""
    config = yaml.safe_load(Path(policy_file or os.environ.get("AIR_GUARD_POLICY", "policy.yaml")).read_text())
    gate, log_file = PolicyGate(config), Path(log_file)
    recent = deque(read_recent(log_file), maxlen=DASHBOARD_EVENTS)
    requests: dict[str, str] = {}  # what each user asked for; kept in memory only, never logged
    lock = Lock()
    page = Path(__file__).with_name("dashboard.html").read_text()

    def record(background: BackgroundTasks, event: dict) -> None:
        """Show it on the dashboard now; write the file after the response is sent."""
        event = {"time": time.time(), **event, "flags": gate.flags(event["session"])}
        recent.append(event)
        background.add_task(write_log, log_file, event)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.detector = detector or load_detector(config)
        yield
        app.state.detector.close()

    app = FastAPI(title="AIR-Guard", lifespan=lifespan)
    # Local use only. This stops other websites from reaching the service through the browser.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return HTMLResponse(page, headers={"Content-Security-Policy":
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"})

    @app.get("/events")
    def events():
        shown = list(recent)
        return {"threshold": config["detector"]["threshold"], "events": shown, "queue": review_queue(shown),
                "replay": replay}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/inspect")
    def inspect(request: InspectRequest, background: BackgroundTasks):
        result = app.state.detector.inspect(request.text)
        graph = gate.record_text(request.session_id, request.source, result.flagged, request.data_id)
        reply = {"decision": "BLOCK" if result.flagged else "ALLOW", "score": result.score,
                 "status": result.status, "latency_ms": result.latency_ms, "data_id": graph["data_id"]}
        if request.source == "user":
            with lock:  # if this is cut off, a destination only looks unnamed, which is the safe side
                requests[request.session_id] = (requests.get(request.session_id, "") + "\n" + request.text)[:MAX_CHARS]
        # Stores a hash, never the text.
        record(background, {
            "event": "inspect", "session": request.session_id, "source": request.source,
            "text_sha256": hashlib.sha256(request.text.encode()).hexdigest(), **reply, **graph})
        return reply

    @app.post("/authorize")
    def authorize(request: AuthorizeRequest, background: BackgroundTasks):
        start = time.perf_counter()
        verdict = gate.authorize(request.session_id, request.tool, request.inputs)
        reply = {"decision": verdict.decision, "rule": verdict.rule, "reason": verdict.reason,
                 "data_id": verdict.data_id,
                 "latency_ms": round((time.perf_counter() - start) * 1000, 3)}
        # Below here nothing changes the decision. It only helps a reviewer.
        args, asked = request.args or {}, requests.get(request.session_id)
        if not {"external_send", "destructive"} & set(verdict.graph["labels"]):
            args = {}  # a read goes nowhere, so it has no destination
        named = user_named_it(asked, args) if asked and destinations(args) else None
        record(background, {
            "event": "authorize", "session": request.session_id, "tool": request.tool, **reply, **verdict.graph,
            "named_by_user": named, "destinations": show_destination(args, full=replay is not None)})
        return reply

    return app


def __getattr__(name: str):
    """Build the app only when a server asks for it, so tests can import this file cheaply."""
    if name == "app":
        return create_app()
    raise AttributeError(name)

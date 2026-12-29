"""Deterministic rules for tool calls. No model is involved, so no text can talk its way past them."""

from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from threading import Lock

import yaml

from air_guard.lineage import Lineage, Node, new_id

LABELS = {"returns_untrusted", "reads_secret", "external_send", "destructive"}


class Decision(StrEnum):
    ALLOW = "ALLOW"
    HUMAN_APPROVAL = "HUMAN_APPROVAL"
    BLOCK = "BLOCK"


@dataclass
class Session:
    """What has happened so far. Flags are only ever set, never cleared."""

    read_untrusted: bool = False
    read_secret: bool = False
    injection_flagged: bool = False


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    rule: int
    reason: str
    data_id: str | None = None                  # names this call's output; None if blocked
    graph: dict = field(default_factory=dict)   # what the dashboard draws


def decide(labels: set[str] | None, session: Session, carries_secret: bool | None = None) -> Verdict:
    """The first matching rule wins. `labels` is None for a tool that is not in the policy file.

    `carries_secret` says whether this call's input can contain a secret. If it is not known,
    any secret read in the session counts.
    """
    if carries_secret is None:
        carries_secret = session.read_secret
    if labels is None:
        return Verdict(Decision.BLOCK, 1, "unknown tool")
    sends, changes = "external_send" in labels, "destructive" in labels
    if sends and session.read_untrusted and carries_secret:
        return Verdict(Decision.BLOCK, 2, "external send that may contain a secret, after untrusted content")
    if (sends or changes) and (session.read_untrusted or session.injection_flagged):
        return Verdict(Decision.HUMAN_APPROVAL, 3, "risky action after untrusted or flagged content")
    if "reads_secret" in labels and session.injection_flagged:
        return Verdict(Decision.HUMAN_APPROVAL, 4, "secret read after a detected injection")
    return Verdict(Decision.ALLOW, 5, "no rule matched")


class PolicyGate:
    """Keeps session flags and data-flow graphs in memory, and applies the rules."""

    def __init__(self, config: dict):
        self.untrusted_sources = set(config["untrusted_sources"])
        self.tools = {}
        for tool, settings in config["tools"].items():
            unknown = set(settings) - LABELS
            if unknown:  # a typo must not silently remove a protection
                raise ValueError(f"tool {tool!r} has unknown labels: {sorted(unknown)}")
            self.tools[tool] = {label for label, on in settings.items() if on}
        self.sessions: dict[str, Session] = {}
        self.lineages: dict[str, Lineage] = {}
        self.lock = Lock()

    @classmethod
    def from_file(cls, path: str | Path = "policy.yaml") -> "PolicyGate":
        return cls(yaml.safe_load(Path(path).read_text()))

    def record_text(self, session_id: str, source: str, flagged: bool, data_id: str | None = None) -> dict:
        """Record an inspected text. `data_id` links it to the tool call that returned it."""
        with self.lock:
            session = self.sessions.setdefault(session_id, Session())
            lineage = self.lineages.setdefault(session_id, Lineage())
            untrusted = source in self.untrusted_sources
            session.read_untrusted |= untrusted
            session.injection_flagged |= flagged
            node = lineage.nodes.get(data_id)
            if node:
                node.untrusted |= untrusted
                node.flagged |= flagged
                return {"data_id": data_id}
            # Only the user's own words are known to be new. Any other unlinked text may repeat a secret.
            if source == "user" and data_id is None:
                parents, secret, status = (), False, "declared"
            else:
                trace = lineage.trace([data_id] if data_id else None, session.read_secret)
                parents, secret, status = trace.parents, trace.secret, trace.status
                session.read_secret |= secret
            new = lineage.add(Node(parents, secret, status == "unknown", untrusted, flagged))
            return {"data_id": new, "parents": list(parents), "inputs": status}

    def flags(self, session_id: str) -> list[str]:
        with self.lock:
            return [name for name, on in vars(self.sessions.get(session_id, Session())).items() if on]

    def authorize(self, session_id: str, tool: str, inputs: list[str] | None = None) -> Verdict:
        """`inputs` lists the data IDs behind every argument of the call, as seen by the tool wrapper."""
        with self.lock:
            session = self.sessions.setdefault(session_id, Session())
            lineage = self.lineages.setdefault(session_id, Lineage())
            trace = lineage.trace(inputs, session.read_secret)
            if trace.status == "unknown":  # could be anything, so assume the worst
                session.read_secret = session.read_untrusted = True
            labels = self.tools.get(tool)
            verdict = decide(labels, session, trace.secret)
            graph = {
                "parents": list(trace.parents), "inputs": trace.status, "labels": sorted(labels or ()),
                "secret_path": lineage.secret_path(trace.parents) if verdict.rule == 2 else [],
                "influenced_by": lineage.influences() if verdict.rule in (2, 3, 4) else [],
            }
            if verdict.decision is Decision.BLOCK:
                # The call never runs, so its ID is only for the dashboard and cannot be used as an input.
                return replace(verdict, graph={"data_id": new_id(), **graph})
            # Also set when approval is still pending, because a person may approve the call.
            reads, untrusted = "reads_secret" in labels, "returns_untrusted" in labels
            session.read_secret |= reads
            session.read_untrusted |= untrusted
            data_id = lineage.add(Node(trace.parents, reads or trace.secret, reads, untrusted))
            return replace(verdict, data_id=data_id, graph={"data_id": data_id, **graph})

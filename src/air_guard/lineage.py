"""Data-flow graph for one session: which earlier data went into each tool call.

Nodes are pieces of data (a tool's output or an inspected text). Edges point from a piece of data
to the calls that used it. The graph answers one question: can this call's input contain a secret?

It does not decide whether a session is under attacker influence. A poisoned page can steer the
agent without its text appearing in the call, so that stays a session-wide flag in policy.py.

Input IDs must come from the tool wrapper, never from the model, which could be talked into lying.
"""

import secrets
from dataclasses import dataclass

MAX_NODES = 1000  # per session; a forgotten node is treated like an unknown one, so this fails safe
MAX_LINKS = 20    # origins linked to a call with no stated inputs; only the drawing uses these links


@dataclass
class Node:
    parents: tuple[str, ...] = ()
    secret: bool = False       # this data may contain a secret, its own or an inherited one
    origin: bool = False       # a secret entered the session here
    untrusted: bool = False    # untrusted text entered the session here
    flagged: bool = False      # the detector flagged this text


@dataclass(frozen=True)
class Trace:
    """What is known about a call's input."""

    parents: tuple[str, ...]
    secret: bool
    status: str  # "declared", "assumed" (nothing stated) or "unknown" (an ID we cannot trace)


class Lineage:
    def __init__(self):
        self.nodes: dict[str, Node] = {}

    def trace(self, inputs: list[str] | None, session_has_secret: bool) -> Trace:
        """Without stated inputs, assume the data may contain anything the session has read."""
        if not inputs:
            origins = tuple(i for i, n in self.nodes.items() if n.origin or n.untrusted)[-MAX_LINKS:]
            return Trace(origins, session_has_secret, "assumed")
        known = tuple(dict.fromkeys(i for i in inputs if i in self.nodes))
        if len(known) < len(set(inputs)):
            return Trace(known, True, "unknown")
        return Trace(known, any(self.nodes[i].secret for i in known), "declared")

    def add(self, node: Node) -> str:
        data_id = new_id()
        self.nodes[data_id] = node
        if len(self.nodes) > MAX_NODES:
            del self.nodes[next(iter(self.nodes))]
        return data_id

    def secret_path(self, parents: tuple[str, ...]) -> list[str]:
        """Every earlier node through which a secret can have reached these parents."""
        found, queue = {}, list(parents)
        while queue:
            data_id = queue.pop()
            node = self.nodes.get(data_id)
            if node and node.secret and data_id not in found:
                found[data_id] = True
                queue.extend(node.parents)
        return list(found)

    def influences(self) -> list[str]:
        """Recent data that may have steered the agent, for the dashboard."""
        return [i for i, n in self.nodes.items() if n.untrusted or n.flagged][-MAX_LINKS:]


def new_id() -> str:
    """Random, so an ID from another session or an earlier run never matches by accident."""
    return secrets.token_hex(6)

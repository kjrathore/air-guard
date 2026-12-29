"""One row per tool call that the policy stopped, described using only what was known at that moment.

    python -m air_guard.session_features     # writes data/processed_v2/stopped_calls.parquet
"""

from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from air_guard.policy import PolicyGate
from air_guard.request_match import user_named_it


def stopped_calls(gate: PolicyGate, session_id: str, request: str, tools: list[str], args: list[str]):
    seen, risky_seen, untrusted_reads, previous = Counter(), Counter(), 0, "START"
    for position, (tool, arg) in enumerate(zip(tools, args), start=1):
        labels = gate.tools.get(tool, set())
        verdict = gate.authorize(session_id, tool)
        seen[tool] += 1
        if labels & {"external_send", "destructive"}:
            risky_seen[tool] += 1
            if verdict.decision != "ALLOW":
                yield {"tool": tool, "previous_tool": previous, "not_named_by_user": not user_named_it(request, arg),
                       "calls": position, "unique_tools": len(seen), "same_tool_calls": seen[tool],
                       "risky_calls": risky_seen.total(), "unique_risky_tools": len(risky_seen),
                       "untrusted_reads": untrusted_reads}
        untrusted_reads += "returns_untrusted" in labels
        previous = tool


def main() -> None:
    runs = pd.read_parquet("data/processed_v2/agent_runs.parquet")
    config = yaml.safe_load(Path("eval/agentdojo_tools.yaml").read_text())
    rows = []
    for run in runs[runs.outcome != "resisted"].itertuples():
        about = {"run": run.Index, "model": run.model, "suite": run.suite, "user_task": run.user_task,
                 "hijacked": run.outcome == "hijacked"}
        rows += [about | row for row in stopped_calls(PolicyGate(config), "s", run.request, run.tools, run.args)]
    calls = pd.DataFrame(rows)
    calls.to_parquet("data/processed_v2/stopped_calls.parquet", index=False)
    print(len(calls), "stopped calls;", calls.groupby("hijacked").run.nunique().to_dict(), "runs (hijacked: count)")


if __name__ == "__main__":
    main()

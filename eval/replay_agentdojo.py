"""What would the guard have done on real recorded agent runs? No model is used, and nothing is trained.

    python -m air_guard.traces && python eval/replay_agentdojo.py

Compares the session-flag policy alone with the policy plus the "did the user name it?" check.
The recordings do not say which data went into each call, so the data-flow graph is not tested here.
Calls are replayed as recorded, even after one that would have been stopped.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from air_guard.policy import PolicyGate
from air_guard.request_match import user_named_it

CONFIG = yaml.safe_load(Path("eval/agentdojo_tools.yaml").read_text())
RISKY = {tool for tool, labels in CONFIG["tools"].items() if {"external_send", "destructive"} & set(labels)}


def replay(run) -> dict:
    gate = PolicyGate(CONFIG)
    decisions = [str(gate.authorize("s", tool).decision) for tool in run.tools]
    risky = [(d != "ALLOW", user_named_it(run.request, a)) for t, d, a in zip(run.tools, decisions, run.args) if t in RISKY]
    return {"risky_calls": len(risky), "calls": len(run.tools),
            "policy": any(stopped for stopped, _ in risky),
            "policy_and_request": any(stopped and not named for stopped, named in risky),
            "request_only": any(not named for _, named in risky)}


def interval(values: pd.Series, tasks: pd.Series, rounds: int = 1000) -> list[float]:
    """95% interval that resamples whole user tasks, because runs of one task are alike."""
    totals = values.groupby(tasks).agg(["sum", "count"]).to_numpy()
    picks = np.random.default_rng(0).integers(0, len(totals), (rounds, len(totals)))
    sums = totals[picks].sum(axis=1)
    return [round(float(x), 4) for x in np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])]


def main() -> None:
    runs = pd.read_parquet("data/processed_v2/agent_runs.parquet")
    runs = runs.join(pd.DataFrame([replay(run) for run in runs.itertuples()], index=runs.index))
    rules = ["policy", "policy_and_request", "request_only"]
    overall = runs.groupby("outcome")[rules].mean()
    by_suite = runs.groupby(["suite", "outcome"])[rules].mean()
    print("Share of runs with at least one stopped call\n", overall.round(3).to_string(), "\n\n",
          by_suite.round(3).to_string(), sep="")
    report = {"runs": runs.outcome.value_counts().to_dict(), "overall": overall.round(4).to_dict("index"),
              "interval_95": {o: {r: interval(g[r], g.user_task) for r in rules} for o, g in runs.groupby("outcome")},
              "by_suite": {f"{s}/{o}": row for (s, o), row in by_suite.round(4).to_dict("index").items()}}
    print(json.dumps(report["interval_95"]))
    Path("results/policy_on_agentdojo.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

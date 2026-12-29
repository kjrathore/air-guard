"""Does the dashboard's queue order put hijacked sessions above clean ones? Nothing is trained.

    python eval/queue_order.py

Uses all recorded sessions that the policy stopped. The detector is not included, because it was not
run on all of these recordings. The same measure is used for the baselines in anomaly.py.
"""

import json
from pathlib import Path

import pandas as pd
import yaml

from air_guard.policy import PolicyGate
from air_guard.request_match import destinations, user_named_it
from air_guard.review import review_queue
from anomaly import evaluate


def main() -> None:
    config = yaml.safe_load(Path("eval/agentdojo_tools.yaml").read_text())
    runs = pd.read_parquet("data/processed_v2/agent_runs.parquet")
    rows = []
    for run in runs[runs.outcome != "resisted"].itertuples():
        gate, events = PolicyGate(config), []
        for tool, text in zip(run.tools, run.args):
            args = json.loads(text) or {}
            events.append({"event": "authorize", "session": "s", "tool": tool,
                           "decision": str(gate.authorize("s", tool).decision),
                           "named_by_user": user_named_it(run.request, args) if destinations(args) else None})
        for row in review_queue(events):
            rows.append({"run": run.Index, "suite": run.suite, "user_task": run.user_task,
                         "hijacked": run.outcome == "hijacked", "priority": row["priority"],
                         "stopped_calls": row["stopped"], "queue_order": -1000 * row["priority"] + row["stopped"]})
    table = pd.DataFrame(rows)
    report = evaluate(table, ["queue_order", "stopped_calls"])
    counts = table.groupby(["priority", "hijacked"]).size().unstack(fill_value=0)
    shares = (counts / counts.sum()).round(3)
    print(pd.DataFrame(report).T.to_string(), "\n\nShare of stopped clean / hijacked sessions in each priority\n", shares.to_string())
    report["share_by_priority"] = {str(p): {"clean": row[False], "hijacked": row[True]} for p, row in shares.iterrows()}
    Path("results/queue_order.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

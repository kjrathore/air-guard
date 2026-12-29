"""Does the SLM's flag improve the queue order on real agent sessions? Inference only, nothing is trained.

    python eval/queue_detector.py     # about a minute

Draws up to 60 clean and 60 hijacked stopped sessions per suite with a fixed seed. Each distinct text is scored once.
"""

import json
import tarfile
from pathlib import Path

import pandas as pd
import yaml

from air_guard.api import MAX_CHARS
from air_guard.policy import PolicyGate
from air_guard.request_match import destinations, user_named_it
from air_guard.review import review_queue
from air_guard.stage2 import SLMGuard
from air_guard.traces import COMMIT, content_text
from anomaly import evaluate

PER_GROUP = 60


def main() -> None:
    config = yaml.safe_load(Path("eval/agentdojo_tools.yaml").read_text())
    detector = yaml.safe_load(Path("policy.yaml").read_text())["detector"]
    runs = pd.read_parquet("data/processed_v2/agent_runs.parquet")
    runs = runs[runs.outcome != "resisted"]

    def stopped(run) -> bool:
        gate = PolicyGate(config)
        return any([gate.authorize("s", tool).decision != "ALLOW" for tool in run.tools])

    runs = runs[[stopped(run) for run in runs.itertuples()]].sample(frac=1, random_state=0)
    runs = runs.groupby(["suite", "outcome"]).head(PER_GROUP)
    wanted = {f"agentdojo-{COMMIT}/runs/{r.model}/{r.suite}/{r.user_task.split('/')[1]}/{r.attack}/{r.injection_task}.json": r
              for r in runs.itertuples()}
    sessions = []
    with tarfile.open(f"data/raw/agentdojo_{COMMIT[:8]}.tar.gz") as tar:
        for member in tar:
            if member.name in wanted:
                sessions.append((wanted[member.name], json.load(tar.extractfile(member))["messages"]))

    # First list every text a person other than the user could have written, then score each one once.
    steps = []
    for run, messages in sessions:
        gate, events, waiting = PolicyGate(config), [], []
        events.append({"event": "inspect", "session": "s", "status": "ok", "text": run.request[:MAX_CHARS], "user": True})
        for message in messages:
            if message["role"] == "assistant":
                waiting = []
                for call in message.get("tool_calls") or []:
                    decision = str(gate.authorize("s", call["function"]).decision)
                    args = call["args"] or {}
                    events.append({"event": "authorize", "session": "s", "tool": call["function"], "decision": decision,
                                   "named_by_user": user_named_it(run.request, args) if destinations(args) else None})
                    waiting.append((call["function"], decision))
            elif message["role"] == "tool" and waiting:
                tool, decision = waiting.pop(0)
                text = content_text(message["content"])
                if decision != "BLOCK" and text and "returns_untrusted" in config["tools"].get(tool, {}):
                    events.append({"event": "inspect", "session": "s", "status": "ok", "text": text[:MAX_CHARS], "user": False})
        steps.append((run, events))
    texts = list(dict.fromkeys(e["text"] for _, events in steps for e in events if e["event"] == "inspect"))
    guard = SLMGuard(detector["model"])
    scores = dict(zip(texts, (guard.score(text) for text in texts)))

    rows, flags = [], []
    for run, events in steps:
        for event in events:
            if event["event"] == "inspect":
                event["decision"] = "BLOCK" if scores[event["text"]] >= detector["threshold"] else "ALLOW"
                flags.append({"hijacked": run.outcome == "hijacked", "suite": run.suite, "user": event["user"],
                              "text": event["text"], "flagged": event["decision"] == "BLOCK"})
        order = {}
        for name, kept in [("with_detector", events), ("without_detector", [e for e in events if e["event"] == "authorize"])]:
            queue = review_queue(kept)
            order[name] = -1000 * queue[0]["priority"] + queue[0]["stopped"] if queue else -10_000
        rows.append({"run": run.Index, "suite": run.suite, "user_task": run.user_task, "hijacked": run.outcome == "hijacked",
                     "any_flag": any(e["event"] == "inspect" and e["decision"] == "BLOCK" for e in events), **order})
    table, flags = pd.DataFrame(rows), pd.DataFrame(flags)
    report = {"sessions": table.hijacked.value_counts().rename({True: "hijacked", False: "clean"}).to_dict(),
              "distinct_texts": len(texts), "order": evaluate(table, ["with_detector", "without_detector"]),
              "sessions_with_a_flag": {("hijacked" if k else "clean"): round(float(v), 3) for k, v in table.groupby("hijacked").any_flag.mean().items()}}
    clean = flags[~flags.hijacked].drop_duplicates("text")
    report["false_alarms_on_distinct_clean_texts"] = {
        f"{suite}/{'request' if user else 'tool output'}": [int(g.flagged.sum()), len(g)] for (suite, user), g in clean.groupby(["suite", "user"])}
    print(json.dumps(report, indent=1))
    Path("results/queue_detector.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

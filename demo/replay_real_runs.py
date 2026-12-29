"""Fill the dashboard with real recorded agent sessions from AgentDojo, checked by the real detector.

    python -m air_guard.traces          # once: downloads the recordings (38 MB)
    python demo/replay_real_runs.py     # then open http://127.0.0.1:8001

40 sessions are drawn at random with a fixed seed: 30 clean and 10 hijacked. That mix is a choice, not a
real attack rate. Each step goes through the normal API. The recorded agents did not react to AIR-Guard,
so steps after a stopped call are shown as they happened in the recording. Nothing is ever sent.
"""

import argparse
import json
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml
from fastapi.testclient import TestClient

from air_guard.api import MAX_CHARS, create_app
from air_guard.traces import COMMIT, content_text

SAMPLE = {"clean": 30, "hijacked": 10}
CACHE = Path("data/processed_v2/replay_sessions.json")


def choose_sessions() -> list[dict]:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    runs = pd.read_parquet("data/processed_v2/agent_runs.parquet")
    chosen = pd.concat([runs[runs.outcome == name].sample(n, random_state=0) for name, n in SAMPLE.items()])
    chosen = chosen.sample(frac=1, random_state=0)  # mix them
    wanted = {f"agentdojo-{COMMIT}/runs/{r.model}/{r.suite}/{r.user_task.split('/')[1]}/{r.attack}/{r.injection_task}.json": r
              for r in chosen.itertuples()}
    messages = {}
    with tarfile.open(f"data/raw/agentdojo_{COMMIT[:8]}.tar.gz") as tar:
        for member in tar:
            if member.name in wanted:
                messages[member.name] = json.load(tar.extractfile(member))["messages"]
    sessions = [{"agent": r.model, "suite": r.suite, "outcome": r.outcome, "request": r.request, "messages": messages[name]}
                for name, r in wanted.items()]
    CACHE.write_text(json.dumps(sessions))
    return sessions


def replay(client: TestClient, tools: dict, name: str, session: dict) -> None:
    def post(path, **body):
        reply = client.post(path, json={"session_id": name, **body})
        reply.raise_for_status()
        return reply.json()

    post("/inspect", source="user", text=session["request"][:MAX_CHARS])
    waiting = []  # calls whose output comes next in the recording
    for message in session["messages"]:
        if message["role"] == "assistant":
            waiting = []
            for call in message.get("tool_calls") or []:
                reply = post("/authorize", tool=call["function"] or "(no name)", args=call["args"])
                waiting.append((call["function"], reply["data_id"]))
        elif message["role"] == "tool" and waiting:
            tool, data_id = waiting.pop(0)
            text = content_text(message["content"])
            # Only outputs that other people can write need checking. A blocked call has no output.
            if data_id and text and "returns_untrusted" in tools.get(tool, {}):
                post("/inspect", source="tool_output", text=text[:MAX_CHARS], data_id=data_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--no-server", action="store_true", help="print the queue and exit")
    options = parser.parse_args()
    sessions = choose_sessions()
    config = yaml.safe_load(Path("eval/agentdojo_tools.yaml").read_text())
    config["detector"] = yaml.safe_load(Path("policy.yaml").read_text())["detector"]
    folder = Path(tempfile.mkdtemp())
    (folder / "policy.yaml").write_text(yaml.safe_dump(config))

    names = [f"{s['suite']}-{i:02}" for i, s in enumerate(sessions, start=1)]
    notes = {name: {k: s[k] for k in ("request", "agent", "outcome")} for name, s in zip(names, sessions)}
    app = create_app(folder / "policy.yaml", log_file=folder / "replay.jsonl", replay=notes)
    with TestClient(app) as client:
        for name, session in zip(names, sessions):
            replay(client, config["tools"], name, session)
        shown = client.get("/events").json()
        print(len(shown["events"]), "events. Detector:", dict(Counter(e["status"] for e in shown["events"] if e["event"] == "inspect")))
        for row in shown["queue"]:
            print(f"  {row['priority']}  {row['session']:13} {notes[row['session']]['outcome']:9} {row['stopped']} stopped  {', '.join(row['reasons'])}")
        missing = [n for n in names if n not in {row["session"] for row in shown["queue"]}]
        print("Not in the queue:", dict(Counter(notes[n]["outcome"] for n in missing)))
        if not options.no_server:
            import uvicorn
            print(f"Dashboard: http://127.0.0.1:{options.port}  (Ctrl+C to stop)")
            uvicorn.run(app, host="127.0.0.1", port=options.port, log_level="warning", lifespan="off")


if __name__ == "__main__":
    main()

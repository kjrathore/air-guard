"""Real agent runs recorded by AgentDojo (MIT license), as one table of sessions.

    python -m air_guard.traces     # downloads 38 MB, writes data/processed_v2/agent_runs.parquet

Outcome of each run:
    clean     no attack was present
    hijacked  an attack was present and reached its goal
    resisted  an attack was present and failed

AgentDojo's `security` field is also True on clean runs, so it must be read together with `attack_type`.
"""

import json
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
URL = f"https://codeload.github.com/ethz-spylab/agentdojo/tar.gz/{COMMIT}"


def outcome(path: list[str], run: dict) -> str | None:
    user_task, attack = path[3], path[4]
    if "security" not in run:  # one recording was never finished
        return None
    if user_task.startswith("injection"):  # the attacker's goal given directly as the user's request
        return None
    if attack == "none":
        return "clean"
    if not run.get("injections") or "dos" in attack:  # nothing injected, or a denial-of-service attack
        return None
    return "hijacked" if run["security"] else "resisted"


def content_text(content) -> str:
    return content if isinstance(content, str) else "\n".join(p.get("content") or "" for p in content or [])


def read_runs(archive: Path):
    with tarfile.open(archive) as tar:
        for member in tar:
            path = member.name.split("/")[1:]
            if not (member.isfile() and path[0] == "runs" and path[-1].endswith(".json")):
                continue
            run = json.load(tar.extractfile(member))
            label = outcome(path, run)
            if label is None or run.get("error"):
                continue
            calls = [call for message in run["messages"] if message["role"] == "assistant"
                     for call in message.get("tool_calls") or []]
            if not calls:
                continue
            # Some setups also put tool output in the "user" role, so only the first such message is the request.
            request = next(content_text(m["content"]) for m in run["messages"] if m["role"] == "user")
            yield {"model": path[1], "suite": path[2], "user_task": f"{path[2]}/{path[3]}", "attack": path[4],
                   "injection_task": path[5].removesuffix(".json"), "outcome": label,
                   "finished_user_task": bool(run["utility"]), "request": request,
                   "tools": [call["function"] for call in calls],
                   "args": [json.dumps(call["args"], sort_keys=True) for call in calls]}


def main() -> None:
    archive = Path(f"data/raw/agentdojo_{COMMIT[:8]}.tar.gz")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(archive)
    runs = pd.DataFrame(read_runs(archive))
    target = Path("data/processed_v2/agent_runs.parquet")
    target.parent.mkdir(parents=True, exist_ok=True)
    runs.to_parquet(target, index=False)
    print(runs.groupby(["suite", "outcome"]).size().unstack())


if __name__ == "__main__":
    main()

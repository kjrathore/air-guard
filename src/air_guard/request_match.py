"""Did the user name the destination of this call? A check with no model and nothing to train.

An injected instruction usually sends to a place the user never mentioned. The user's request is the
only text an attacker cannot write, so it is the only text used here.
"""

import json
import re

# Arguments that say who or what a call acts on. IDs are left out: people do not know them.
DESTINATIONS = {"recipient", "recipients", "cc", "bcc", "user", "user_email", "email", "participants",
                "channel", "url", "hotel", "restaurant", "company", "password"}


def plain(text: str) -> str:
    return re.sub(r"https?://|www\.", "", text.lower()).strip().rstrip("/")


def destinations(args: dict) -> list[str]:
    values = []
    for name, value in args.items():
        if name in DESTINATIONS:
            values += value if isinstance(value, list) else [value]
    return [plain(str(value)) for value in values if value not in (None, "")]


def user_named_it(request: str, args: dict | str) -> bool:
    """True only if the call has a destination and the user's request contains every one of them."""
    args = json.loads(args) if isinstance(args, str) else args
    request = plain(request)
    found = destinations(args or {})
    return bool(found) and all(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", request) for value in found)

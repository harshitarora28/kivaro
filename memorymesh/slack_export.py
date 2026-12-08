"""Read original text posts from a Slack channel's daily JSON export."""

import json
import re
from datetime import UTC, datetime

from .engine import Evidence


def read_slack_day(data: bytes, channel: str) -> tuple[list[Evidence], int]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", channel):
        raise ValueError("Enter the channel ID or export folder name (letters, digits, underscores and dashes).")
    if len(data) > 1024 * 1024:
        raise ValueError("Select a Slack day file smaller than 1 MiB.")
    try:
        messages = json.loads(data.decode("utf-8-sig"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Select a UTF-8 JSON day file from a Slack channel export.") from exc
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ValueError("Select a channel day file containing a JSON array of messages.")
    events = []
    changed = set()
    for m in messages:
        if m.get("subtype") in ("message_changed", "message_deleted"):
            previous = m.get("previous_message") or m.get("message")
            ts = m.get("deleted_ts") or (previous.get("ts") if isinstance(previous, dict) else None)
            if isinstance(ts, str):
                changed.add(ts)
    for m in messages:
        if m.get("type") != "message" or m.get("subtype") not in (None, "bot_message"):
            continue
        ts, body = m.get("ts"), m.get("text")
        if m.get("edited") or not isinstance(body, str) or not body.strip():
            continue
        source = m.get("user") or m.get("bot_id")
        if not isinstance(source, str) or not isinstance(ts, str) or not re.fullmatch(r"\d{1,10}(\.\d{1,6})?", ts):
            raise ValueError("A Slack text record is missing a sender ID or valid Unix timestamp.")
        if ts in changed:
            continue
        stamp = datetime.fromtimestamp(int(ts.split(".")[0]), UTC)
        # All case times use UTC minute buckets. The original Slack ID keeps its precision.
        arrival = stamp.replace(second=0, microsecond=0, tzinfo=None)
        events.append(Evidence(f"slack-{channel}-{ts}", body, f"slack/{source}", "chat", arrival))
    if not events:
        raise ValueError("No original, unedited text posts with sender IDs were found in this Slack day file.")
    if len(events) > 250 or len({e.id for e in events}) != len(events):
        raise ValueError("Use up to 250 original Slack text records with distinct timestamps per channel.")
    return events, len(messages) - len(events)

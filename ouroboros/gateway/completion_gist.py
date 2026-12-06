"""Short completion lines at the browser boundary; stored and model-read gists stay whole."""
from __future__ import annotations

from ouroboros.text_sentences import completion_opening, first_sentence

# The endings a row carries for its card: a history receipt, a nested outcome, the stored result's current one.
_ENDINGS = ("historical_terminal", "task_outcome", "current_outcome")


def completion_line(facts: dict) -> dict:
    """``facts``' non-empty ``wake_summary`` as the browser reads it: its first sentence, the words a name is compared
    with (a run's cut name is that sentence, ``task_finalization``), and, only where longer, ``wake_line``, the line
    shown in that sentence's place (``completion_opening``). An already projected row keeps its line. A work's own
    carrier also says whether its name stands in for that sentence (``named_by_summary``, read from what it carries
    whole); a word already there, a Main mirror's or none, and a delivery row's stay as they are."""
    from ouroboros.project_naming import summary_name_word

    gist = str(facts["wake_summary"])
    first, line = first_sentence(gist), completion_opening(gist)
    prior = facts.get("wake_line")
    if gist == first and isinstance(prior, str) and prior.startswith(first):
        line = prior
    shown = {key: value for key, value in facts.items() if key != "wake_line"}
    said = "named_by_summary" in facts or facts.get("msg_type") or facts.get("system_type") == "project_completion_summary"
    return {**shown, **({} if said else summary_name_word(facts)), "wake_summary": first,
            **({"wake_line": line} if line != first else {})}


def _review_gist(row: dict) -> dict:
    if "review_projection" in row:
        from ouroboros.review_projection import saved_review_projection

        return {**row, "review_projection": saved_review_projection(row["review_projection"])}
    return row


def _shown(facts: dict) -> dict:
    facts = _review_gist(facts)
    gist = facts.get("wake_summary")
    return completion_line(facts) if isinstance(gist, str) and gist else facts


def short_gist(row: dict) -> dict:
    """Project a task, room row or project portal, and each ending it carries, without changing its source document."""
    shown = _shown(row)
    endings = {key: _shown(row[key]) for key in _ENDINGS if isinstance(row.get(key), dict)}
    changed = {key: ending for key, ending in endings.items() if ending is not row[key]}
    return {**shown, **changed} if changed else shown


def short_gist_frame(message: dict) -> dict:
    """Live chat facts sit on the frame; task_done facts sit inside a log frame's data."""
    if message.get("type") == "log" and isinstance(message.get("data"), dict):
        return {**message, "data": short_gist(message["data"])}
    return short_gist(message)


def short_schedule_gists(payload: dict) -> dict:
    """The next scheduled run reads the full cached outcome; only its UI row is shortened. An answer that lists no
    rows (an unavailable reader's) passes as it is."""
    if "tasks" not in payload:
        return payload
    rows = []
    for row in payload.get("tasks", ()):
        for key in ("outcome", "last_outcome"):
            outcome = row.get(key) or {}
            if isinstance(outcome.get("line"), str) and not outcome.get("notice"):
                row = {**row, key: {**outcome, "line": first_sentence(outcome["line"])}}
        rows.append(row)
    return {**payload, "tasks": rows}

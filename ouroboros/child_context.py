"""The parent-selected starting context for a scheduled API child or nanny."""

from __future__ import annotations

import os
from typing import Any, Mapping


COMPOSED = "native_child_context_composed"
FLAG = "OUROBOROS_EXPERIMENTAL_CHILD_CONTEXT"
ROOM_FLAGS = ("story", "room_page", "room_lanes", "origin_words", "other_conversations")
LEAF_BLOCKS = ("held_notes", "installed_skills", "inherited_attachments", "predecessor_notes", "review_continuity")
BLOCK_FORMS = {
    **{key: ("whole", "off") for key in (*ROOM_FLAGS, *LEAF_BLOCKS, "subagents")},
    "room_page": ("whole", "reference", "off"),
    "world": ("whole", "headings", "off"),
    "knowledge": ("whole", "outline"),
}


def enabled() -> bool:
    return os.environ.get(FLAG) == "1"


def selection(task: Mapping[str, Any]) -> dict | None:
    """Read admitted intent, independently of the flag for new calls. An empty selection is meaningful."""
    return task["memory_view"] if task.get(COMPOSED) is True else None


def includes(view: dict | None, block: str) -> bool:
    """Does this start use the ordinary producer for the optional block?"""
    return view is None or view.get(block) == "whole"


def validate(view: Any, brief: Any, *, declared: bool) -> None:
    if not isinstance(view, dict):
        raise ValueError("Composed children require an explicit memory_view object. Use {} for core and navigation.")
    if not isinstance(brief, str) or not brief.strip():
        raise ValueError("Composed children require a nonblank context brief.")
    for key, value in view.items():
        if (key == "owner_words" and value is True) or (key == "marks" and value in ("all", "room_and_global")):
            continue
        forms = BLOCK_FORMS.get(key)
        if forms is None:
            raise ValueError(f"memory_view.{key} is unavailable in a composition.")
        if value not in forms:
            raise ValueError(f"memory_view.{key} accepts {', '.join(forms)}.")
        if declared and value not in ("off", "outline") and key != "subagents":
            raise ValueError(f"memory_view.{key}={value} cannot restore context withheld by declared inputs.")


def view_flags(view: dict) -> dict:
    """Select existing native view fields. Knowledge index navigation has its own renderer."""
    return {**{key: view.get(key) == "whole" for key in ROOM_FLAGS},
            **{key: view[key] for key in ("owner_words", "marks") if key in view}}


def knowledge_labels(knowledge: bool, composition: dict | None) -> tuple[str, list[str]]:
    if knowledge:
        return "knowledge (overview, index, project journal and workpad)", []
    if composition is not None and composition.get("knowledge") == "whole":
        return "the whole knowledge index", ["the overview, project journal and workpad"]
    index = "the whole knowledge index" + (" (it arrives with your first delegation)" if composition is None else "")
    return "the knowledge outline (every note by address and title)", [f"the overview, {index}, the project journal and workpad"]


def native_readers(view: dict, room_id: Any) -> str:
    """Point to the ordinary sources made optional by composition."""
    room = f"memory_read(room_id={room_id!r})" if room_id is not None else "memory_read()"
    readers = {
        "room_page": f"parent room page ({room})",
        "origin_words": f"room origin words ({room})",
        "world": "WORLD (memory_read(source='world'))",
        "held_notes": "claim-matched and linked note heads (knowledge_list and knowledge_read)",
        "installed_skills": "installed-skills catalog (list_skills)",
        "subagents": "configured actors (inspect_subagent by ID)",
        "review_continuity": "optional review history (review_status)",
        "inherited_attachments": "automatic attachment copies (ask the parent)",
        "predecessor_notes": "predecessor working notes (get_task_result at the predecessor reference)",
    }
    omitted = [reader for key, reader in readers.items() if view.get(key, "off") == "off"]
    return "\n".join(filter(None, (
        f"Parent room records: {room}." if view.get("room_page") == "reference" else "",
        "Omitted by the parent: " + "; ".join(omitted) + "." if omitted else "",
    )))


def native_sections(task: Mapping[str, Any], ctx: Any, view: dict, room_id: str, held_resume: dict | None) -> list:
    """Optional-source navigation and the first native capture of the parent's named notes."""
    from ouroboros.section_floor import HostSection
    from ouroboros.subagent_work_order import native_named_notes

    readers = native_readers(view, room_id)
    saved = (held_resume or {}).get("native_named_notes") or {}
    named = (saved["text"] if saved.get("task_id") == str(task.get("id") or "")
             else native_named_notes(ctx, task.get("knowledge_notes")))
    return [part for part in (readers, HostSection("native_named_notes", named) if named else "") if part]

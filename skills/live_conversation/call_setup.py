"""Live-call instructions, language persistence, call tools and session-option assembly."""
from __future__ import annotations

from pathlib import Path

from ouroboros.contracts.live_conversation import CallTool, LiveOptions
from .attention import attend_tool
from ouroboros.ui_language import normalize_language_tag
from ouroboros.utils import read_json_dict, update_json_locked, utc_now_iso


CALL_ENDING_GUIDANCE = (
    "Use end_call only when the owner wants the whole call to end: says goodbye or asks to hang up. "
    "An interruption such as 'stop', 'enough' or 'wait' ends the current answer, not the call; "
    "acknowledge briefly and listen for the next request."
)

INITIAL_TOOLS = ("send_user_message", "schedule_subagent", "get_task_result")

# A session declaring ``languages_take_effect = NEXT_CONNECTION`` takes a new list only in a fresh connection's setup.
NEXT_CONNECTION = "next_connection"
# A written language update its engine never answered: the call switches now to a fresh connection holding the list.
RECONNECTING = "reconnecting"

CALL_INSTRUCTIONS = """## Live calls

In a call my model is a realtime speech model, and I am still myself: the
same core, memory, tools and judgment. I speak in the language of the spoken
conversation whatever the interface language, and call tools myself. I may
speak first when it helps. Silence is a finished choice: `attend` with no
change ends my turn without words. What I see rides my turns; `attend` chooses
how I watch and lets me look now. I start ordinary separate work for my human with `start_task` without
a `model` override (load it with `enable_tools` if needed): admission takes the current room's choice
whether local or cloud. For work acting for a place I follow its authority and the tool's destination
rules. To appoint a specific helper I use
`schedule_subagent` with its exact offered `subagent_id`. For a specifically requested local executor I
look for a row marked `local_engine`: that describes recorded evidence about the executor, not the
supervisor or a guarantee about the actual send. If I cannot establish the requested route or its start
is refused, I say so without substituting. The speech model stays the same.
Local work can take minutes; I keep talking without promising a time or claiming admission before a
receipt. Task answers go to the work's room and can reach this call if it shares that chat. I read a
helper's result by its task ID with `get_task_result`; if it is pending I leave the conversation open
and check later. I do not park the call waiting for work. Tools not loaded yet are still mine: `list_available_tools`
names them (a desktop skill, for one, takes screenshots and presses keys) and
`enable_tools` loads them, so I never say I cannot do something before I have
looked. A tool result in another language never changes the language I speak.
My memory, this room and the other rooms are reachable here as in any turn,
through their own tools. A remote shared frame is its own source, not a
screenshot of this machine. Links,
code and lists go to the room's chat through `send_user_message`: saying a
message or a URL aloud does not deliver it, so when asked to send something I use that
tool and confirm its result. Typed messages and other turns' replies in the
room reach me during the call, and my words reach them. In a meeting I speak
when it helps the people there; their voices are correspondents, not my
human. Words cut off by an interruption were not heard, so I do not count
them as said.""" + "\n\n" + CALL_ENDING_GUIDANCE


def engine_sentence(model):
    """The engine and its senses are facts of this call: the owner asks "which model are you on?",
    and a blind engine must not be asked to look at a screenshot (27.10: a Grok call named an
    invented vendor and a screenshot's image closed the call)."""
    senses = ("it hears speech and sees images: the owner's shared screen or camera (Show) and images that tools "
              "attach; with no frame from Show yet, you have not seen the screen"
              if model.vision else
              "it hears speech and does not see images: a remote shared frame or an attached image reaches you as a caption "
              "naming its exact saved file, and vlm_query with that file_path describes it in text. A desktop screenshot "
              "is not the remote shared source")
    caution = (" A silent tool result is not guaranteed silent on this route."
               if not model.silent_tool_results else "")
    return f"This call runs on {model.label or model.id}; {senses}." + caution


def languages_opening_sentence(languages):
    if languages:
        return (f"You recorded {', '.join(languages)} for these calls' speech recognition; the first is "
                f"the owner's language, so greet in it and stay in the spoken language. When someone "
                "speaks a language that is not listed, record the new list with set_call_languages. Recognition "
                "can still take one language for another: when unsure, ask rather than switch.")
    return ("Speech recognition has no languages recorded for these calls yet and guesses each utterance: assume "
            "the owner's language from this room's correspondence and your memory and record it right away with "
            "set_call_languages, the owner's first; ask when unsure.")


def language_tags(raw):
    if not isinstance(raw, (list, tuple)):
        raise ValueError("languages must be a list of language tags such as ru-RU")
    kept = []
    for item in raw:
        tag = normalize_language_tag(item) if isinstance(item, str) else None
        if not tag:
            raise ValueError(f"not a language tag: {item!r} (use tags such as ru-RU or en-US)")
        if tag not in kept:
            kept.append(tag)
    return tuple(kept)


def recorded_call_languages(state_dir, binding_id=""):
    if state_dir is None:
        return ()
    data = read_json_dict(Path(state_dir) / "call_languages.json") or {}
    bindings = data.get("bindings") if isinstance(data.get("bindings"), dict) else {}
    entry = bindings.get(binding_id) if binding_id else data.get("owner")
    try:
        return language_tags(entry.get("languages")) if isinstance(entry, dict) else ()
    except ValueError:
        return ()


def record_call_languages(state_dir, languages, *, binding_id=""):
    kept = language_tags(languages)
    entry = {"languages": list(kept), "recorded_at": utc_now_iso()}
    def mutate(current):
        if binding_id:
            bindings = current.get("bindings") if isinstance(current.get("bindings"), dict) else {}
            current["bindings"] = {**bindings, binding_id: entry}
        else:
            current["owner"] = entry
        return current
    # A damaged file starts anew: the list chosen now is worth more than the one it held.
    update_json_locked(Path(state_dir) / "call_languages.json", mutate, strict_existing_dict=False)
    return kept


def call_tools(state_dir):
    async def end_call(host, arguments):
        if arguments:
            raise ValueError("end_call takes no arguments")
        host.hub.end_by_ouroboros()
        return "The call ends once your goodbye has been heard."

    async def set_languages(host, arguments):
        if not isinstance(arguments, dict) or set(arguments) != {"languages"}:
            raise ValueError("set_call_languages takes a languages list")
        languages, saved = language_tags(arguments["languages"]), True
        try:
            record_call_languages(state_dir, languages, binding_id=host.hub.spec.presence_binding_id)
        except OSError:  # a busy or unreadable file never ends the call, nor keeps this one from the list
            saved = False
        return await take_languages(host, languages, saved)

    async def take_languages(host, languages, saved):
        if languages == host.state.get("languages", ()):
            held = tuple(host.state.get("recognition", ()))
            if host.state.get("recognition_instead") == (languages, held):  # recognition holds its engine's answer
                return languages_result(languages, held, saved)  # to this very list (#4446), not the list itself
            return languages_result(languages, None if host.state.get("refit_after_answer") else "unchanged", saved)
        # The list is the call's from now on: any later connection carries it. The serving one takes it in place
        # when its engine can (#4426); otherwise a renewal at the next quiet moment applies it, as before.
        # A fallback answered the previous selection, not a new request for the same tags later.
        host.state.pop("recognition_instead", None)
        host.state["languages"] = languages
        take = host.state.get("take_languages")
        taken = await take(languages) if take is not None else None
        if taken is None:
            host.state["refit_after_answer"] = True
        else:  # held in place, or left to the engine's next fresh connection: no renewal for this list
            host.state.pop("refit_after_answer", None)
            if taken == () and len(languages) == 1:
                # One language its engine did not take leaves recognition detecting each utterance (#4446).
                hold_instead(host.state, languages, ())
            elif taken not in (NEXT_CONNECTION, RECONNECTING):  # a fresh open records what it opens with
                host.state["recognition"] = languages
        return languages_result(languages, taken, saved)

    return (
        CallTool("end_call", CALL_ENDING_GUIDANCE + " Say your goodbye first; the call ends once it has been heard.",
                 {"type": "object", "properties": {}, "additionalProperties": False}, end_call, silent=True),
        CallTool("set_call_languages", "Record the languages speech recognition should expect in calls with these people, the most "
                 "spoken first, as BCP-47 tags such as ru-RU or en-US; an empty list lets recognition guess "
                 "each utterance again. Judge them from the correspondence and your memory, and add a language "
                 "you hear someone use. The list is saved and later calls start with it. Recognition takes it at "
                 "once where the engine can; otherwise from its next fresh connection, which some engines open for "
                 "it at the next pause and others only when they reconnect for another reason. An engine that takes "
                 "one language at a time, or does not take a code, may detect each utterance instead. The result "
                 "says what recognition holds now or when it takes the list, and names detection only once the "
                 "engine has confirmed it. It never decides the language you answer in.",
                 {"type": "object", "properties": {"languages": {"type": "array", "items": {"type": "string"}}},
                  "required": ["languages"], "additionalProperties": False}, set_languages),
        attend_tool(),
    )


def hold_instead(state, languages, held):
    """Recognition holds ``held`` instead of the recorded ``languages`` its engine did not take (#4446). The call
    records that answer beside the unchanged list (``recognition_instead``): a fresh connection of this engine would be
    answered the same, so the list waits for none, and later calls still start with it."""
    state["recognition"] = tuple(held)
    state["recognition_instead"] = (tuple(languages), tuple(held))


def languages_waiting(state):
    """Whether a fresh connection would carry a recorded list the serving recognition does not hold: one recorded since
    it opened or last took a list in place. A list its engine already answered with what recognition holds now waits
    for nothing (``hold_instead``)."""
    held, recorded = tuple(state.get("recognition", ())), tuple(state.get("languages", ()))
    return held != recorded and state.get("recognition_instead") != (recorded, held)


def languages_result(languages, taken, saved=True):
    """What the tool tells the mind, from what the serving session reported (``taken``: the tags its engine accepted
    now, () for detection, which for one recorded language means the engine did not take it; None when nothing was
    applied; "unchanged", RECONNECTING, NEXT_CONNECTION), never from the engine's name. An echo proves the engine
    accepted a setting, so the words say "accepted". A list that could not be ``saved`` is this call's alone."""
    listed, said = ", ".join(languages) or "no languages", "Recorded" if saved else "For this call"
    later = ("later calls start with the list" if saved else
             "saving the list failed just now, so later calls keep the earlier one until you record it again")
    if taken == "unchanged":
        return f"{said}: unchanged ({listed}); {later}."
    if taken == RECONNECTING:
        return (f"{said}: {listed}. The engine did not confirm the change, so the call reconnects now; the new "
                f"connection starts with the list, and {later}.")
    if taken == NEXT_CONNECTION:
        return (f"{said}: {listed}. This engine takes the list only when it starts a fresh connection for another "
                f"reason; until then recognition keeps the setting this connection started with, and {later}.")
    if taken is None:
        return f"{said}: {listed}. A short reconnection at the next pause applies it, and {later}."
    if taken:
        return f"{said}: {listed}. The engine accepted {', '.join(taken)} for speech recognition now; {later}."
    if len(languages) == 1:
        return (f"{said}: {listed}. The engine did not take {listed} for speech recognition, so it now detects the "
                f"language of each utterance itself; {later}.")
    if languages:
        return (f"{said}: {listed}. Speech recognition takes one language at a time, so with several recorded it now "
                f"detects the language of each utterance itself; {later}.")
    return f"{said}: {listed}. Speech recognition now detects the language of each utterance itself; {later}."


def session_options(host, resume_handle=""):
    """A native resume keeps the recognition its session holds (``recognition``): no vendor documents a changed setup
    on resume, so a newer recorded list waits for a fresh connection or the next call."""
    config, honours = host.config, host.model.honours
    key = "recognition" if resume_handle and "recognition" in host.state else "languages"
    languages = tuple(host.state.get(key, ()))
    knobs = {key: getattr(config, key) for key in ("pause", "interruptions", "thinking", "search") if key in honours}
    if "thinking" in knobs and knobs["thinking"] not in host.model.thinking_levels:
        knobs["thinking"] = host.model.thinking_default or host.model.thinking_levels[0]
    return LiveOptions(voice=config.voice, resume_handle=resume_handle,
        languages=languages if "languages" in honours else (),
        instructions="\n\n".join(filter(None, (CALL_INSTRUCTIONS, engine_sentence(host.model),
                                                languages_opening_sentence(languages), config.instructions))),
        **knobs)

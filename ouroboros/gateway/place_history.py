"""Small owner-history projection of retained Place facts, never an attention decision.

Source rows/addresses stay unchanged. Heard decisions live on their accepted
dialogue rows; an admitted focus lives on its exact task. No wake match is inferred.
An imported earlier message shows its import facts, never owner confirmation or attention.
A row whose arrival recorded its provider send time shows it (``sent_at``); ``ts`` stays the row's own.
"""
from __future__ import annotations

from ouroboros.dialogue_provenance import (
    MACHINE_ORIGIN, place_machine_actor, reaction_action_words, reaction_fact, reaction_words, recorded_speaker_name,
)
from ouroboros.place_arrivals import heard_attention
from ouroboros.places import PlaceError, owner_confirmed_row, place_owner_accounts, row_place_id
from ouroboros.presence_call import call_utterance
from ouroboros.presence_recovery import CALL_START_FAILED
from ouroboros.presence_message_facts import non_text_items
from ouroboros.store import StoreError
from ouroboros.task_status import SETTLED_STATUSES
from ouroboros.terminal_projection import STANDARD_RETRY_FIELD, standard_retry_for_attempt


def call_start_notice(entry):
    """The one System line a call's failed start left (``terminal_projection._project_row``), by its typed facts:
    the attempt's own task and the arrival that opened its call. Its words stay the row's own, never classified."""
    facts, provenance = entry.get('presence_recovery'), entry.get('presence_provenance')
    if (entry.get('direction') == 'system' and isinstance(facts, dict) and isinstance(provenance, dict)
            and facts.get('code') == CALL_START_FAILED and facts.get('reason_code') == CALL_START_FAILED
            and isinstance(facts.get('call_id'), str) and facts['call_id']
            and entry.get('task_id') and facts.get('turn_ref') == entry.get('task_id')
            and facts.get('source_event_id') and facts['source_event_id'] == provenance.get('source_event_id')):
        return {'kind': CALL_START_FAILED}
    return None


def record_facts(entry):
    kind, direction = entry.get('type', ''), entry.get('direction')
    transport = entry.get('transport') or {}
    if kind == 'terminal_incident':
        return call_start_notice(entry)  # only that attempt's notice; a Stop and other incidents stay out
    if not isinstance(transport, dict):
        return None
    if kind in {'place_notice', 'presence_delivery'}:
        facts = {'kind': 'notice' if kind == 'place_notice' else 'delivery'}
    elif (direction in {'in', 'out'} and kind in {'', 'place_arrival', 'message', 'document', 'photo', 'video', 'links', 'card'}
          and (entry.get('place_id') or entry.get('presence_provenance')
               or str(entry.get('source', '')).startswith('presence:'))):
        facts = {'kind': 'message'}
    else:
        return None  # Progress, task evidence and private Main contact are not room speech.
    if facts['kind'] == 'message' and place_machine_actor(entry):
        facts['actor_origin'] = MACHINE_ORIGIN
    delivery = transport.get('delivery') or {}
    if isinstance(delivery, dict) and delivery.get('state') in {'authored', 'accepted', 'delivered', 'failed', 'uncertain'}:
        facts['delivery_state'] = delivery['state']
    for key in ('identity', 'sends_as', 'sends_as_owner'):
        if (value := transport.get(key)) is not None:
            facts[key] = value
    # The connector's message facts are this row's own only on an arrival or a delivery receipt: a v0 reply
    # (``presence_runner._log_dialogue``) keeps the event it answered in its transport, and a call's utterance its
    # opening's (``presence_call.call_utterance``), never facts about itself.
    own = (direction == 'in' and not call_utterance(entry)) or kind == 'presence_delivery'
    message = transport.get('message') if own else None
    if non_text := non_text_items(message):  # connector facts beside the words, never speech
        facts['non_text'] = [{'kind': item_kind, 'description': description} for item_kind, description in non_text]
    reaction = reaction_fact(message)
    if reaction:  # English host words for the act; words the row sent stay its text
        state = delivery.get('state') if isinstance(delivery, dict) else ''
        facts['reaction'] = {'summary': reaction_action_words(reaction, state) if kind == 'presence_delivery'
                             else reaction_words(reaction)}
    if kind == 'place_notice':
        for key in ('held_text', 'held', 'checked'):
            if (value := entry.get(key)) is not None:
                facts[key] = value
    return facts


def _drop_copied_retry(fact):
    """Take ``standard_retry`` off one row's own copy of its execution; its other facts stay."""
    execution = fact.get('model_execution')
    if not isinstance(execution, dict) or 'standard_retry' not in execution:
        return
    if rest := {key: value for key, value in execution.items() if key != 'standard_retry'}:
        fact['model_execution'] = rest
    else:
        del fact['model_execution']


def _answering_work(reads, root, task_id, first, identity):
    """The row of the work answering this arrival's event: its own turn ``first``, or the certified successor that turn
    handed the event to (``presence_retry_next``, followed and checked as the transport follows it, on the page's
    reads). ``{}`` where a link or the successor's row does not prove it."""
    if not first.get('presence_retry_next'):
        return first
    from ouroboros.presence_runner import _assert_event_identity, _retry_target

    def read(current):
        row = reads.load(root, current) or {}
        _assert_event_identity(row, current, identity)
        return row
    try:
        work = read(_retry_target(root, task_id, identity, read=read))
    except (OSError, ValueError, StoreError):  # a refused link or identity is a ValueError (``PresenceTurnError``)
        return {}
    return work if (work.get('metadata') or {}).get('presence_event_identity') == identity else {}


def _ran_again_on_standard(work):
    """The stored mark of the very attempt the row is on, live or ended. A settled row from before that mark has only
    its ending to say it; an ending never overrides a mark that names another attempt."""
    if work.get(STANDARD_RETRY_FIELD) is not None:
        return standard_retry_for_attempt(work)
    execution = work.get('model_execution')
    return (str(work.get('status') or '').lower() in SETTLED_STATUSES
            and isinstance(execution, dict) and execution.get('standard_retry') is True)


def annotate_place_history(messages, entries, root, reads):
    """Only the returned rows, using indexed accepted-row lookups and the page's batch task reader."""
    sources = {entry.get('history_id'): entry for entry in entries or () if record_facts(entry)}
    candidates = [(message, sources[message['history_id']]) for message in messages
                  if message.get('history_id') in sources and not message.get('is_progress')]
    heard = heard_attention(root, (entry['history_position']['offset'] for _, entry in candidates
                                   if entry.get('type') == 'place_arrival'
                                   and entry.get('history_position', {}).get('source') == 'chat'
                                   and not isinstance(entry.get('historical_import'), dict)))
    accounts = None  # the places' current owner accounts, read once for the page when a person's row needs them
    for message, entry in candidates:
        facts = record_facts(entry)
        # A call's heard words and a reply share their work's task id, so history's current ending may have copied its
        # retry onto them: in a Place only the proven opening below says it.
        _drop_copied_retry(message)
        outcome = message.get('current_outcome')
        if isinstance(outcome, dict) and 'standard_retry' in (outcome.get('model_execution') or {}):
            message['current_outcome'] = outcome = dict(outcome)  # one ending is shared between rows
            _drop_copied_retry(outcome)
        if facts.get('actor_origin') == MACHINE_ORIGIN and not message.get('sender_label'):
            message['sender_label'] = recorded_speaker_name(entry)
        # The provider send time the arrival recorded (``source_order``); a row without one has none, nor has a call's
        # utterance. One stored before heard rows stopped carrying the opening's message holds the opening's time and,
        # never rewritten, still reads there in a room ordered by time (``place_arrivals.READING_TIME``).
        block = None if call_utterance(entry) else entry.get('source_order')
        if isinstance(block, dict) and isinstance(block.get('time'), str) and block['time']:
            facts['sent_at'] = block['time']
        imported = entry.get('historical_import')
        if isinstance(imported, dict):
            # An earlier message: its sender stays the platform person, with no owner-account
            # claim and no attention decision, which history never had.
            facts['historical_import'] = {'authorship': str(imported.get('authorship') or ''),
                                          'received_at': str(imported.get('received_at') or '')}
        elif message['role'] == 'user':
            if accounts is None:
                try:
                    accounts = place_owner_accounts(root)
                except PlaceError:
                    accounts = {}  # unreadable places: the confirmation stays unknown, never "not the owner"
            if row_place_id(entry) in accounts:
                facts['owner_confirmed'] = owner_confirmed_row(entry, accounts)
            attention = heard.get(entry.get('history_position', {}).get('offset'), {})
            if attention.get('decision') == 'heard':
                facts['attention'] = {'decision': 'heard', 'reason': str(attention.get('reason') or ''),
                                      **({'recipient': str(attention['recipient'])} if attention.get('recipient') else {})}
                if attention.get('facts') is not None:
                    facts['facts'] = attention['facts']
            elif entry.get('type') == 'place_arrival' and entry.get('task_id') and not call_utterance(entry):
                try:  # a call's utterances share its identity: only the opening's row started the focus
                    task = reads.load(root, entry['task_id']) or {}
                except (OSError, ValueError, StoreError):
                    task = {}  # Missing task knowledge proves no attention outcome.
                metadata = task.get('metadata') or {}
                identity = entry.get('presence_event_identity')
                own = bool(identity) and metadata.get('presence_event_identity') == identity
                if metadata.get('wake_cause') == 'focus' and own and task.get('execution_owner'):
                    facts['attention'] = {'decision': 'focus_started'}
                if own and _ran_again_on_standard(_answering_work(reads, root, entry['task_id'], task, identity)):
                    # The work this row opened ran again on Standard (``mark_standard_retry``), live or ended: the
                    # owner's reading on that work's one anchor, never on a reply no carrier ties to an attempt.
                    message['model_execution'] = {**(message.get('model_execution') or {}), 'standard_retry': True}
        message['place_history'] = facts

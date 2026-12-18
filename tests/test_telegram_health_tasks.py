import importlib.util, json, sys, time, types
from pathlib import Path


def _load_plugin():
    root = Path(__file__).resolve().parents[1] / "skills" / "telegram"
    pkg = types.ModuleType("tg_ht_test"); pkg.__path__ = [str(root)]
    sys.modules["tg_ht_test"] = pkg
    spec = importlib.util.spec_from_file_location("tg_ht_test.plugin", root / "plugin.py")
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m); return m


def _api_with_data(tmp_path):
    data = tmp_path / "data"
    sd = data / "state" / "skills" / "telegram-bridge"
    sd.mkdir(parents=True)
    (data / "logs").mkdir(parents=True, exist_ok=True)

    class A:
        def get_state_dir(self): return str(sd)
        def get_settings(self, keys): return {}
        def log(self, *a, **k): pass
    return A(), data


def test_health_snapshot(tmp_path):
    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    (data / "state" / "queue_snapshot.json").write_text(
        json.dumps({"running_count": 2, "pending_count": 3, "running": [], "pending": [], "worker_total": 3}), encoding="utf-8")
    txt = plugin._collect_health(api, "en")
    assert "RUNNING 2" in txt and "PENDING 3" in txt
    assert "Workers: 3" in txt
    assert "clean" in txt          # no supervisor.jsonl → no incidents
    assert "Disk" in txt


def test_health_counts_the_workers_the_certificate_names(tmp_path):
    """The pool's counts ride ``queue.alive`` (``queue_publication._certify``): the document keeps those of its own
    write, and the health line shows the certified ones while the certificate names that document."""
    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    (data / "state" / "queue_snapshot.json").write_text(json.dumps(
        {"generation": "g", "running": [], "pending": [], "worker_total": 3, "lane_carrier_total": 1}), encoding="utf-8")
    alive = data / "state" / "queue.alive"
    for generation, shown in (("g", "Workers: 2"), ("older", "Workers: 4")):
        alive.write_text(json.dumps({"generation": generation, "ts": "2026-11-15T20:00:00+00:00", "heartbeats": {},
                                     "pool": {"worker_total": 1, "lane_carrier_total": 1}}), encoding="utf-8")
        assert shown in plugin._collect_health(api, "en")


def test_health_says_an_unmeasured_pool_is_not_observed_never_zero(tmp_path):
    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    snapshot = data / "state" / "queue_snapshot.json"
    for document in ({"running": [], "pending": [], "pool_observation_status": "unknown", "worker_total": None},
                     # the earlier publisher's failure form: zeros beside an unknown disablement
                     {"running": [], "pending": [], "worker_total": 0, "worker_pool_disabled_reason": "unknown"}):
        snapshot.write_text(json.dumps(document), encoding="utf-8")
        txt = plugin._collect_health(api, "en")
        assert "Workers: not observed" in txt and "Workers: 0" not in txt


def test_health_degrades_when_files_missing(tmp_path):
    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    # no queue/worker files at all → must not raise; a lost document is unknown, never two zeros
    txt = plugin._collect_health(api, "ru")
    assert "Queue: unknown" in txt and "RUNNING 0" not in txt
    (data / "state" / "queue_snapshot.json").write_text(json.dumps({"running": [], "pending": []}), encoding="utf-8")
    assert "Queue: RUNNING 0 · PENDING 0" in plugin._collect_health(api, "ru")  # a read, empty document


def test_health_discloses_when_incident_tail_omits_prefix(tmp_path, monkeypatch):
    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    api, data = _api_with_data(tmp_path)
    monkeypatch.setattr(health, "_SUPERVISOR_TAIL_BYTES", 120)
    log = data / "logs" / "supervisor.jsonl"
    rows = [
        {"ts": "2020-01-01T00:00:00Z", "type": "unrelated", "padding": "x" * 80},
        {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "type": "unrelated"},
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    txt = plugin._collect_health(api, "en")

    assert "clean" not in txt
    assert "none in bounded tail" in txt
    assert "earlier coverage may be incomplete" in txt
    # Another language reads the same English rows through the install's translation memory.
    from ouroboros import i18n_memory as memory

    plugin.telegram_i18n.configure(data)
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    memory.update_memory(data, "ru", lambda doc: (memory.apply_generated(doc, {
        "code:tg.health.tail_none": {"text": "в ограниченном хвосте не найдено"},
        "code:tg.health.tail_limited": {"text": "ранняя часть периода может быть неполной"},
    }, model="test"), doc)[1], create=True)
    ru = plugin._collect_health(api, "ru")
    assert "clean" not in ru and "чисто" not in ru
    assert "в ограниченном хвосте не найдено" in ru
    assert "ранняя часть периода может быть неполной" in ru
    assert "Incidents (1h)" in ru, "a row the memory lacks stays English"
    plugin.telegram_i18n.configure(None)


def _works(*works, complete=True):
    return {"works": list(works), "works_complete": complete}


def test_tasks_list_the_windows_works_and_an_unread_projection_is_unknown(tmp_path):
    """The Tasks panel lists the server's ``/api/state`` works with the window's words and the server's reasons;
    a body that could not be read, or an incomplete projection, is unknown, never idle; the queue file is not read."""
    _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    assert "unknown" in health._collect_tasks_text({}, "en") and "idle" not in health._collect_tasks_text({}, "en")
    partial = _works({"name": "Report", "activity": "working"}, complete=False)
    assert "unknown" in health._collect_tasks_text(partial, "en") and "Report" not in health._collect_tasks_text(partial, "en")
    assert "idle" in health._collect_tasks_text(_works(), "en")
    txt = health._collect_tasks_text(_works(
        {"name": "Report", "activity": "working", "transition": "none", "because": []},
        {"name": "Migration", "activity": "paused", "because": [{"code": "paused_by_owner", "text": "You paused it"}]},
        {"name": "Survey", "activity": "waiting", "turn": [{"kind": "question"}],
         "because": [{"code": "owner_answer", "text": "Waiting for your answer"}]},
        {"name": "Digest", "activity": "queued", "because": [{"code": "queued", "text": ""}]}), "en")
    lines = txt.splitlines()
    assert lines[0] == "🟡 Report — Working"
    assert lines[1] == "⏸ Migration — Paused: You paused it"
    assert lines[2] == "❓ Survey — Waiting for your answer"  # the word is not said again as its reason
    assert lines[3] == "⏳ Digest — Queued"
    other = health._collect_tasks_text(_works({"name": "Survey", "activity": "waiting", "turn": [{"kind": "question"}],
                                               "because": [{"code": "model_wait", "text": "Waiting for the model "
                                                                    "to become available"}]}), "en")
    assert other == "❓ Survey — Waiting for your answer: Waiting for the model to become available"
    import inspect
    assert "queue_snapshot" not in inspect.getsource(health._collect_tasks_text)


def test_tasks_say_the_windows_translated_chip_word_from_its_catalogue_key(tmp_path, monkeypatch):
    """Another language reads the chip word from the same catalogue entry the window reads (``code:task.chip.*``),
    the reason by its text; a word the memory lacks stays English."""
    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    from ouroboros import i18n_memory as memory

    plugin.telegram_i18n.configure(tmp_path)
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    memory.update_memory(tmp_path, "ru", lambda doc: (memory.apply_generated(doc, {
        "code:task.chip.paused": {"text": "На паузе"},
        "code:work.because.paused_by_owner": {"text": "Вы поставили на паузу"},
        "Spending limit reached": {"text": "Достигнут лимит трат"}}, model="test"), doc)[1], create=True)
    try:
        txt = health._collect_tasks_text(_works(
            {"name": "Migration", "activity": "paused", "because": [{"code": "paused_by_owner", "text": "You paused it"}]},
            {"name": "Report", "activity": "paused",
             "because": [{"code": "spending_limit", "text": "Spending limit reached"}]},
            {"name": "Digest", "activity": "queued"}), "ru")
        # by its code when the catalogue has it; else by its text; a word the memory lacks stays English
        assert txt.splitlines() == ["⏸ Migration — На паузе: Вы поставили на паузу",
                                    "⏸ Report — На паузе: Достигнут лимит трат", "⏳ Digest — Queued"]
        # a reason the catalogue prints as the word itself is not said again; a distinct one stays
        same = tmp_path / "same"
        plugin.telegram_i18n.configure(same)
        memory.update_memory(same, "ru", lambda doc: (memory.apply_generated(doc, {
            "code:task.chip.paused": {"text": "На паузе"},
            "code:work.because.paused_by_owner": {"text": "на паузе "},
            "Spending limit reached": {"text": "Достигнут лимит трат"}}, model="test"), doc)[1], create=True)
        txt = health._collect_tasks_text(_works(
            {"name": "Отчёт", "activity": "paused", "because": [{"code": "paused_by_owner", "text": "You paused it"}]},
            {"name": "Report", "activity": "paused",
             "because": [{"code": "spending_limit", "text": "Spending limit reached"}]}), "ru")
        assert txt.splitlines() == ["⏸ Отчёт — На паузе", "⏸ Report — На паузе: Достигнут лимит трат"]
    finally:
        plugin.telegram_i18n.configure(None)


_NAMES = ("Atlas *Nine*", "Harbor_Seven_")  # work names two sleeps and two queued works wait on, with literal marks
_AT = "2031-02-03T04:05:06+00:00"
_PRIVATE = ("asked for quiet tonight", "2031-01-01T10:00:00+00:00")  # a Pause's own words and the time of a silence
_TECH = "The task will continue automatically when it can read its spending record."
_RU = {"Sleeping until {what}": "Спит до события: {what}", "{a} or {b}": "{a} или {b}",
       "“{name}” finishes": "завершится «{name}»", "behind “{name}”": "после «{name}»",
       "{count} subagents still working": "Помощников в работе: {count}", "a message arrives": "придёт сообщение",
       "You paused it": "Вы поставили на паузу", "No recorded progress": "Нет записанного продвижения",
       "Waiting for {name}'s answer": "Ждёт ответа от {name}", "Deadline expired": "Срок истёк",
       "Waiting for the linked Ouroboros's answer": "Ждёт ответа связанного Уробороса",
       "Waiting for task scope verification": "Ждёт проверки области задачи",
       "Waiting for Project verification": "Ждёт проверки Project",
       "Waiting: previous run unconfirmed": "Ждёт: прошлый запуск не подтверждён", "RUNNING": "ИДЁТ", "PENDING": "ЖДУТ",
       _TECH: "Продолжит сама, когда прочитает свою запись расходов", "After a technical problem": "После сбоя",
       "Waiting": "Ожидание", "Queued": "В очереди", "Paused": "На паузе", "Working": "Работает", "📋 Tasks": "📋 Задачи"}


def _q(name):
    """A work's name inside the server's English sentence (``work_status.isolated``)."""
    return f"“⁨{name}⁩”"


def _bridge_in_russian(plugin, monkeypatch, root):
    """The bridge over an empty Russian memory, and the one translation worker, which runs only when a test runs it."""
    from ouroboros import i18n_memory as memory
    from ouroboros import ui_translation as gen

    i18n = plugin.telegram_i18n
    monkeypatch.setattr(i18n, "_DRIVE_ROOT", Path(root))
    monkeypatch.setattr(i18n, "_REPORTED", {})
    worker = gen._Worker()
    worker.thread = types.SimpleNamespace(is_alive=lambda: True)  # no thread starts: ``_run_worker`` is its loop
    monkeypatch.setattr(gen, "_WORKER", worker)
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    memory.update_memory(Path(root), "ru", lambda doc: None, create=True,
                         plural_select={"map": {str(n): "one" if n % 10 == 1 and n != 11 else "few" if n % 10 in (2, 3, 4)
                                                and n not in (12, 13, 14) else "many" for n in range(101)}, "period": 100})
    return worker


def _queued(root):
    from ouroboros import i18n_memory as memory

    path = memory.pending_path(Path(root), "ru")
    return json.loads(path.read_text(encoding="utf-8"))["items"] if path.exists() else {}


def _run_worker(monkeypatch, worker):
    """What was asked of the worker, through its real loop and queue; only the model call is replaced. Returns the
    requests the model was sent and the frames open windows were."""
    from ouroboros import ui_translation as gen

    sent, frames = [], []

    class Model:
        def chat(self, **kwargs):
            sent.append(kwargs["messages"][-1]["content"])
            rows = json.loads(sent[-1].split("\n", 1)[1])
            answers = [{"id": row["id"], "text": _RU.get(row["text"], row["text"])} for row in rows]
            return ({"content": json.dumps({"translations": answers}, ensure_ascii=False)},
                    {"response_finish_reason": "stop"})

    monkeypatch.setattr(gen, "_light_route", lambda: ("fake/light", False, True))
    monkeypatch.setattr(gen, "_timeout_sec", lambda: 30.0)
    monkeypatch.setattr(gen, "_broadcast", lambda frame: frames.append(frame) or True)
    worker.client_factory, held = Model, worker.thread
    worker._run()
    worker.thread = held
    assert worker.status["state"] == "idle", worker.status
    return sent, frames


def _presser(plugin, monkeypatch, api, state):
    """Presses a panel button through the real callback handler; returns the panels, toasts and parse modes sent."""
    import asyncio

    async def read_state(_api):
        return state

    monkeypatch.setattr(plugin, "_load_runtime_state", read_state)

    def press(data):
        sent = types.SimpleNamespace(panel="", toast=None, mode="HTML")

        class Telegram:
            async def answer_callback_query(self, _id, text=None):
                sent.toast = text

            async def edit_message_text_with_inline_keyboard(self, _chat, _message, text, _keyboard, parse_mode="HTML"):
                sent.panel, sent.mode = text, parse_mode
                return True

        update = {"callback_query": {"id": "cb", "data": data, "from": {"id": 4242},
                                     "message": {"message_id": 7, "chat": {"id": 4242}}}}
        assert asyncio.run(plugin._handle_poll_callback(api, Telegram(), update, "4242", plugin._COMMAND_MODE_FULL,
                                                        "ru", lambda: None, panels=plugin.telegram_mind.PanelSession())) == "ru"
        return sent
    return press


def _reasons():
    """First reasons as the server composes them, with what must stay on this machine inside them."""
    from ouroboros.gateway import work_status as ws
    from ouroboros.project_admission import project_hold_fact

    names = {"t1": _NAMES[0], "t2": _NAMES[1]}

    def classified(**row):
        row = {"activity_id": "w", "phase": "working", "kind": "managed_task", "chat_id": 1, "task_attempt": 1, **row}
        return ws.classify_member(row)["reasons"][0]

    def peer(sender):
        return classified(owner_wait={"state": "waiting", "task_attempt": 1, "peer_question": {"sender": sender}})

    def hold(reason, **task):
        return classified(phase="queued", project_admission_hold=project_hold_fact(
            {"_project_admission_restore_hold": {"reason": reason}, **task}))

    return [
        # A task wait on one named child (its terminal, or any message): a sleep's own named task would also write.
        *(ws.sleep_reason({"tasks": [tid], "any_mail": True, "task_wait": {"mode": "any_terminal"}}, names) for tid in ("t1", "t2")),
        ws.sleep_reason({"wake_at": _AT}, {}), ws.queued_reason({"task_id": "t1", "lane": "project"}, names),
        ws.queued_reason({"task_id": "t2", "lane": "project"}, names), ws.reason("helpers_running", count=21),
        {**ws.reason("paused_by_owner"), "by": {"actor": "owner", "text": _PRIVATE[0]}},
        {"code": "paused_by_owner", "text": f"You paused it: {_PRIVATE[0]}"}, ws.reason("no_progress", since=_PRIVATE[1]),
        peer("Mira {name}"), peer(""), hold("project_routing_fence_lookup_failed"), hold("project_dispatch_unconfirmed"),
        {"code": "deadline_expired", "text": "Deadline expired"}, {"code": "technical_pause", "text": _TECH},
        {"code": "technical_pause", "text": "Mira said to stop here"}, {"code": "x_new", "text": "Something Mira wrote"}]


def test_the_three_panel_presses_translate_frames_once_and_keep_names_here(tmp_path, monkeypatch):
    """#3889/#3992 through the real callbacks (Status, its Refresh, Tasks). Cold: the server's English with each work's
    own name; what the panels lack is asked for by key and template in one request, and nothing else that waits is taken.
    Translated: the same frame with each name, count and time put back here. A warm press writes and wakes nothing.
    A window that asks for the same words later has them without a second purchase."""
    from ouroboros import i18n_memory as memory
    from ouroboros import ui_translation as gen

    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    worker = _bridge_in_russian(plugin, monkeypatch, data)
    memory.record_missing(data, "ru", [{"key": "A window label", "context": {"role": "button"}}])
    (data / "state" / "queue_snapshot.json").write_text(json.dumps({"running": [], "pending": []}), encoding="utf-8")
    press = _presser(plugin, monkeypatch, api, _works())
    state = [{"name": f"w{i}", "activity": "waiting", "because": [reason]} for i, reason in enumerate(_reasons())]

    def reasons_shown():  # the panel lists twelve works: read the list in two presses
        shown = []
        for part in (state[:8], state[8:]):
            sent = _presser(plugin, monkeypatch, api, _works(*part))("nav:tasks")
            assert sent.mode == ""  # plain text: a name's * and _ stay as written
            shown += [line.split(": ", 1)[1] for line in sent.panel.splitlines()[2:]]
        return shown

    assert reasons_shown() == [
        f"Sleeping until {_q(_NAMES[0])} finishes or a message arrives",
        f"Sleeping until {_q(_NAMES[1])} finishes or a message arrives", f"Sleeping until {_AT}",
        f"behind {_q(_NAMES[0])}", f"behind {_q(_NAMES[1])}", "21 subagents still working", "You paused it",
        "You paused it", "No recorded progress", "Waiting for Mira {name}'s answer",
        "Waiting for the linked Ouroboros's answer", "Waiting for Project verification",
        "Waiting: previous run unconfirmed", "Deadline expired", _TECH, "After a technical problem",
        "Something Mira wrote"]
    cold, refresh = press("nav:status"), press("cmd_act:update_status")
    assert "RUNNING 0 · PENDING 0" in cold.panel and cold.panel == refresh.panel and refresh.toast
    queued = _queued(data)
    assert {"Sleeping until {what}", "{a} or {b}", "“{name}” finishes", "behind “{name}”", "Waiting for {name}'s answer",
            "{count} subagents still working", "code:work.sleep.mail", "code:work.because.paused_by_owner",
            "code:task.status.deadline_expired", "code:task.chip.waiting", "code:tg.health.running",
            "Waiting for Project verification", "Waiting: previous run unconfirmed",
            "Waiting for the linked Ouroboros's answer", _TECH} <= set(queued)
    assert "code:tg.menu.budget_unbounded" not in queued  # a word the panel did not show
    # a code the window says several sentences by is never written for one of them
    assert not {"code:work.because.project_admission", "code:work.because.peer_answer"} & set(queued)
    assert queued["behind “{name}”"]["context"] == {"source": "behind “{name}”", "params": ["name"], "role": "telegram"}
    assert not worker.due and set(worker.asked["ru"]) == set(queued) - {"A window label"}

    private = ("Atlas", "Harbor", "Mira", "21 subagents", _AT, *_PRIVATE)
    (sent,), frames = _run_worker(monkeypatch, worker)
    assert not [word for word in private if word in sent or word in json.dumps(queued, ensure_ascii=False)]
    assert frames == [] and list(_queued(data)) == ["A window label"] and "A window label" not in sent
    assert reasons_shown() == [
        f"Спит до события: завершится «⁨{_NAMES[0]}⁩» или придёт сообщение",
        f"Спит до события: завершится «⁨{_NAMES[1]}⁩» или придёт сообщение", f"Спит до события: {_AT}",
        f"после «⁨{_NAMES[0]}⁩»", f"после «⁨{_NAMES[1]}⁩»", "Помощников в работе: 21",
        "Вы поставили на паузу", "Вы поставили на паузу", "Нет записанного продвижения", "Ждёт ответа от Mira {name}",
        "Ждёт ответа связанного Уробороса", "Ждёт проверки Project", "Ждёт: прошлый запуск не подтверждён",
        "Срок истёк", _RU[_TECH], "После сбоя", "Something Mira wrote"]
    waiting = memory.pending_path(data, "ru")
    before = waiting.read_bytes()
    assert "ИДЁТ 0 · ЖДУТ 0" in press("nav:status").panel and press("cmd_act:update_status").panel
    assert waiting.read_bytes() == before and not worker.wake.is_set()

    memory.record_missing(data, "ru", [{"key": "code:work.because.paused_by_owner", "context": {"source": "You paused it"}},
                                       {"key": _TECH, "context": {"role": "host-text"}}])
    gen.on_language_event("missing", data, "ru")
    (sent,), frames = _run_worker(monkeypatch, worker)
    assert [row["text"] for row in json.loads(sent.split("\n", 1)[1])] == ["A window label"]
    assert [frame["type"] for frame in frames] == ["ui_i18n_updated"] and _queued(data) == {}


def test_a_panel_asks_again_for_what_a_full_or_failing_queue_did_not_take(tmp_path, monkeypatch):
    from ouroboros import i18n_memory as memory

    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    worker = _bridge_in_russian(plugin, monkeypatch, data)
    press = _presser(plugin, monkeypatch, api, _works({"name": "a", "activity": "paused"}, {"name": "b", "activity": "paused"}))
    real, writes = memory.record_missing, []

    def record(root, tag, items, **kind):
        writes.append([item["key"] for item in items])
        if len(writes) == 1:
            raise OSError("disk full")
        return real(root, tag, items, **kind)

    monkeypatch.setattr(memory, "record_missing", record)
    monkeypatch.setattr(memory, "MAX_PENDING", 0)
    for _ in range(2):  # the write failed, then the queue was full: the panel itself was shown both times
        assert "a — Paused" in press("nav:tasks").panel and _queued(data) == {} and not worker.wake.is_set()
    monkeypatch.setattr(memory, "MAX_PENDING", 100)
    press("nav:tasks")
    assert len(writes) == 3 and writes[0].count("code:task.chip.paused") == 1  # one write a press, each key once
    assert "code:task.chip.paused" in _queued(data) and "code:task.chip.paused" in worker.asked["ru"]


def test_a_recorded_plural_form_and_a_persons_wording_are_kept(tmp_path, monkeypatch):
    """The count picks the form the memory recorded (2, 5, 21). An owner's or an import's wording holds whatever its
    English says now, an empty one too; a generated one only for the English it translated. One missing word leaves the
    whole English sentence."""
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway import work_status as ws

    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    _bridge_in_russian(plugin, monkeypatch, tmp_path)

    def shown(reason, activity="waiting"):
        return health._collect_tasks_text(_works({"name": "w", "activity": activity, "because": [reason]}), "ru")

    def seed(doc):
        memory.apply_import(doc, {"entries": {
            "code:task.chip.waiting": {"text": "Ждёт"}, "code:task.chip.paused": {"text": ""},
            "{count} subagents still working": {"forms": {"one": "{count} помощник", "few": "{count} помощника",
                                                          "many": "{count} помощников"}},
            "code:work.because.paused_by_owner": {"text": ""}, "code:work.because.after_panic": {"text": "Паника"}}})
        memory.apply_generated(doc, {"code:work.because.model_wait": {"text": "Старые слова"},
                                     "code:work.because.project_admission": {"text": "Ждёт проверки области"},
                                     "Sleeping until {what}": {"text": "Спит: {what}"}}, model="t",
                               sources={"code:work.because.model_wait": "Waiting for a model",
                                        "code:work.because.project_admission": "Waiting for task scope verification"})
        memory.set_owner_entry(doc, "3 subagents still working", {"text": "Трое ещё работают"})
        return doc

    memory.update_memory(tmp_path, "ru", seed)
    assert [shown(ws.reason("helpers_running", count=n)) for n in (2, 5, 21, 3)] == [
        "⏳ w — Ждёт: 2 помощника", "⏳ w — Ждёт: 5 помощников", "⏳ w — Ждёт: 21 помощник", "⏳ w — Ждёт: Трое ещё работают"]
    assert shown(ws.reason("paused_by_owner")) == "⏳ w — Ждёт" and shown(ws.reason("after_panic"), "paused") == "⏸ w — Паника"
    assert shown(ws.reason("model_wait")) == "⏳ w — Ждёт: Waiting for the model to become available"
    assert _queued(tmp_path)["code:work.because.model_wait"]["context"]["stale"] is True
    hold = ws.reason("project_admission")
    assert shown(hold) == "⏳ w — Ждёт: Waiting for Project verification"
    assert shown({**hold, "text": "Waiting for task scope verification"}) == "⏳ w — Ждёт: Ждёт проверки области"
    assert shown(ws.sleep_reason({"any_mail": True}, {})) == "⏳ w — Ждёт: Sleeping until a message arrives"


def test_a_persons_or_an_imports_wording_of_the_exact_sentence_holds_before_and_after_generation(tmp_path, monkeypatch):
    """An owner's or an import's wording of the server's exact sentence, an empty one too, holds over the generator's
    entry of its parts, before the generator wrote one and after; a code the same hand wrote holds, as the window says
    it. A held wording asks for nothing, and no request carries a work's name."""
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway import work_status as ws

    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    _bridge_in_russian(plugin, monkeypatch, data)
    behind = ws.queued_reason({"task_id": "t1", "lane": "project"}, {"t1": "Atlas"})
    rendered = behind["text"]
    assert rendered == f"behind {_q('Atlas')}"
    press = _presser(plugin, monkeypatch, api, _works(
        {"name": "late", "activity": "paused", "because": [{"code": "deadline_expired", "text": "Deadline expired"}]},
        {"name": "next", "activity": "queued", "because": [behind]}))

    def shown():
        return press("nav:tasks").panel.splitlines()[2:]

    def write(change):
        memory.update_memory(data, "ru", lambda doc: (change(doc), doc)[1])

    write(lambda doc: (memory.set_owner_entry(doc, "Deadline expired", {"text": "Срок вышел"}),
                       memory.apply_import(doc, {"entries": {rendered: {"text": "за Атласом"}}})))
    assert shown() == ["⏸ late — Paused: Срок вышел", "⏳ next — Queued: за Атласом"]
    write(lambda doc: memory.apply_generated(doc, {"code:task.status.deadline_expired": {"text": "Истёк срок"},
                                                   "behind “{name}”": {"text": "после «{name}»"}}, model="t",
                                           sources={"code:task.status.deadline_expired": "Deadline expired"}))
    assert shown() == ["⏸ late — Paused: Срок вышел", "⏳ next — Queued: за Атласом"]
    write(lambda doc: (memory.set_owner_entry(doc, "Deadline expired", {"text": ""}),
                       memory.apply_import(doc, {"entries": {rendered: {"text": ""}, "behind “{name}”": {"text": "за «{name}»"}}})))
    assert shown() == ["⏸ late — Paused", "⏳ next — Queued"], "an empty wording holds, over a template by the same hand"
    write(lambda doc: memory.set_owner_entry(doc, "code:task.status.deadline_expired",
                                             {"text": "Срок по коду", "source": "Deadline expired"}))
    assert shown()[0] == "⏸ late — Paused: Срок по коду"
    queued = _queued(data)
    assert not {"code:task.status.deadline_expired", "behind “{name}”", rendered} & set(queued)
    assert "Atlas" not in json.dumps(queued, ensure_ascii=False)


def test_status_and_its_refresh_keep_every_line_under_a_title_whose_slot_is_escaped(tmp_path, monkeypatch):
    """An older dictionary may contain an escaped slot that a new import would reject.
    Status and Refresh must still show the budget, works and queue under the English title."""
    from ouroboros import i18n_memory as memory

    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    _bridge_in_russian(plugin, monkeypatch, data)
    (data / "state" / "queue_snapshot.json").write_text(json.dumps(
        {"running_count": 1, "pending_count": 2, "running": [], "pending": []}), encoding="utf-8")
    press = _presser(plugin, monkeypatch, api, {**_works({"name": "a", "activity": "paused"}),
                                                "spent_usd": 1.5, "budget_limit": 10})
    english = plugin._LOCALIZED_TEXTS.en["metrics_title"]
    escaped = "📊 Метрики\n\n{{info_text}}\n---"
    for entry, title in (({"text": escaped}, "📊 **Ouroboros live metrics**\n\n"),
                         ({"forms": {"other": escaped}}, "📊 **Ouroboros live metrics**\n\n"),
                         ({"text": "📊 Метрики\n\n{info_text}\n---"}, "📊 Метрики\n\n")):
        key = "code:tg.menu.metrics_title"
        recorded = {**entry, "source": english, "provenance": "imported"}
        memory.update_memory(data, "ru", lambda doc: {**doc, "entries": {key: recorded}})
        assert plugin._LOCALIZED_TEXTS["ru"]["metrics_title"] == (
            entry["text"] if "text" in entry else entry["forms"]["other"])
        for sent in (press("nav:status"), press("cmd_act:update_status")):
            assert sent.panel.startswith(title) and sent.panel.endswith("\n---") and "{info_text}" not in sent.panel
            assert "Spent: `$1.5000`" in sent.panel and "Remaining: `$8.5000`" in sent.panel
            assert "1 Paused · Queue: RUNNING 1 · PENDING 2" in sent.panel


def test_the_status_panel_says_a_missing_value_in_the_install_language(tmp_path, monkeypatch):
    import asyncio

    from ouroboros import i18n_memory as memory

    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    _bridge_in_russian(plugin, monkeypatch, data)
    memory.update_memory(data, "ru", lambda doc: (memory.apply_generated(doc, {
        "code:tg.menu.unavailable": {"text": "нет данных"}}, model="t"), doc)[1])
    _presser(plugin, monkeypatch, api, {})
    text = asyncio.run(plugin._compile_status_text(api, "ru"))
    assert text.count("нет данных") == 5 and "unavailable" not in text  # branch, background, spent, limit, remaining


def test_health_queue_line_says_the_windows_works_and_unknown_when_unread(tmp_path):
    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    (data / "state" / "queue_snapshot.json").write_text(
        json.dumps({"running_count": 0, "pending_count": 1, "running": [], "pending": []}), encoding="utf-8")
    assert "Works: ❔ unknown · Queue: RUNNING 0 · PENDING 1" in plugin._collect_health(api, "en", {})
    assert "Works: 🟢 idle" in plugin._collect_health(api, "en", _works())
    paused = _works({"name": "a", "activity": "paused"}, {"name": "b", "activity": "paused"},
                    {"name": "c", "activity": "waiting"})
    assert "Works: 🟡 2 Paused · 1 Waiting · Queue: RUNNING 0 · PENDING 1" in plugin._collect_health(api, "en", paused)


def test_tasks_panel_builds(tmp_path, monkeypatch):
    plugin = _load_plugin()

    header, kb = plugin._build_menu_tasks({}, "safe_commands", "")
    assert header.startswith("📋 Tasks")
    assert kb[-1][0]["callback_data"] == "nav:menu"
    from ouroboros import i18n_memory as memory

    plugin.telegram_i18n.configure(tmp_path)
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    memory.update_memory(tmp_path, "ru", lambda doc: (memory.apply_generated(doc, {
        "code:tg.menu.tasks_title": {"text": "📋 Задачи"}}, model="test"), doc)[1], create=True)
    header, kb = plugin._build_menu_tasks({}, "safe_commands", "ru")
    assert "Задачи" in header
    plugin.telegram_i18n.configure(None)




def test_default_command_mode_is_full():
    src = (Path(__file__).resolve().parents[1] / "skills" / "telegram" / "plugin.py").read_text(encoding="utf-8")
    # the command-mode default fallback is full_access (not strict)
    assert 'TELEGRAM_COMMAND_MODE") or _COMMAND_MODE_FULL' in src
    assert 'TELEGRAM_COMMAND_MODE") or _COMMAND_MODE_STRICT' not in src


def test_a_correspondents_presence_turn_is_neither_counted_nor_listed_as_the_owners(tmp_path):
    """02.11 (``99fee149788``): a place's Presence turn is not the owner's work. The RUNNING count, the Status
    line's words and the Tasks list leave it out by its recorded fact; the owner's works stay listed."""
    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    api, data = _api_with_data(tmp_path)
    running = [
        {"id": "owner-turn", "type": "task", "task": {"_execution_owner": {"kind": "direct", "lane": "conversation"}}},
        {"id": "project-work", "type": "task", "task": {"_execution_owner": {"kind": "pooled", "lane": "project"}}},
        {"id": "presence-1", "type": "presence",
         "task": {"_presence_turn": True, "_execution_owner": {"kind": "presence", "lane": "conversation"}}},
    ]
    (data / "state" / "queue_snapshot.json").write_text(json.dumps(
        {"running_count": 3, "pending_count": 0, "running": running, "pending": []}), encoding="utf-8")
    assert "RUNNING 2" in plugin._collect_health(api, "en")
    state = _works({"name": "Reply to Anna", "activity": "working", "place_turn": True},
                   {"name": "Owner turn", "activity": "working"}, {"name": "Project work", "activity": "paused"})
    txt = health._collect_tasks_text(state, "en")
    assert "Owner turn" in txt and "Project work" in txt and "Reply to Anna" not in txt
    assert "Works: 🟡 1 Working · 1 Paused" in plugin._collect_health(api, "en", state)
    only_place = _works({"name": "Reply to Anna", "activity": "working", "place_turn": True})
    assert "idle" in health._collect_tasks_text(only_place, "en")


def test_the_tasks_page_stays_within_telegrams_limit_with_its_header(tmp_path, monkeypatch):
    """Telegram drops a message longer than 4096 UTF-16 code units whole: the page with its header and the ``… +N``
    line stays within it, for any title and astral names; a page that fits keeps every line."""
    from ouroboros import i18n_memory as memory

    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    units = health._units
    few = _works(*({"name": f"Work {i}", "activity": "working"} for i in range(3)))
    header, _ = plugin._build_menu_tasks(few, "safe_commands", "")
    assert units(header) < 4096 and header.count("— Working") == 3 and "… +" not in header
    long = _works(*({"name": f"{i} " + "名" * 400, "activity": "paused",
                     "because": [{"code": "paused_by_owner", "text": "You paused it"}]} for i in range(12)))
    header, _ = plugin._build_menu_tasks(long, "safe_commands", "")
    assert units(header) <= 4096 and header.rstrip().splitlines()[-1].startswith("… +")
    one = _works({"name": "x" * 5000, "activity": "working"})
    header, _ = plugin._build_menu_tasks(one, "safe_commands", "")
    assert units(header) <= 4096 and "…" in header
    astral = _works(*({"name": f"{i:02} " + "🌙" * 77, "activity": "waiting",
                       "because": [{"code": "model_wait", "text": "Waiting for the model " + "🌙" * 60}]}
                      for i in range(13)))
    header, _ = plugin._build_menu_tasks(astral, "safe_commands", "")
    assert units(header) <= 4096 and header.startswith("📋 Tasks\n\n") and header.splitlines()[-1].startswith("… +")
    # a translated title that leaves no room for the ``… +13`` line is cut itself; one that leaves it stays whole
    thirteen = _works(*({"name": str(i), "activity": "working"} for i in range(13)))
    for title, kept in (("📋" * 2044 + "T", True), ("📋" * 2045, False)):  # 4089 and 4090 units: just fits, one over
        store = tmp_path / str(len(title))
        plugin.telegram_i18n.configure(store)
        monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
        memory.update_memory(store, "ru", lambda doc: (memory.apply_import(doc, {"language": "ru", "entries": {
            "code:tg.menu.tasks_title": {"text": title}}}), doc)[1], create=True)  # an import takes a long one
        try:
            header, _ = plugin._build_menu_tasks(thirteen, "safe_commands", "ru")
        finally:
            plugin.telegram_i18n.configure(None)
        assert units(header) == 4096 and header.splitlines()[-1] == "… +13"
        assert header.startswith(title + "\n\n") is kept and (kept or header.split("\n")[0].endswith("…"))


def test_a_tasks_press_asks_only_for_the_words_its_page_shows(tmp_path, monkeypatch):
    """Telegram counts UTF-16 code units. A work the page leaves out asks for nothing, nor does what the one cut line
    loses, nor any work under a title that leaves the list only its ``… +N`` line; what the page shows asks as before."""
    from ouroboros import i18n_memory as memory

    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    api, data = _api_with_data(tmp_path)
    _bridge_in_russian(plugin, monkeypatch, data)
    paused = {"activity": "paused", "because": [{"code": "paused_by_owner", "text": "You paused it"}]}
    model = {"activity": "waiting", "because": [{"code": "model_wait", "text": "Waiting for the model to become available"}]}
    words = ("code:task.chip.paused", "code:work.because.paused_by_owner", "code:task.chip.waiting",
             "code:work.because.model_wait")

    def asked(state):
        memory.pending_path(data, "ru").unlink(missing_ok=True)
        panel = _presser(plugin, monkeypatch, api, state)("nav:tasks").panel
        assert health._units(panel) <= 4096
        return panel, [key for key in words if key in _queued(data)]

    # 4066 units of the first line leave no room for the second: its work is the ``… +1``
    panel, keys = asked(_works({"name": "🌙" * 2020, **paused}, {"name": "w2", **model}))
    assert panel.endswith(" — Paused: You paused it\n… +1") and keys == list(words[:2])
    # one line longer than the page: its word stays, its reason is cut whole
    panel, keys = asked(_works({"name": "🌙" * 2034, **paused}))
    assert panel.endswith(" — Paused:…") and keys == list(words[:1])
    memory.update_memory(data, "ru", lambda doc: (memory.apply_import(doc, {"entries": {
        "code:tg.menu.tasks_title": {"text": "📋" * 2044 + "T"}}}), doc)[1])
    panel, keys = asked(_works(*({"name": str(i), **(paused if i % 2 else model)} for i in range(13))))
    assert panel.endswith("T\n\n… +13") and keys == []


def test_a_cut_reason_asks_only_for_the_clauses_its_page_shows(tmp_path, monkeypatch):
    """A sleep's reason keeps its first words on the page and its clause is cut away whole. That clause asks
    for nothing and the words shown ask as before; with one character of the clause on the page, it asks too."""
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway import work_status as ws

    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    api, data = _api_with_data(tmp_path)
    _bridge_in_russian(plugin, monkeypatch, data)
    sleep = {"activity": "waiting", "because": [ws.sleep_reason({"any_mail": True}, {})]}
    words = ("code:task.chip.waiting", "Sleeping until {what}", "code:work.sleep.mail")
    # "📋 Tasks" and a blank line take 10 units; the one line is cut to 4080 and its "…", the reason 14 after the name
    for name, end, keys in ((4052, "Sleeping until…", words[:2]), (4050, "Sleeping until a…", words)):
        memory.pending_path(data, "ru").unlink(missing_ok=True)
        panel = _presser(plugin, monkeypatch, api, _works({"name": "w" * name, **sleep}))("nav:tasks").panel
        assert health._units(panel) <= 4096 and panel.endswith(" — Waiting: " + end)
        assert [key for key in words if key in _queued(data)] == list(keys)


def test_a_second_tasks_press_says_the_translated_start_of_a_reason_whose_cut_clause_it_lacks(tmp_path, monkeypatch):
    """#3889/#3992: the first press shows the English and asks only for what its cut line shows; once that is
    translated, the next press says the translated start though the cut-away clause is still missing, and asks for
    nothing. The cut is measured on the translation as laid out, in UTF-16 units: a translation that puts the missing
    clause first, or a cut that reaches its first letter, shows the English and asks for what it shows; a cut on the
    space before it does not. A line that fits stays English until every word is there; a warm one asks nothing."""
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway import work_status as ws

    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    api, data = _api_with_data(tmp_path)
    worker = _bridge_in_russian(plugin, monkeypatch, data)
    sleep = {"activity": "waiting", "because": [ws.sleep_reason({"any_mail": True}, {})]}
    words = ("code:task.chip.waiting", "Sleeping until {what}", "code:work.sleep.mail")

    def press(name):
        memory.pending_path(data, "ru").unlink(missing_ok=True)
        panel = _presser(plugin, monkeypatch, api, _works({"name": name, **sleep}))("nav:tasks").panel
        assert health._units(panel) <= 4096
        return panel, [key for key in words if key in _queued(data)]

    def generated(key, text):
        memory.update_memory(data, "ru", lambda doc: (
            memory.apply_generated(doc, {key: {"text": text}}, model="t"), doc)[1])

    panel, asked = press("w" * 4052)
    assert panel.endswith(" — Waiting: Sleeping until…") and asked == list(words[:2])
    sent, _ = _run_worker(monkeypatch, worker)
    assert len(sent) == 1
    panel, asked = press("w" * 4052)
    assert panel.endswith(" — Ожидание: Спит до собы…") and asked == []
    assert memory.pending_count(data, "ru") == 0 and _run_worker(monkeypatch, worker)[0] == []
    # two astral characters: two units each, one character each; the cut ends on the space, then on the clause
    panel, asked = press("🌙🌙" + "w" * 4043)
    assert panel.endswith(" — Ожидание: Спит до события: …") and asked == []
    panel, asked = press("🌙🌙" + "w" * 4042)
    assert panel.endswith(" — Ожидание: Sleeping until a m…") and asked == list(words[2:])
    generated("Sleeping until {what}", "{what} — так спит")  # the missing clause is said first: the English shows
    panel, asked = press("w" * 4052)
    assert panel.endswith(" — Ожидание: Sleeping unt…") and asked == []
    generated("Sleeping until {what}", "Спит до события: {what}")
    panel, asked = press("w" * 10)  # a line that fits keeps the English and asks for the clause it shows
    assert panel.endswith(" — Ожидание: Sleeping until a message arrives") and asked == list(words[2:])
    generated("code:work.sleep.mail", "придёт сообщение")
    panel, asked = press("w" * 4052)
    assert panel.endswith(" — Ожидание: Спит до собы…") and asked == []
    assert press("w" * 10)[0].endswith(" — Ожидание: Спит до события: придёт сообщение")
    assert memory.pending_count(data, "ru") == 0 and _run_worker(monkeypatch, worker)[0] == []


def test_an_exact_wording_standing_in_for_an_unfinished_template_asks_for_none_of_its_words(tmp_path, monkeypatch):
    """#3889/#3992: an import's wording of the whole sentence stands in while the owner's template for it still lacks
    its clauses. Whole or cut, an empty one too, the page never says those clauses and asks for none of them; a cut that
    keeps only the template's translated start says that start. A template with all its words is said, one by the
    import's own hand yields to the exact sentence, and without an exact wording the English asks as before."""
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway import work_status as ws

    plugin = _load_plugin()
    health = sys.modules["tg_ht_test.lib.telegram_health"]
    api, data = _api_with_data(tmp_path)
    _bridge_in_russian(plugin, monkeypatch, data)
    wait = ws.sleep_reason({"runs": ["r1"], "services": [{"service_id": "s1"}]}, {})
    sentence, imported = wait["text"], "Ожидание события: завершится запуск или остановится сервис"
    assert sentence == "Sleeping until its external run finishes or a service it started stops"
    words = ("code:task.chip.waiting", "Sleeping until {what}", "{a} or {b}", "code:work.sleep.run",
             "code:work.sleep.service")
    clauses = {"{a} or {b}": {"text": "{a} или {b}"},
               "code:work.sleep.run": {"text": "завершится запуск", "source": "its external run finishes"},
               "code:work.sleep.service": {"text": "остановится сервис", "source": "a service it started stops"}}

    def press(name):
        memory.pending_path(data, "ru").unlink(missing_ok=True)
        state = _works({"name": name, "activity": "waiting", "because": [wait]})
        panel = _presser(plugin, monkeypatch, api, state)("nav:tasks").panel
        assert health._units(panel) <= 4096
        return panel, [key for key in words if key in _queued(data)]

    def write(change):
        memory.update_memory(data, "ru", lambda doc: (change(doc), doc)[1])

    write(lambda doc: (memory.set_owner_entry(doc, "Sleeping until {what}", {"text": "Спит до {what}"}),
                       memory.apply_import(doc, {"entries": {sentence: {"text": imported}}})))
    # as in the tests above: the one cut line keeps 4080 characters, its reason from 14 after the name
    for name, end in ((4052, "Ожидание событ…"), (10, imported), (4058, "Спит до …")):
        panel, asked = press("w" * name)
        assert panel.endswith(" — Waiting: " + end) and asked == list(words[:1])
    write(lambda doc: memory.apply_import(doc, {"entries": {sentence: {"text": ""}}}))
    panel, asked = press("w" * 10)
    assert panel.splitlines()[-1] == "⏳ " + "w" * 10 + " — Waiting" and asked == list(words[:1])
    write(lambda doc: (memory.remove_owner_entry(doc, "Sleeping until {what}"), memory.apply_import(doc, {"entries": {
        sentence: {"text": imported}, "Sleeping until {what}": {"text": "Спит до {what}"}}})))
    panel, asked = press("w" * 4052)  # a template by the import's own hand yields to its exact sentence
    assert panel.endswith(" — Waiting: Ожидание событ…") and asked == list(words[:1])
    write(lambda doc: (memory.set_owner_entry(doc, "Sleeping until {what}", {"text": "Спит до {what}"}),
                       memory.apply_import(doc, {"entries": {sentence: {"text": imported}, **clauses}})))
    panel, asked = press("w" * 10)  # every word of the owner's template is there: it is said
    assert panel.endswith(" — Waiting: Спит до завершится запуск или остановится сервис") and asked == list(words[:1])
    write(lambda doc: memory.apply_import(doc, {"entries": {}}))  # no exact wording: the English asks as before
    panel, asked = press("w" * 10)
    assert panel.endswith(" — Waiting: " + sentence) and asked == [words[0], *words[2:]]
    panel, asked = press("w" * 4050)
    assert panel.endswith(" — Waiting: Sleeping until i…") and asked == [words[0], words[3]]


def test_an_emptied_title_over_an_emptied_line_says_english_and_one_emptied_row_is_kept(tmp_path, monkeypatch):
    """Telegram sends no blank message: a Tasks press whose title and only line someone emptied says the English idle
    or unknown line. An emptied title alone, or an emptied line alone, stays as that person left it."""
    from ouroboros import i18n_memory as memory

    plugin = _load_plugin()
    api, data = _api_with_data(tmp_path)
    _bridge_in_russian(plugin, monkeypatch, data)
    title, idle, unknown = "code:tg.menu.tasks_title", "code:tg.health.tasks_idle", "code:tg.health.tasks_unknown"

    def shown(rows, state):
        memory.update_memory(data, "ru", lambda doc: (memory.apply_import(doc, {"entries": {
            key: {"text": text} for key, text in rows.items()}}), doc)[1])
        return _presser(plugin, monkeypatch, api, state)("nav:tasks").panel

    assert shown({title: "", idle: "", unknown: ""}, _works()) == "🟢 idle — nothing running"
    assert shown({title: "", idle: "", unknown: ""}, {}) == "❔ unknown — the list of works could not be read"
    assert shown({title: "", idle: "🟢 пусто"}, _works()) == "🟢 пусто"
    assert shown({title: "", idle: ""}, _works({"name": "a", "activity": "paused"})) == "⏸ a — Paused"
    assert shown({title: "📋 Задачи", idle: ""}, _works()) == "📋 Задачи"


def test_an_older_core_without_the_renderer_leaves_the_panels_unknown_and_the_bridge_registering(tmp_path,
                                                                                                    monkeypatch):
    """A kept bridge copy over a core without ``said_works``: the plugin still loads and registers its supervised
    tasks and message subscriptions; only the panels say unknown."""
    import types as _types

    from tests.test_telegram_bridge_safety import FakeApi

    monkeypatch.setitem(sys.modules, "ouroboros.gateway.work_status", _types.ModuleType("ouroboros.gateway.work_status"))
    root = Path(__file__).resolve().parents[1] / "skills" / "telegram"
    pkg = _types.ModuleType("tg_old_core"); pkg.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, "tg_old_core", pkg)
    spec = importlib.util.spec_from_file_location("tg_old_core.plugin", root / "plugin.py")
    plugin = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, plugin)
    spec.loader.exec_module(plugin)  # a module-level import of the renderer would fail here
    health = sys.modules["tg_old_core.lib.telegram_health"]
    state = _works({"name": "Report", "activity": "working"})
    assert "unknown" in health._collect_tasks_text(state, "en")
    api_dir = tmp_path / "state"
    api_dir.mkdir()

    class Stop(Exception):
        pass

    class RegistrationApi(FakeApi):
        tasks, topics = [], []

        def register_supervised_task(self, name, *_a, **_k):
            self.tasks.append(name)

        def subscribe_event(self, topic, _handler):
            self.topics.append(topic)
            raise Stop

    api = RegistrationApi(api_dir)
    try:
        plugin.register(api)
    except Stop:
        pass
    assert {"poller", "notifier", "outbox"} <= set(api.tasks) and api.topics == ["chat.outbound"]
    for name in [key for key in sys.modules if key.startswith("tg_old_core")]:
        monkeypatch.delitem(sys.modules, name, raising=False)

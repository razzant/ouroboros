"""One serial, partial UI comparison. No full-lane or release verdict."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

HERE = Path(__file__).resolve()
ROOT = HERE.parent
SPEC = ROOT / "qa_ui_cases.json"
REPORT = ROOT / "report.json"
SHA = '4ef0792939633fb194600e5c12d7b3a72a744e4ba60778f6c8db670adfab367f'
SIDES = {'base': ('e1e8898fb672c960f955a2793a759e3f4b924def', 'fbb3698240b845cc27035f05b936c074dc85d000'), 'product': (None, 'b61b3d96d7813d1964dfe4c38cceb3ac05c9eb52')}
ENGINES = ("chromium", "webkit")
EXTRA = {'test_screen_extra.py': 'dd46e236f29939e28e02786cc2fd8eb8495a7a2057a2a02075fa690d9fee6e19', 'qa_room.py': '2e458846e36d75c4d51686fbc5772f0bcc36e46e4714bb3fd7ba416e921ae806', 'test_activity_stage.py': '4ab1402aa1b88188698b42a5ea1fca2f12027594bac1ec68a4c61d8be76dd7e3', 'test_inert.py': 'd2bd5f9e9b80f7de824027fa9086a18ec7a13d2f2f802891b58ef9041fbfd709', '2293-dom-inert.html': '8568a8e381511f9e1eec3835cb04e1b19da4f689b42f05edfc3822b4bd572f6c'}
OVERLAY = {".github/workflows/ui-qa-once.yml", "devtools/qa_ui.py", "devtools/qa_ui_cases.json", *("devtools/qa_extra/" + name for name in EXTRA)}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def git(*args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args],
        env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"},
        stderr=subprocess.DEVNULL, text=True,
    ).strip()


EXPECTED = Counter({('wide', 'chromium'): 21, ('wide', 'webkit'): 21,
                    ('wide', 'environment'): 14, ('own', 'chromium'): 16,
                    ('own', 'webkit'): 16, ('retry', 'chromium'): 1,
                    ('retry', 'webkit'): 1, ('inert', 'chromium'): 1,
                    ('inert', 'webkit'): 1})
EXTRA_PREFIX = 'devtools/qa_extra/'
UPDATES_ROW_CASE = 'test_the_updates_row_takes_the_headers_newer_check_once_updates_is_left'
FINAL_VIEWS = {
    'test_dashboard_rail_follows_panel_reads_without_visiting_settings': ('dashboard-answers', '#page-dashboard'),
    UPDATES_ROW_CASE: ('updates-closed-restart', '#page-dashboard .dashboard-rail'),
    'test_a_selected_model_name_outlives_a_read_that_moves_its_own_row_and_changes_its_cost': ('cost-selection', '#cost-by-model'),
    'test_a_selection_in_the_period_card_outlives_refresh_in_its_cache_writes_and_its_models': ('cost-period-selection', '.costs-period-models'),
    'test_activity_keeps_an_unchanged_schedule_name_selected_after_a_delayed_return_read': ('activity-selection', '[data-activity-section="schedules"]'),
    'test_failed_child_retry_keeps_addressed_report': ('retry-failed', '.chat-live-card[data-task-id="failed-retry-child"]'),
}


def cases(side, engine):
    raw = SPEC.read_bytes()
    need(sha256(raw).hexdigest() == SHA, 'selection_digest')
    data = json.loads(raw)
    need((data['baseline'], data['candidate_tree']) ==
         (SIDES['base'][0], SIDES['product'][1]), 'selection_subjects')
    for name, digest in EXTRA.items():
        path = ROOT / 'qa_extra' / name
        need(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == digest,
             'fixture_digest')
    rows = data['cases']
    need(Counter((r['group'], r['engine']) for r in rows) == EXPECTED, 'selection_counts')
    ids = [r['nodeid'] for r in rows]
    need(len(set(ids)) == 92 and all(re.fullmatch(
        r'(?:tests|devtools/qa_extra)/test_[a-z0-9_]+\.py::test_[a-z0-9_]+'
        r'(?:\[[a-zA-Z0-9_-]+\])?', n) for n in ids), 'selection_ids')
    return [r['nodeid'] for r in rows if r['engine'] in (engine, 'environment')
            and (side == 'product' or r['group'] == 'wide')]


def source_path(nodeid):
    name = nodeid.split('::', 1)[0]
    if name.startswith(EXTRA_PREFIX):
        return (ROOT / 'qa_extra' / Path(name).name).resolve()
    return (Path.cwd() / name).resolve()


def failure_facts(exc, locations):
    """Classify the phase without copying exception data; only preselected public sources have names here."""
    category = ('timeout' if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else
                'assertion' if isinstance(exc, AssertionError) else 'failure' if exc is not None else 'unknown')
    facts = {'category': category}
    tb = getattr(exc, '__traceback__', None)
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_globals.get('__name__') == 'pytest_timeout':
            facts['category'] = 'timeout'
        path = locations.get(Path(frame.f_code.co_filename).resolve())
        if path is not None:
            facts.update(path=path, line=tb.tb_lineno)
        tb = tb.tb_next
    return facts


def subject(side):
    rev, tree = SIDES[side]
    need(git("rev-parse", "HEAD") == rev and
         git("rev-parse", "HEAD^{tree}") == tree, "subject_identity")
    need(not git("status", "--porcelain=v1", "--untracked-files=all"),
         "subject_not_clean")


def plan():
    qa = git("rev-parse", "HEAD")
    need(qa == os.environ["GITHUB_SHA"] and
         git("rev-list", "--parents", "-n", "1", qa).split() ==
         [qa, SIDES["product"][0]] and
         git("rev-list", "--parents", "-n", "1", SIDES["product"][0]).split() ==
         [SIDES["product"][0], SIDES["base"][0]], "overlay_parent")
    changes = git("diff", "--no-renames", "--name-status", "HEAD^", "HEAD")
    need(set(changes.splitlines()) == {"A\t" + p for p in OVERLAY},
         "unexpected_overlay")
    for side, (rev, tree) in SIDES.items():
        need(git("rev-parse", rev + "^{tree}") == tree, "subject_tree")

    payload = {
        "kind": "ordinary_ui_comparison", "selection_sha256": SHA,
        "qa_commit": qa, "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "status": "not_run", "visual_evidence": {"status": "not_run"},
        "book_growth": {"status": "not_run"}, "subjects": {},
    }
    for side, (rev, tree) in SIDES.items():
        payload["subjects"][side] = {
            "commit": rev, "tree": tree, "batches": {
                e: {"state": "not_run", "cases": {
                    n: {"status": "not_run", "launches": [], "phases": {}}
                    for n in cases(side, e)
                }} for e in ENGINES
            },
        }
    pins = ('.github/actions/setup-python-env/action.yml', 'pyproject.toml',
            'uv.lock', 'requirements-runtime.lock', 'scripts/download_python_standalone.sh',
            'scripts/download_node_standalone.py', 'ouroboros/claudexor_runtime_pin.json')
    need(all(git('rev-parse', SIDES['base'][0] + ':' + p) ==
             git('rev-parse', SIDES['product'][0] + ':' + p) for p in pins), 'different_setup_inputs')
    save(REPORT, payload)


def book_growth(repo, base, product):
    from ouroboros import reference_books as books

    comparisons = {}
    for key in (*books.RULED_TEXTS, books.BODY_MAP_TEXT):
        sides = {}
        for side, ref in (("base", base), ("product", product)):
            try:
                sizes = (books.revision_body_map_sizes(repo, ref) if key == books.BODY_MAP_TEXT
                         else books.ruled_text_sizes(repo, key, ref))
            except books.UnmeasuredText:
                sides[side] = {"status": "unmeasured", "bytes": None}
            else:
                sides[side] = {"status": "absent" if sizes is None else "measured",
                               "bytes": None if sizes is None else sum(sizes.values())}
        before, after = sides["base"]["bytes"], sides["product"]["bytes"]
        delta = None if before is None or after is None else after - before
        # These pinned subjects both have all three texts. Absence is a gap here, not zero.
        comparisons[key] = {**sides, "delta_bytes": delta,
                            "status": "incomplete" if delta is None else "grew" if delta > 0 else "no_growth"}
    return comparisons


def measure_book_size():
    data = read(REPORT)
    base, base_tree = SIDES["base"]
    product, product_tree = SIDES["product"]
    result = {"status": "incomplete", "mode": "strict_pairwise",
              "base": {"commit": base, "tree": base_tree},
              "product": {"commit": product, "tree": product_tree}}
    if os.environ.get("GITHUB_SHA") != data["qa_commit"]:
        result["reason"] = "report_overlay_mismatch"
    else:
        try:
            subject("product")
            need(git("rev-parse", "HEAD^") == base and
                 git("rev-parse", base + "^{tree}") == base_tree, "book_growth_base")
            repo = Path.cwd().resolve()
            sys.path.insert(0, str(repo))
            comparisons = book_growth(repo, base, product)
        except (OSError, ValueError, ImportError, subprocess.SubprocessError) as exc:
            result["reason"] = str(exc) if exc.args in (("subject_identity",), ("subject_not_clean",),
                                                        ("book_growth_base",)) else type(exc).__name__
        else:
            states = {row["status"] for row in comparisons.values()}
            result.update(texts=comparisons, status="incomplete" if "incomplete" in states else
                          "failed_growth" if "grew" in states else "passed_no_growth")
    data["book_growth"] = result
    save(REPORT, data)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "passed_no_growth" else 1


def record(side, engine):
    """Runs only as a child of the selected checkout's safe_test."""
    import pytest
    from playwright.sync_api import BrowserType, Page

    need(os.environ.get("OUROBOROS_TEST_TEMP_ROOT") and
         os.environ.get("OUROBOROS_RUN_UI_SMOKE") == "1" and
         os.environ.get("OUROBOROS_UI_BROWSER_ENGINE") == engine,
         "missing_test_boundary")
    source = read(Path(os.environ['OUROBOROS_TEST_EVIDENCE_ROOT']) / 'source/source.json')
    rev, tree = SIDES[side]
    need(__debug__ and source['source_snapshot'] == 'complete' and
         source['head'] == rev and source['index']['tree'] == tree and
         Path(source['repository']).resolve() == Path.cwd().resolve() and
         source['untracked'] == source['gaps'] == [], 'safe_test_source')
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    sys.path[:0] = [str(Path.cwd()), str(ROOT / 'qa_extra')]
    data = read(REPORT)
    batch = data["subjects"][side]["batches"][engine]
    rows = batch["cases"]
    selected = cases(side, engine)
    need(set(selected) == set(rows), "report_selection")
    expected_phases = dict.fromkeys(("setup", "call", "teardown"), "passed")

    wanted = {(source_path(n), n.split('::', 1)[1]): n for n in selected}
    args = [f'{source_path(n)}::{n.split("::", 1)[1]}' for n in selected]
    by_node = {}
    named = {path: n.split('::', 1)[0] for (path, _), n in wanted.items()}
    for name in ('tests/conftest.py', 'tests/candidate_checkout.py', 'tests/test_ui_smoke_playwright.py'):
        named[(Path.cwd() / name).resolve()] = name

    # A test may narrow its own evidence directory. The observer writes only to the capture root set by compare().
    observer_shots = Path(os.environ['OUROBOROS_UI_EVIDENCE_DIR'])
    last_page = {}

    class Observer:
        active = None

        def pytest_collection_finish(self, session):
            got = []
            for item in session.items:
                n = wanted.get((item.path.resolve(), item.nodeid.partition('::')[2]))
                got.append(n)
                marker = ('browser' if item.path.name == 'test_result_review_cards_browser.py'
                          else 'ui_browser')
                if n is None or not item.get_closest_marker(marker):
                    raise pytest.UsageError('unexpected test or marker')
                by_node[item.nodeid] = n
            if Counter(got) != Counter(selected) or len(by_node) != len(selected):
                raise pytest.UsageError('incomplete or duplicate selection')
            batch['collected'] = True
            save(REPORT, data)

        @pytest.hookimpl(wrapper=True)
        def pytest_pyfunc_call(self, pyfuncitem):
            result = yield
            if side == 'product' and pyfuncitem.originalname == UPDATES_ROW_CASE:
                from test_screen_extra import witness_closed_updates
                witness_closed_updates(pyfuncitem.funcargs['ui'])
            return result

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_makereport(self, item, call):
            report = (yield).get_result()
            nodeid = by_node.get(item.nodeid)
            if nodeid and report.failed and call.when in expected_phases:
                rows[nodeid].setdefault('failures', {})[call.when] = failure_facts(
                    call.excinfo.value if call.excinfo is not None else None, named)

        def pytest_runtest_logstart(self, nodeid, location):
            nodeid = by_node[nodeid]
            need(self.active is None and nodeid in rows and
                 rows[nodeid]["status"] == "not_run", "duplicate_or_foreign_start")
            self.active = nodeid
            rows[nodeid]["status"] = "started"
            save(REPORT, data)

        def pytest_runtest_logreport(self, report):
            need(by_node.get(report.nodeid) == self.active, "unbound_phase")
            phases = rows[self.active]["phases"]
            need(report.when in expected_phases and report.when not in phases,
                 "unexpected_phase")
            value = report.outcome
            if hasattr(report, "wasxfail"):
                value = "xpass" if value == "passed" else "xfail" if value == "skipped" else value
            phases[report.when] = value
            scene = FINAL_VIEWS.get(self.active.partition('::')[2].partition('[')[0]) if side == 'product' else None
            if report.when == 'call' and value == 'passed' and scene:
                from playwright.sync_api import Error as BrowserError
                page = last_page.get(self.active)
                if page is not None and not page.is_closed():
                    try:
                        page.locator(scene[1]).screenshot(path=str(observer_shots / f'{scene[0]}-{engine}.png'), timeout=5000)
                    except BrowserError:
                        rows[self.active]['frame_unavailable'] = True
            save(REPORT, data)

        def pytest_runtest_logfinish(self, nodeid, location):
            nodeid = by_node[nodeid]
            need(nodeid == self.active, "unbound_end")
            row = rows[nodeid]
            p = row["phases"]
            if "failed" in p.values():
                status = "failed"
            elif any(v in ("xfail", "xpass", "skipped") for v in p.values()):
                status = "skipped_or_expected"  # precise outcome is in phases
            elif p != expected_phases:
                status = "incomplete"
            elif any(not seq or any(b['name'] != engine for b in seq) for seq in (row['launches'], row.get('page_uses'))):
                status = "engine_unconfirmed"
            else:
                status = "passed"
            row["status"] = status
            last_page.pop(nodeid, None)
            self.active = None
            save(REPORT, data)

    observer = Observer()
    real_launch = BrowserType.launch
    real_goto = Page.goto
    launched = WeakKeyDictionary()

    def observed(bt, *args, **kwargs):
        need(observer.active is not None and bt.name == engine, "unexpected_engine")
        need(not args and kwargs.get('headless', True) and not any(kwargs.get(k) for k in ('channel', 'executable_path', 'args', 'ignore_default_args')), 'unexpected_launcher_options')
        if engine == "chromium":
            # Never fall back to --no-sandbox on a runner that cannot launch.
            need(kwargs.get("chromium_sandbox", True) and
                 not any("no-sandbox" in a or "disable-setuid-sandbox" in a
                         for a in (kwargs.get("args") or [])), "sandbox_required")
            kwargs["chromium_sandbox"] = True
        try:
            b = real_launch(bt, *args, **kwargs)
        except Exception:
            # The requested engine could not start. Do not repeat a browser startup failure for every case.
            rows[observer.active]["status"] = "browser_launch_failed"
            save(REPORT, data)
            pytest.exit("The selected browser could not start", returncode=3)
        name, version = b.browser_type.name, b.version
        need(name in ENGINES and re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version),
             "engine_metadata")
        fact = {'name': name, 'version': version}
        launched[b] = fact
        rows[observer.active]['launches'].append(fact)
        save(REPORT, data)
        return b

    def observed_goto(page, *args, **kwargs):
        response = real_goto(page, *args, **kwargs)
        if observer.active is not None and response is not None:
            u = urlsplit(page.url)
            if u.scheme in ('http', 'https'):
                last_page[observer.active] = page
                owner = page.context.browser
                fact = launched.get(owner) if owner is not None else None
                if fact is None or (owner.browser_type.name, owner.version) != (fact['name'], fact['version']):
                    fact = {'name': 'unconfirmed'}
                seen = rows[observer.active].setdefault('page_uses', [])
                if fact not in seen:
                    seen.append(fact)
                    save(REPORT, data)
        return response

    with patch.object(BrowserType, "launch", observed), patch.object(Page, "goto", observed_goto):
        return int(pytest.main(
            ['-c', 'pyproject.toml', '--rootdir', '.', '--noconftest', '-p', 'tests.conftest', '-p', 'pytest_timeout', '-p', 'no:xdist', '-p', 'no:cacheprovider', '-o', 'addopts=', '--maxfail=0', '--tb=line', '-q', '--timeout=120', *args],
            plugins=[observer],
        ))


def frame_names(engine):
    labels = ('OUROBOROS_MAX_WORKERS', 'OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT',
              'composer-320', 'composer-360',
              *(f'failed-{m}-sample-{x}' for m in ('live', 'reopened')
                for x in ('late', 'part', 'other')),
              'updates-refused-open',
              *(label for label, _ in FINAL_VIEWS.values()))
    names = [f'{label}-{engine}.png' for label in labels]
    names += [f'reading-after-clamp-{engine}-wheel{shape}-{moment}.png'
              for shape in ('', '-width') for moment in ('clamped', 'append')]
    names += [f'activity-confirm-{engine}-{moment}.png' for moment in ('open', 'cancel-weekly', 'cancel-kept')]
    names += [f'inert-{label}.png' for label in
              ('headline', 'caption', 'live-cards', 'store', 'history-cards', 'late-headline', 'late-children')]
    return [*names, f'activity-stage1-{engine}.png']


def publish_frames(private, engine):
    files = {name: [private / 'shots' / name] for name in frame_names(engine)}
    activity = f'activity-stage1-{engine}.png'
    files[activity] = list((private / 'evidence').glob(f'run-*/activity-r2-stage1-{engine}/*/{activity}'))
    dest = ROOT / 'frames' / engine
    dest.mkdir(parents=True, exist_ok=False)
    result = {}
    for name, matches in files.items():
        if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file():
            result[name] = 'missing_or_ambiguous'
            continue
        try:
            with matches[0].open('rb') as source:
                data = source.read(512 * 1024 + 1)
            if (len(data) > 512 * 1024 or not data.startswith(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR') or
                    not data.endswith(b'\x00\x00\x00\x00IEND\xaeB`\x82')):
                result[name] = 'oversize_or_invalid'
                continue
            (dest / name).write_bytes(data)
        except OSError:
            result[name] = 'copy_error'
        else:
            result[name] = 'retained'
    return result


def require_frames():
    data = read(REPORT)
    batches = data["subjects"]["product"]["batches"]
    unretained = {}
    for engine in ENGINES:
        batch = batches[engine]
        for name in frame_names(engine):
            status = batch.get("frames", {}).get(name, "not_collected")
            if status == "retained":
                file = ROOT / "frames" / engine / name
                if file.is_file() and not file.is_symlink():
                    continue
                status = "missing_export"
            unretained.setdefault(engine, {})[name] = status
    result = {"status": "incomplete" if unretained else "retained", "unretained": unretained}
    data["visual_evidence"] = result
    data["visual_evidence_incomplete"] = bool(unretained)
    save(REPORT, data)
    print(json.dumps(result, sort_keys=True))
    return 1 if unretained else 0


def compare():
    all_passed = True
    for side in SIDES:
        if side == "product":
            git("switch", "--quiet", "--detach", SIDES[side][0])
        subject(side)
        for engine in ENGINES:
            private = ROOT / f"{side}-{engine}"
            private.mkdir()
            shots = private / 'shots'
            shots.mkdir()
            data = read(REPORT)
            data["status"] = "in_progress"
            batch = data["subjects"][side]["batches"][engine]
            batch["state"] = "started"
            save(REPORT, data)
            cmd = [sys.executable, "-I", "-S", "scripts/safe_test.py",
                   "--temp-parent", "/tmp", "--timeout", "1500", "--evidence-dir", str(private / "evidence"),
                   "--", sys.executable, "-I", "-B", str(HERE), "record", side, engine]
            env = {**os.environ, "OUROBOROS_RUN_UI_SMOKE": "1",
                   "OUROBOROS_UI_BROWSER_ENGINE": engine, "OUROBOROS_UI_EVIDENCE_DIR": str(shots)}
            with (private / "console.log").open("xb") as log:
                code = subprocess.run(cmd, env=env, stdout=log, stderr=log).returncode

            data = read(REPORT)
            batch = data["subjects"][side]["batches"][engine]
            files = list((private / "evidence").glob("*/result.json"))
            receipt = read(files[0]) if len(files) == 1 else {}
            gaps = [k for k in ("launch_error", "containment_error", "source_gap",
                                "evidence_error", "evidence_fallback", "interrupt_escalation", "retention_reason") if receipt.get(k)]
            stop = receipt.get("stopped")
            terminal = (receipt.get("execution") == "executed" and
                        receipt.get("command") == cmd[cmd.index("--")+1:] and receipt.get("returncode") == code and
                        isinstance(receipt.get("cleanup"), dict))
            batch.update(exit=code, safe_test_terminal=terminal, gaps=gaps,
                         stopped=("timeout" if stop == "timeout" else "signal" if stop else None)
                         if receipt else "unknown")
            good_rows = all(r["status"] == "passed" for r in batch["cases"].values())
            if side == 'product': batch['frames'] = publish_frames(private, engine)
            reliable = terminal and not gaps and not stop
            complete = reliable and batch.get("collected") and good_rows and code == 0
            batch["state"] = "passed" if complete else "failed_or_incomplete"
            all_passed &= bool(complete)
            data["status"] = "in_progress" if reliable else "stopped_incomplete"
            save(REPORT, data)
            subject(side)
            if not reliable:
                return 1
    data["status"] = "passed_named_cases" if all_passed else "failed_or_incomplete"
    save(REPORT, data)
    return 0 if all_passed else 1


if __name__ == "__main__":
    op, *argv = sys.argv[1:]
    # The review fixes the product tree and its base before the product receives a commit ID.
    product = git('rev-parse', 'HEAD^') if op == 'plan' else read(REPORT)['subjects']['product']['commit']
    need(re.fullmatch('[0-9a-f]{40}', product), 'invalid_product_commit')
    SIDES['product'] = (product, SIDES['product'][1])
    if op == "record":
        need(len(argv) == 2 and argv[0] in SIDES and argv[1] in ENGINES, "selection")
        raise SystemExit(record(*argv))
    need(ROOT == Path(os.environ["RUNNER_TEMP"]).resolve() / "ui-qa",
         "runner_only")
    if op == "plan" and not argv:
        plan()
    elif op == "compare" and not argv:
        raise SystemExit(compare())
    elif op == "frames" and not argv:
        raise SystemExit(require_frames())
    elif op == "book-size" and not argv:
        raise SystemExit(measure_book_size())
    else:
        raise SystemExit("unknown operation")

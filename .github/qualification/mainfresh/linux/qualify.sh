#!/usr/bin/env bash
set -euo pipefail

qa=${QA_ROOT:?}
work=${GITHUB_WORKSPACE:?}
report=$qa/report
private=$qa/private
source_dir=.github/qualification/mainfresh
python=$work/.venv/bin/python
verifier=$work/$source_dir/linux/verify.py
node_red_file=web/tests/chat_reconnect_history.test.js
reader_test=tests/test_room_history_reader.py
reader_witness=test_actual_reader_waits_for_short_queue_contention_and_falls_back_on_timeout

# Refuse tracked changes and non-ignored files; benign ignored caches are not product inputs.
clean_side() {
  test -z "$(git -C "$qa/$1" status --porcelain --untracked-files=all)"
}

record() {
  local name=$1 code=0
  shift
  printf '%q ' "$@" > "$report/$name.command"
  printf '\n' >> "$report/$name.command"
  "$@" > "$report/$name.log" 2>&1 || code=$?
  printf '%s\n' "$code" > "$report/$name.exit"
  printf '%s: exit %s\n' "$name" "$code"
}

bind() {
  cd "$work"
  local overlay candidate rest file revision path side
  local files=(
    .github/qualification/mainfresh/browser/probe.py
    .github/qualification/mainfresh/contention/test_reader_timing.py
    .github/qualification/mainfresh/linux/qualify.sh
    .github/qualification/mainfresh/linux/verify.py
    .github/qualification/mainfresh/load/observe.js
    .github/qualification/mainfresh/load/probe.py
    .github/workflows/mainfresh-native-qa.yml
    .github/workflows/qual-main-fresh.yml
    .github/qualification/mainfresh/native/README.md
    .github/qualification/mainfresh/native/fixture.rb
    .github/qualification/mainfresh/native/native.m
    .github/qualification/mainfresh/native/pair.py
    .github/qualification/mainfresh/native/probe.js
  )
  [[ ${BASE_SHA:-} =~ ^[a-f0-9]{40}$ ]]
  [[ $GITHUB_REF == refs/heads/qual/main-fresh-v5 && $GITHUB_EVENT_NAME == push ]]
  test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
  read -r overlay candidate rest <<< "$(git rev-list --parents -n1 "$GITHUB_SHA")"
  test "$overlay" = "$GITHUB_SHA"
  test -n "$candidate"
  test -z "$rest"
  test "$(git rev-parse "$candidate^")" = "$BASE_SHA"
  test "$BASE_SHA" = "$(git rev-parse --verify "$BASE_SHA^{commit}")"
  test "$BASE_SHA" != "$candidate"
  git merge-base --is-ancestor "$BASE_SHA" "$candidate"

  diff -u <(printf 'A\t%s\n' "${files[@]}" | LC_ALL=C sort) \
    <(git diff --name-status --no-renames "$candidate" "$overlay" | LC_ALL=C sort)
  for file in "${files[@]}"; do
    test -f "$file"
    test ! -L "$file"
  done
  test -z "$(git status --porcelain --untracked-files=all)"
  # A shared dependency-only environment measures both product trees on the same lock.
  git diff --exit-code "$BASE_SHA" "$candidate" -- pyproject.toml uv.lock requirements-runtime.lock \
    .github/actions/setup-python-env scripts/download_python_standalone.sh scripts/ci_browser_install.py
  git worktree add --detach "$qa/base" "$BASE_SHA"
  git worktree add --detach "$qa/candidate" "$candidate"
  for side in base candidate; do
    clean_side "$side"
    test -f "$qa/$side/$node_red_file" && test ! -L "$qa/$side/$node_red_file"
  done
  for revision in "$BASE_SHA" "$candidate" "$overlay"; do
    printf '%s tree=%s web=%s\n' "$revision" "$(git rev-parse "$revision^{tree}")" "$(git rev-parse "$revision:web")" >> "$report/identity.txt"
  done
  for path in "$node_red_file" web/tests/room_retire.test.js "$reader_test" tests/test_schedule_park_responsiveness.py; do
    printf 'Candidate test %s blob=%s\n' "$path" "$(git rev-parse "$candidate:$path")" >> "$report/identity.txt"
  done
  git --version >> "$report/identity.txt"
  sha256sum "${files[@]}" uv.lock >> "$report/identity.txt"
  printf 'CANDIDATE_SHA=%s\n' "$candidate" >> "$GITHUB_ENV"
}

node_red() {
  # A third checkout makes it impossible to time test-overlay bytes as the baseline.
  local dir=$qa/node-red
  git -C "$work" worktree add --detach "$dir" "$BASE_SHA"
  cp -- "$qa/candidate/$node_red_file" "$dir/$node_red_file"
  cmp "$dir/$node_red_file" "$qa/candidate/$node_red_file"
  (cd "$dir"; test "$(git diff --name-only)" = "$node_red_file")
  node --version > "$report/node-version.txt"
  local filter='Main return from|Main: the first press after Settings|Main: leaving again during'
  local code=0
  (
    cd "$dir"
    timeout --kill-after=10s 180s node --test --test-concurrency=1 --test-timeout=30000 \
      --test-reporter=tap --test-name-pattern="$filter" "$node_red_file"
  ) > "$report/node-red.tap" 2> "$report/node-red.stderr" || code=$?
  printf '%s\n' "$code" > "$report/node-red.exit"
  python3 -I -B "$verifier" node-red "$report"
}

node_candidate() {
  cd "$qa/candidate"
  clean_side candidate
  local targets=(web/tests/*.test.js)
  record node-lane "$python" -B scripts/run_tests.py --node --evidence-dir "$private/node-lane-evidence"
  test "$(cat "$report/node-lane.exit")" -eq 0 || printf 'See node-lane.log for broader Node failures.\n'
  targets=(web/tests/chat*.test.js web/tests/room*.test.js web/tests/project*.test.js
    web/tests/quiz*.test.js web/tests/main*.test.js web/tests/*card*.test.js web/tests/ws*.test.js)
  mapfile -t targets < <(printf '%s\n' "${targets[@]}" | LC_ALL=C sort -u)
  git ls-files --error-unmatch -- "${targets[@]}" > "$report/node-candidate.targets"
  local code=0
  timeout --kill-after=10s 360s node --test --test-concurrency=1 --test-timeout=30000 --test-reporter=tap \
    "${targets[@]}" > "$report/node-candidate.tap" 2> "$report/node-candidate.stderr" || code=$?
  printf '%s\n' "$code" > "$report/node-candidate.exit"
  python3 -I -B "$verifier" node-candidate "$report"
  test "$(cat "$report/node-lane.exit")" -eq 0
  clean_side candidate
}

pytest_lane() {
  local lane=$1 side=$2 seconds=$3 marker=$4 sha=$CANDIDATE_SHA
  shift 4
  cd "$qa/$side"
  if [[ $side == python-red ]]; then sha=$BASE_SHA; else clean_side "$side"; fi
  test "$(git rev-parse HEAD)" = "$sha"
  record "$lane" "$python" -I -S scripts/safe_test.py --timeout "$seconds" --temp-parent "$private" \
    --evidence-dir "$private/$lane-evidence" -- \
    env -u GITHUB_EVENT_NAME OURO_SIZE_RATCHET_BASE_REF="$BASE_SHA" OURO_BOOK_GROWTH_MODE=block \
    "$python" -B -m pytest -n 0 -o addopts= -o junit_family=xunit2 -p no:cacheprovider \
    -q --tb=short --timeout=120 --junitxml="$private/$lane.xml" -m "$marker" "$@"
  "$python" -I -B "$verifier" pytest "$report" "$lane" "$private/$lane.xml" "$@"
  if [[ $side != python-red ]]; then clean_side "$side"; fi
}

python_red() {
  local dir=$qa/python-red
  git -C "$work" worktree add --detach "$dir" "$BASE_SHA"
  test -f "$dir/$reader_test"
  test ! -L "$dir/$reader_test"
  cp -- "$qa/candidate/$reader_test" "$dir/$reader_test"
  cmp "$dir/$reader_test" "$qa/candidate/$reader_test"
  (cd "$dir"; test "$(git diff --name-only)" = "$reader_test")
  pytest_lane python-red python-red 180 'not integration' "$reader_test::$reader_witness"
}

browser_arm() {
  local block=$1 side=$2 seconds=$3 output destination
  shift 3
  output=$private/browser/$block/$side
  destination=$report/browser/$block/$side
  mkdir -p "$(dirname "$output")" "$destination"
  local code=0
  local cmd=(timeout --kill-after=10s "${seconds}s" "$python" -B "$work/$source_dir/load/probe.py"
    --repo "$qa/$side" --output "$output" --label "$block-$side" --engine both "$@")
  printf '%q ' "${cmd[@]}" > "$destination/command.txt"
  printf '\n' >> "$destination/command.txt"
  "${cmd[@]}" > "$destination/console.txt" 2>&1 || code=$?
  printf '%s\n' "$code" > "$destination/exit"
  # Export only the probe's synthetic outputs, including partial rows after a timeout.
  if [[ -d "$output" ]]; then
    (
      cd "$output"
      find . -maxdepth 2 -type f \( -name summary.json -o -name repeats.jsonl -o -name '*.png' \) \
        -exec cp --parents -- {} "$destination/" \;
    )
  fi
  printf '%s %s: exit %s\n' "$block" "$side" "$code"
}

compare_browser() {
  clean_side base
  clean_side candidate
  test "$(git -C "$qa/base" rev-parse HEAD)" = "$BASE_SHA"
  test "$(git -C "$qa/candidate" rev-parse HEAD)" = "$CANDIDATE_SHA"
  # The unheld Settings latency pair is counterbalanced; other blocks are controls.
  # The 16 paired arms keep their ceilings (46 min 10 s with TERM-to-KILL grace).
  # The additional candidate-only question witness budgets 155 s including grace.
  browser_arm unheld-a base       145 --case settings --unheld --repeats 3
  browser_arm unheld-a candidate  145 --case settings --unheld --repeats 3
  browser_arm unheld-b candidate  145 --case settings --unheld --repeats 2
  browser_arm unheld-b base       145 --case settings --unheld --repeats 2
  browser_arm quick base          145 --case settings --repeats 2
  browser_arm quick candidate     145 --case settings --repeats 2
  browser_arm hold candidate     200 --case settings --hold-12s --screenshots --repeats 2
  browser_arm hold base          200 --case settings --hold-12s --screenshots --repeats 2
  browser_arm lifecycle candidate 235 --case blur --case hidden --case gap --repeats 2
  browser_arm lifecycle base      235 --case blur --case hidden --case gap --repeats 2
  browser_arm noise-490 base      145 --case settings --noise 490 --expanded-timeline --repeats 2
  browser_arm noise-490 candidate 145 --case settings --noise 490 --expanded-timeline --repeats 2
  browser_arm noise-510 candidate 145 --case settings --noise 510 --repeats 2
  browser_arm noise-510 base      145 --case settings --noise 510 --repeats 2
  browser_arm narrow base        145 --case settings --theme light --viewport 414x820 --screenshots
  browser_arm narrow candidate   145 --case settings --theme light --viewport 414x820 --screenshots
  browser_arm question candidate 145 --case settings --question-witness
  "$python" -I -B "$verifier" browser "$report" "$BASE_SHA" "$CANDIDATE_SHA"
  clean_side base
  clean_side candidate
}

case "${1:-}" in
  bind) bind ;;
  node-red) node_red ;;
  node-candidate) node_candidate ;;
  python-red) python_red ;;
  python)
    pytest_lane python candidate 840 'not (integration or browser or ui_browser or ui_browser_docker or portable_detail or skill_smoke or size_ratchet)' \
      "$reader_test" tests/test_schedule_park_responsiveness.py tests/test_history_attribution.py tests/test_gateway_history.py \
      tests/test_chat_history_paging.py tests/test_chat_logs_ui.py tests/test_history_read_paths.py tests/test_history_bounded_reads.py \
      tests/test_history_after_cursor.py tests/test_history_after_freshness.py tests/test_client_contract_history.py \
      tests/test_git_lock_owners.py tests/test_server_capture_exit.py tests/test_history_after_repairs.py \
      tests/test_history_around.py tests/test_history_reply_navigation.py tests/test_presence_queue_observations.py \
      tests/test_queue_lock_io_inventory.py tests/test_queue_lock_timing.py tests/test_queue_context_observation.py \
      tests/test_saved_queue_custody.py tests/test_standard_retry_answer_attempt.py tests/test_supervisor_event_consumers.py \
      tests/test_chat_lazy_rows_static.py tests/test_docs_sync.py tests/test_generated_inventories.py tests/test_architecture_facts.py \
      tests/test_domain_report.py tests/test_domain_manifest.py ;;
  size) pytest_lane size candidate 480 size_ratchet tests/ ;;
  contention)
    file=tests/.review-evidence/test_reader_timing.py
    for side in base candidate; do
      clean_side "$side"
      cd "$qa/$side"
      mkdir -p tests/.review-evidence
      test ! -e "$file"
      cp "$work/$source_dir/contention/test_reader_timing.py" "$file"
      record "b1-$side" "$python" -I -S scripts/safe_test.py --timeout 140 --temp-parent "$private" \
        --evidence-dir "$private/b1-$side-evidence" -- env -u GITHUB_EVENT_NAME \
        "$python" -B -m pytest -n 0 -o addopts= -p no:cacheprovider -q -s --tb=short "$file"
      sed -n 's/^[.]*MAIN_FRESH_B1 //p' "$report/b1-$side.log" >"$report/b1-$side.jsonl"
      sed -n 's/^[.]*MAIN_FRESH_LOAD //p' "$report/b1-$side.log" >"$report/load-$side.jsonl"
      clean_side "$side"
    done
    for side in base candidate; do
      test "$(cat "$report/b1-$side.exit")" -eq 0
      test "$(wc -l < "$report/b1-$side.jsonl")" -eq 15
      test "$(wc -l < "$report/load-$side.jsonl")" -eq 6
    done ;;
  browser) compare_browser ;;
  *) echo "Unknown qualification phase" >&2; exit 2 ;;
esac

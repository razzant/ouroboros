/* Every settings row, as data: no functions, no layout, no imports (it survives JSON.parse(JSON.stringify(ROWS))).
   A row has one home (`page`: a Settings path, a page both lists show among them: 'costs') and is drawn and written by
   settings_controls.js (settingsRow, commitSetting); `writer`, `codec`, `confirm` and `hiddenWhen` name entries of
   its registries. A row that needs a function is hand-written in its page and listed in HAND_WRITTEN by id and keys.
   Append a page's rows as one block under its own comment. */

export const CLAUDE_USAGE_NOTICE = 'With Usage credits (formerly Extra usage) on, Anthropic may charge for use beyond '
    + 'your plan. Ouroboros spending limits do not cover these charges. Check Settings › Usage on claude.ai.';

export const ROWS = [
    // Dashboard › Costs: the limits card, then its fold.
    { id: 'TOTAL_BUDGET', keys: ['TOTAL_BUDGET'], page: 'costs', fold: false,
        name: 'Total budget', meta: 'Paid work stops when known spend reaches it.', more: '',
        control: { kind: 'number', unit: '$', from: 'setup:totalBudget', nonPositiveIsUnlimited: true },
        aliases: ['Total Budget (USD)', 'Total budget ($)', 'spending limit'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    // Its codec and hidden-when entry, and the words the month's money adds to it, are costs.js's.
    { id: 'OUROBOROS_MONTHLY_BUDGET_USD', keys: ['OUROBOROS_MONTHLY_BUDGET_USD'], page: 'costs', fold: false,
        name: 'Limit for each month', meta: 'Paid work stops when the month\u2019s known spend reaches it.', more: '',
        control: { kind: 'number', unit: '$', min: 0.01, noLimit: 'Remove the monthly limit', empty: 'none', blankKeeps: true },
        aliases: ['Monthly limit', 'Monthly budget', 'Monthly budget ($)', 'spending limit'],
        writer: 'shownSum', codec: 'monthlySum', confirm: '', hiddenWhen: 'noMonthlySum' },
    { id: 'OUROBOROS_PER_TASK_COST_USD', keys: ['OUROBOROS_PER_TASK_COST_USD'], page: 'costs', fold: false,
        name: 'One task', meta: 'A task and its subagents stop when their known spend reaches it.', more: '',
        control: { kind: 'number', unit: '$', from: 'setup:perTaskCostUsd', nonPositiveIsUnlimited: true },
        aliases: ['Per-task cost cap', 'Per-Task Cost Cap (USD)', 'Per-task cost cap ($)', 'Budget for one task'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_CONSCIOUSNESS_DAILY_USD', keys: ['OUROBOROS_CONSCIOUSNESS_DAILY_USD'], page: 'costs', fold: false,
        name: 'Consciousness per 24 hours',
        meta: 'Its wake-ups, replies in places and the work they start, over a rolling 24 hours.', more: '',
        control: { kind: 'number', unit: '$', min: 0, blankKeeps: true },
        aliases: ['Consciousness per 24 hours ($)', 'Spending limit over 24 hours', 'Daily allowance'],
        writer: 'shownSum', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_MAX_ROUNDS', keys: ['OUROBOROS_MAX_ROUNDS'], page: 'costs', fold: true,
        name: 'Max rounds per task', meta: 'Model rounds one task may take.', more: '',
        control: { kind: 'number', noLimit: true },
        aliases: ['Max Rounds per Task', 'round limit'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_TASK_ABS_CEILING_SEC', keys: ['OUROBOROS_TASK_ABS_CEILING_SEC'], page: 'costs', fold: true,
        name: 'Task lifetime limit', meta: 'Seconds one task may run.', more: '',
        control: { kind: 'number', unit: 's', noLimit: true },
        aliases: ['Task Lifetime Limit (s)', 'longest task'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },

    // Permissions and checks: what it may change, who watches its actions, who checks its results, what it is
    // trusted with. The Safety scale is shown as Off / Outgoing / + Commands (stored off / light / full; the words are
    // consciousness_words.js SAFETY_LEVELS). A door's `control.to` is a Settings path or a door id.
    { id: 'OUROBOROS_RUNTIME_MODE', keys: ['OUROBOROS_RUNTIME_MODE'], page: 'permissions', fold: false,
        name: 'Access', meta: 'How far it reaches into its own code and this computer.', more: '',
        control: { kind: 'choices', options: [
            { value: 'light', label: 'Light', note: 'Works on your projects. Never changes its own code.' },
            { value: 'advanced', label: 'Advanced', note: 'May grow its own skills and outer layer.' },
            { value: 'pro', label: 'Pro', note: 'May change its protected core. Asks for a review before committing new code.' },
            { value: 'cyber_pro', label: 'Cyber Pro', note: 'Full say over itself and this computer. Asks for reviews when it judges.' }] },
        aliases: ['Runtime mode', 'self-modification', 'own code', 'Light', 'Advanced', 'Pro', 'Cyber Pro'],
        writer: 'runtimeMode', codec: '', confirm: 'raiseAccess', hiddenWhen: '' },
    { id: 'OUROBOROS_SAFETY_MODE', keys: ['OUROBOROS_SAFETY_MODE'], page: 'permissions', fold: false,
        name: 'Work you gave it', meta: 'What a second model reads before a step of your tasks runs.',
        more: 'Outside Cyber Pro Ouroboros cannot lower its own checks; under Cyber Pro it may set them too. Logs can show when this setting skips a check; not every unchecked step has a log entry. Some harmless calls still get checked because of their arguments or where they run.',
        control: { kind: 'strip', options: [
            { value: 'off', label: 'Off', note: 'No model checks. What Ouroboros may edit is set by Access.' },
            { value: 'light', label: 'Outgoing', note: 'Messages, posts, skills, connectors and starting work are read first.' },
            { value: 'full', label: '+ Commands', note: 'Also checks selected commands and edits, including some hooks, skill files and agent instructions. Routine reads, test runs and ordinary edits in your workspace or home usually need no model check. It does not inspect files a command loads or restrict program access.' }] },
        aliases: ['Safety Supervisor', 'Safety', 'Your work', 'safety level', 'Off', 'Light', 'Full'],
        writer: 'safetyMode', codec: '', confirm: 'lowerSafety', hiddenWhen: '' },
    { id: 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE', keys: ['OUROBOROS_CONSCIOUSNESS_SAFETY_MODE'], page: 'permissions', fold: false,
        name: 'Its own life', meta: 'What a second model reads before a step it takes on its own, places included.', more: '',
        control: { kind: 'strip', options: [
            { value: 'off', label: 'Off', note: 'No model checks. What Ouroboros may edit is set by Access.' },
            { value: 'light', label: 'Outgoing', note: 'Messages, posts, skills, connectors and starting work are read first.' },
            { value: 'full', label: '+ Commands', note: 'Also checks selected commands and edits, including some hooks, skill files and agent instructions. Routine reads, test runs and ordinary edits in your workspace or home usually need no model check. It does not inspect files a command loads or restrict program access.' }] },
        aliases: ['Safety Supervisor', 'Safety', 'Consciousness', 'safety level', 'Check consciousness fully'],
        writer: 'safetyMode', codec: '', confirm: 'lowerSafety', hiddenWhen: '' },
    { id: 'permissions:rules', keys: [], page: 'permissions', fold: false,
        name: 'Your rules', meta: 'Ouroboros reads them every time; the Supervisor reads them when it checks an action.', more: '',
        control: { kind: 'door', to: 'rules' }, aliases: ['rules'], writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'permissions:supervisor', keys: [], page: 'permissions', fold: false,
        name: 'Supervisor model', meta: '', more: '',
        control: { kind: 'door', to: 'models/role/safety' }, aliases: ['Checked by', 'Safety Supervisor model', 'The Supervisor thinks with'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'permissions:second-check', keys: [], page: 'permissions', fold: false,
        name: 'Second check', meta: '', more: '',
        control: { kind: 'door', to: 'permissions/second-check' }, aliases: ['re-check', 'recheck', 'rechecks_flags', 'flagged actions', 'second reader'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_TASK_REVIEW_MODE', keys: ['OUROBOROS_TASK_REVIEW_MODE'], page: 'permissions', fold: false,
        name: 'Results of your tasks', meta: 'Whether a finished task gets a second look.',
        more: 'Required also reviews an answer its task requires checked. After a review, Ouroboros decides whether a revised result '
            + 'needs another. A review already running can still answer after Off.',
        control: { kind: 'strip', options: [
            { value: 'off', label: 'Off', note: 'Not reviewed. No new review starts, a requested one included.' },
            { value: 'auto', label: 'Auto', note: 'Ouroboros asks for a review when it wants one.' },
            { value: 'required', label: 'Required', note: 'Every result a task produced is reviewed.' }] },
        aliases: ['Task Result Review', 'Review of task results', 'acceptance'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_REVIEW_MAX_CYCLES', keys: ['OUROBOROS_REVIEW_MAX_CYCLES'], page: 'permissions', fold: false,
        name: 'Max review cycles', meta: 'Paid cycles per task and kind of review; code review across its copies, repositories and Continue.',
        more: 'After the last one it may still correct its work. Counts paid review waves, a failed one included: result review '
            + 'per task; code review per task with its subtasks, across every copy and repository it reviews (a change review '
            + 'and a commit review spend the same count, and Continue carries it on); skill review per task or snapshot. '
            + 'Collecting and replaying a review is free. ∞ removes the ceiling (waves are still counted); deadlines and budgets still apply.',
        control: { kind: 'strip', options: [{ value: '1', label: '1' }, { value: '2', label: '2' }, { value: '3', label: '3' },
            { value: '5', label: '5' }, { value: 'unlimited', label: '∞' }] },
        aliases: ['Paid review rounds for one change', 'no limit', 'unlimited'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'permissions:reviewers', keys: [], page: 'permissions', fold: false,
        name: 'Reviewers', meta: 'The agents that read finished work.', more: '',
        control: { kind: 'door', to: 'agents', view: 'reviewers' }, aliases: ['review pool'], writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS', keys: ['OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS'], page: 'permissions', fold: false,
        name: 'Give a reviewed skill its keys', meta: 'After a review of exactly that version. Off asks you for every key and permission.', more: '',
        control: { kind: 'switch' }, aliases: ['Auto-grant reviewed skills', 'auto-grant', 'grant', 'Skills'],
        writer: 'autoGrant', codec: 'bool', confirm: 'autoGrantOn', hiddenWhen: '' },

    // Your rules: one text with its own Save (settings_safety.js draws and writes it through its owner endpoint).
    { id: 'OUROBOROS_SAFETY_OWNER_RULES', keys: ['OUROBOROS_SAFETY_OWNER_RULES'], page: 'rules', fold: false,
        name: 'Your rules', meta: 'Standing rules in your own words.', more: '',
        control: { kind: 'custom' }, aliases: ['rules', 'never', 'always', 'forbid'], writer: 'safetyRules', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_MODEL_SAFETY_RECHECK',
        keys: ['OUROBOROS_MODEL_SAFETY_RECHECK', 'OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT', 'OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING'],
        page: 'permissions/second-check', fold: false,
        name: 'Second check', meta: 'Optional blind second model run only when the Safety Supervisor flags an action.', more: '',
        control: { kind: 'custom' }, aliases: ['re-check', 'recheck', 'rechecks_flags', 'flagged actions', 'second reader'],
        writer: 'checker', codec: '', confirm: '', hiddenWhen: '' },

    // Appearance: theme and size are this device's (theme.js, interface_size.js); the language is the install's and
    // writes through its own endpoint (settings_language.js).
    { id: 'appearance:theme', keys: [], page: 'appearance', fold: false, name: 'Theme', meta: '', more: '',
        control: { kind: 'custom' }, aliases: ['Light', 'Dark', 'System', 'dark mode'], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'appearance:size', keys: [], page: 'appearance', fold: false, name: 'Size', meta: 'Everything larger or smaller.', more: '',
        control: { kind: 'custom' }, aliases: ['Interface size', 'zoom', 'text size'], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_UI_LANGUAGE', keys: ['OUROBOROS_UI_LANGUAGE'], page: 'appearance', fold: false,
        name: 'Language', meta: 'Menus and system messages, on every device. Ouroboros answers in the language you write.', more: '',
        control: { kind: 'custom' }, aliases: ['Interface language', 'translation', 'Other'], writer: 'language', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'appearance:translations', keys: [], page: 'appearance', fold: true,
        name: 'Translations', meta: 'Import a translation file, export this language, or generate its translations again.', more: '',
        control: { kind: 'custom' }, aliases: ['Import JSON', 'Export', 'Regenerate'], writer: '', codec: '', confirm: '', hiddenWhen: '' },

    // Notifications: this device's choices (notifications.js writes them; `control.pref` names its preference).
    { id: 'notify:enabled', keys: [], page: 'notifications', fold: false, name: 'Notify me on this device', meta: '', more: '',
        control: { kind: 'custom', as: 'switch', pref: 'enabled' }, aliases: ['Enable notifications'], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:needs_answer', keys: [], page: 'notifications', fold: false, name: 'A question waits for you', meta: '', more: '',
        control: { kind: 'custom', as: 'switch', pref: 'needs_answer' }, aliases: ['A question or decision is waiting for you'], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:task_done', keys: [], page: 'notifications', fold: false, name: 'A task finished or stopped', meta: '', more: '',
        control: { kind: 'custom', as: 'switch', pref: 'task_done' }, aliases: [], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:important', keys: [], page: 'notifications', fold: false, name: 'Ouroboros writes while it works',
        meta: 'Its messages while it works, its reminders and skill notices.', more: '',
        control: { kind: 'custom', as: 'switch', pref: 'important' }, aliases: ['reminders', 'skill notices'], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:main_reply', keys: [], page: 'notifications', fold: false, name: 'Ordinary replies in Main', meta: '', more: '',
        control: { kind: 'custom', as: 'switch', pref: 'main_reply' }, aliases: [], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:sound', keys: [], page: 'notifications', fold: false, name: 'Sound', meta: 'Off asks the system for silent alerts.', more: '',
        control: { kind: 'custom', as: 'switch', pref: 'sound' }, aliases: [], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:tone_volume', keys: [], page: 'notifications', fold: false, name: 'App tone volume',
        meta: 'Only the soft tone the app plays itself. The system sets the volume of its own alerts.', more: '',
        control: { kind: 'custom' }, aliases: ['Volume', 'Preview tone'], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:show_text', keys: [], page: 'notifications', fold: false, name: 'Show the message text',
        meta: 'Off shows only what kind of event it is.', more: '',
        control: { kind: 'custom', as: 'switch', pref: 'show_text' }, aliases: [], writer: 'device', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:test', keys: [], page: 'notifications', fold: false, name: 'Try it', meta: '', more: '',
        control: { kind: 'custom' }, aliases: ['Send a test notification'], writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'notify:places', keys: [], page: 'notifications', fold: false, name: 'Telegram and other places',
        meta: 'What Ouroboros sends there is set with each place, in Circles.', more: '',
        control: { kind: 'door', to: 'page:circles' }, aliases: [], writer: '', codec: '', confirm: '', hiddenWhen: '' },

    // Voice and calls: no setting of its own. Two doors to Main say the saved choice and where it is made; a skill that
    // registered a live conversation gets a door to its own form, drawn by the page from the contributions store.
    { id: 'voice:dictation', keys: [], page: 'voice', fold: false, name: 'Dictation',
        meta: 'Chosen at the message field: +, then Add dictation.', more: '',
        control: { kind: 'door', to: 'main:context' }, aliases: ['speech to text', 'microphone', 'Whisper'], writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'voice:read-aloud', keys: [], page: 'voice', fold: false, name: 'Read aloud',
        meta: 'Chosen in a reply’s menu: Read aloud, then its voice.', more: '',
        control: { kind: 'door', to: 'main:context' }, aliases: ['voice', 'text to speech'], writer: '', codec: '', confirm: '', hiddenWhen: '' },

    // Host computer: the host's two switches (settings_autostart.js), who can reach it, and doors to its two pages.
    { id: 'computer:autostart', keys: [], page: 'computer', fold: false, name: 'Start when I sign in', meta: '', more: '',
        control: { kind: 'custom', as: 'switch' }, aliases: ['Start on sign-in', 'autostart', 'startup'], writer: 'host', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_DESKTOP_KEEP_RUNNING', keys: ['OUROBOROS_DESKTOP_KEEP_RUNNING'], page: 'computer', fold: false,
        name: 'Keep running when the window is closed',
        meta: 'Tasks, schedules and Telegram keep working. An icon brings the window back or quits.', more: '',
        control: { kind: 'custom', as: 'switch' }, aliases: ['background', 'Keep running when the window closes'], writer: 'host', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_SERVER_HOST', keys: ['OUROBOROS_SERVER_HOST'], page: 'computer', fold: false,
        name: 'Open Ouroboros from', meta: '', more: '',
        control: { kind: 'strip', options: [
            { value: '127.0.0.1', label: 'Only here', note: 'Only this computer.' },
            { value: '0.0.0.0', label: 'My network', note: 'Any device on your network, with the password.' }] },
        aliases: ['Server Bind Host', 'Network Gate', 'Open to the network', 'LAN', '0.0.0.0', '127.0.0.1'],
        writer: 'generic', codec: 'network', confirm: 'openNetwork', hiddenWhen: '' },
    { id: 'OUROBOROS_NETWORK_PASSWORD', keys: ['OUROBOROS_NETWORK_PASSWORD'], page: 'computer', fold: false,
        name: 'Password', meta: 'Asked on every other device.', more: '',
        control: { kind: 'secret' }, aliases: ['Network Password'], writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'computer:address', keys: [], page: 'computer', fold: false, name: 'Address for other devices',
        meta: 'Type it in a browser on the same network.', more: '',
        control: { kind: 'custom' }, aliases: ['LAN URL', 'Copy link'], writer: '', codec: '', confirm: '', hiddenWhen: 'noLanAddress' },
    { id: 'computer:advanced', keys: [], page: 'computer', fold: false, name: 'Advanced',
        meta: 'Tasks at once, a tool\u2019s time, the interface folder, certificates.', more: '',
        control: { kind: 'door', to: 'computer/advanced' }, aliases: [], writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'computer:about', keys: [], page: 'computer', fold: false, name: 'About', meta: '', more: '',
        control: { kind: 'door', to: 'computer/about' }, aliases: ['version', 'licences'], writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_MAX_WORKERS', keys: ['OUROBOROS_MAX_WORKERS'], page: 'computer/advanced', fold: false,
        name: 'Tasks at once', meta: 'A number caps the tasks acting at once. No limit: this computer\u2019s memory decides.',
        more: 'With no limit a new project process starts while one more fits in memory. The cap counts acting tasks, not accepted waits '
            + 'and sleeps: a sleeping task yields its place, and one that returns warm can exceed the cap. Conversation runs separately.',
        control: { kind: 'number', min: 1, noLimit: true, empty: 'no limit' }, aliases: ['Max Workers', 'workers', 'acting tasks', 'memory'],
        writer: 'generic', codec: 'ownerCap', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_TOOL_TIMEOUT_SEC', keys: ['OUROBOROS_TOOL_TIMEOUT_SEC'], page: 'computer/advanced', fold: false,
        name: 'A built-in tool may take', meta: 'Seconds one call of a tool may run, unless the tool sets its own.', more: '',
        control: { kind: 'number', unit: 's', min: 1 },
        aliases: ['Tool Timeout (s)', 'Tool timeout'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_UI_DIR', keys: ['OUROBOROS_UI_DIR'], page: 'computer/advanced', fold: false,
        name: 'Interface folder', meta: 'Empty serves the built-in interface.',
        more: 'none: no main page, for an interface hosted separately behind the same address. Otherwise an absolute or ~ path, on the '
            + 'computer that runs Ouroboros, to a trusted folder with its own index.html; a path that cannot be served keeps the built-in '
            + 'interface and says why. After the restart the built-in page reloads into the new choice; a page from a folder or another host '
            + 'refreshes itself and only reconnects. To return to the built-in interface, clear this field (from any interface, or in '
            + 'settings.json while Ouroboros is stopped), restart, and open the Ouroboros address again. An OUROBOROS_UI_DIR environment '
            + 'value shows here until a choice is saved; a saved choice, empty included, wins.',
        control: { kind: 'text', empty: 'the built-in interface' }, aliases: ['Interface directory', 'Main Interface', 'OUROBOROS_UI_DIR', 'Serving now'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_EXTRA_CA_BUNDLE', keys: ['OUROBOROS_EXTRA_CA_BUNDLE'], page: 'computer/advanced', fold: false,
        name: 'Extra certificate bundle', meta: 'Leave empty unless your network or provider needs an extra CA. Use only certificates from an organization you trust.',
        more: 'Enter the full path to a regular PEM file with only CERTIFICATE blocks, and keep it in place. '
            + 'Affected clients can trust certificates from this CA for any HTTPS host. This covers model providers, HTTPS MCP, the app’s pinned Node and Claudexor downloads, '
            + 'and the local Claudexor engine, its Node programs (including installers), and Codex. '
            + 'Codex sign-in and clean Codex sessions receive the file only when the running engine forwards it; older engines do not. '
            + 'To apply the change to the local engine, use Restart Claudexor on a provider page under Subscriptions.',
        control: { kind: 'text', empty: 'none' }, aliases: ['Extra CA bundle', 'Extra CA Certificates', 'PEM', 'certificate'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'computer:reset', keys: [], page: 'computer/about', fold: true, name: 'Reset all data',
        meta: 'Clears saved conversations, memory and settings. Earlier Project notes are set aside. Code and working folders stay.', more: '',
        control: { kind: 'custom' }, aliases: ['Danger Zone', 'Erase all data', 'Reset All Data'], writer: '', codec: '', confirm: '', hiddenWhen: '' },

    // Dashboard › Consciousness: the card "On its own" (the first four, then its fold), then the four doors of "Around it".
    // The strip's labels are AUTONOMY_LEVELS (consciousness_autonomy.js); a test keeps the two equal. A row without a
    // meta says its value in its own words on the tab (the chosen level, the range in minutes or hours).
    { id: 'OUROBOROS_CONSCIOUSNESS_AUTONOMY', keys: ['OUROBOROS_CONSCIOUSNESS_AUTONOMY'], page: 'consciousness', fold: false,
        name: 'How far it goes', meta: '', more: '',
        control: { kind: 'strip', options: [{ value: 'observe', label: 'Advises' }, { value: 'act', label: 'Acts' },
            { value: 'full', label: 'Changes itself' }] },
        aliases: ['Autonomy', 'Consciousness autonomy', 'Changes itself', 'Evolves'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_BG_WAKEUP', keys: ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX'], page: 'consciousness', fold: false,
        name: 'Wakes every', meta: '', more: '',
        // Read and typed in minutes while both bounds are whole minutes, else in seconds as stored (owner 27.11.2026); a
        // minute may have decimals, so every second stays reachable. The value, its write, receipt and Undo are seconds.
        // An empty longest wait is the shipped default: how long to sleep is its own choice (owner 22.12.2026).
        control: { kind: 'pair', min: 60, empty: ['', 'no limit'], units: [
            { unit: 'min', factor: 60, labels: ['Shortest wait, in minutes', 'Longest wait, in minutes'] },
            { unit: 's', factor: 1, labels: ['Shortest wait, in seconds', 'Longest wait, in seconds'] }] },
        aliases: ['Shortest wake interval (s)', 'Longest wake interval (s)', 'wake interval', 'minutes'],
        writer: 'wakeRange', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_CONSCIOUSNESS_MAX_TASKS', keys: ['OUROBOROS_CONSCIOUSNESS_MAX_TASKS'], page: 'consciousness', fold: false,
        name: 'Own tasks at once', meta: 'Zero: it thinks and writes, and starts no tasks.', more: '',
        control: { kind: 'number', min: 0, max: 32 },
        aliases: ['Max concurrent tasks', 'its own tasks'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'consciousness-allowance', keys: [], page: 'consciousness', fold: false,
        name: 'Consciousness per 24 hours', meta: 'With the other limits, in Costs.', more: '',
        control: { kind: 'door' },
        aliases: [],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_PRESENCE_MAX_ACTIVE', keys: ['OUROBOROS_PRESENCE_MAX_ACTIVE'], page: 'consciousness', fold: true,
        name: 'Concurrent conversations', meta: 'Places it talks in at the same time. Others wait their turn.', more: '',
        control: { kind: 'number', min: 1, max: 20 },
        aliases: ['conversations at once'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'consciousness-model', keys: [], page: 'consciousness', fold: false,
        name: 'Model', meta: '', more: '',
        control: { kind: 'door' },
        aliases: [],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'consciousness-safety', keys: [], page: 'consciousness', fold: false,
        name: 'Safety checks', meta: '', more: '',
        control: { kind: 'door' },
        aliases: [],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'consciousness-places', keys: [], page: 'consciousness', fold: false,
        name: 'Where it lives', meta: 'Its places, their words and their circles.', more: '',
        control: { kind: 'door', to: 'page:circles' },
        aliases: [],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'consciousness-evolution', keys: [], page: 'consciousness', fold: false,
        name: 'Improving itself', meta: '', more: '',
        control: { kind: 'door' },
        aliases: [],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },

    // Dashboard › Evolution: whether a cycle may follow your tasks (one choice over two keys, said in its own words on
    // the tab), its floor, and its standing direction (a card of its own). An installed package leaves all three out.
    { id: 'OUROBOROS_POST_TASK_EVOLUTION', keys: ['OUROBOROS_POST_TASK_EVOLUTION', 'OUROBOROS_POST_TASK_EVOLUTION_CADENCE'],
        page: 'evolution', fold: false,
        name: 'After finishing your tasks', meta: '', more: '',
        control: { kind: 'custom', options: [{ value: 'off', label: 'Never' }, { value: 'llm', label: 'After each task' },
            { value: 'every_n', label: 'Every N tasks' }] },
        aliases: ['Post-Task Self-Evolution', 'Every N Tasks', 'evolution cadence'],
        writer: 'evolutionWhen', codec: 'evolutionWhen', confirm: '', hiddenWhen: 'installedPackage' },
    { id: 'OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD', keys: ['OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD'], page: 'evolution', fold: false,
        name: 'Start only above', meta: 'Budget that must be left before a cycle starts. 0 sets no floor.', more: '',
        control: { kind: 'number', unit: '$', min: 0 },
        aliases: ['Post-task Start Floor (USD)', 'start floor'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: 'installedPackage' },
    { id: 'OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE', keys: ['OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE'], page: 'evolution', fold: false,
        name: 'What to work on', meta: 'A standing direction added to every cycle. Empty leaves the choice to Ouroboros.', more: '',
        control: { kind: 'text' },
        aliases: ['Standing Objective (optional)', 'standing objective'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: 'installedPackage' },

    // Dashboard › Updates: which official branch Update follows, each choice with its sentence. Its line of its own
    // is where "Reading…" and "Could not be read" stand, so the choices under it never move when a read lands. An
    // install that something else updates, its organization or a package installer, leaves the row out.
    { id: 'OUROBOROS_UPDATE_CHANNEL', keys: ['OUROBOROS_UPDATE_CHANNEL'], page: 'updates', fold: false,
        name: 'Which updates', meta: 'What Update installs.', more: '',
        control: { kind: 'custom', options: [
            { value: 'stable', label: 'Stable', note: 'Released versions. The main branch.' },
            { value: 'qa', label: 'QA', note: 'Release candidates. The ouroboros-stable branch.' },
            { value: 'development', label: 'Development', note: 'Every change as it lands. The ouroboros branch.' }] },
        aliases: ['Update Channel', 'Channel', 'release channel'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: 'managedDeployment' },

    // Dashboard › Storage: how long finished work is kept, the first row of its Cleanup card.
    { id: 'OUROBOROS_GC_RETENTION_DAYS', keys: ['OUROBOROS_GC_RETENTION_DAYS'], page: 'storage', fold: false,
        name: 'Keep finished work for', meta: 'Older worktrees and task files are removed. Project folders stay.', more: '',
        control: { kind: 'number', unit: 'days', min: 1, max: 365 },
        aliases: ['GC Retention (days)', 'retention'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },

    // Extensions › Sources › Skill sources (settings_extension_forms.js), opened from the Sources page and from search.
    { id: 'OUROBOROS_SKILLS_REPO_PATH', keys: ['OUROBOROS_SKILLS_REPO_PATH'], page: 'skill-sources', fold: false,
        name: 'Skills folder', meta: 'One more folder of skills on this computer. Ouroboros reads it and never clones or pulls it.', more: '',
        control: { kind: 'text' },
        aliases: ['External Skills Repo', 'Skills Repo Path', 'skills repository'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_CLAWHUB_REGISTRY_URL', keys: ['OUROBOROS_CLAWHUB_REGISTRY_URL'], page: 'skill-sources', fold: false,
        name: 'ClawHub address', meta: 'Change it only for a mirror of your own. The host must be clawhub.ai or localhost.', more: '',
        control: { kind: 'text' },
        aliases: ['ClawHub Marketplace', 'Registry URL', 'ClawHub Registry URL'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },

    // Extensions › MCP servers (mcp_settings.js, page `tools`): the tool client's switch, where else outside abilities
    // live, then the fold (the servers' wait and two actions). The servers are a list the page draws (HAND_WRITTEN).
    { id: 'MCP_ENABLED', keys: ['MCP_ENABLED'], page: 'tools', fold: false,
        name: 'Use MCP servers', meta: 'Off takes every server out of new requests at once.', more: '',
        control: { kind: 'switch' },
        aliases: ['Enable MCP client', 'MCP client', 'Use tool servers'],
        writer: 'generic', codec: 'bool', confirm: '', hiddenWhen: '' },
    { id: 'tools:door:circles', keys: [], page: 'tools', fold: false,
        name: 'Circles', meta: 'Chats and channels Ouroboros lives in.', more: '',
        control: { kind: 'door', to: 'page:circles' },
        aliases: [],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'MCP_TOOL_TIMEOUT_SEC', keys: ['MCP_TOOL_TIMEOUT_SEC'], page: 'tools', fold: true,
        name: 'An MCP server may take', meta: 'Seconds one listing or one call of a server may wait for its answer.', more: '',
        control: { kind: 'number', unit: 's', min: 1 },
        aliases: ['Per-tool timeout (s)', 'Per-tool timeout', 'MCP timeout', 'A tool server may take'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'tools:import', keys: [], page: 'tools', fold: true,
        name: 'Import MCP servers', meta: 'An mcp.json, as in Claude Code, Cursor or Codex.', more: '',
        control: { kind: 'custom', label: 'Import' },
        aliases: ['Import mcp.json', 'Bring servers from a file'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'tools:refresh', keys: [], page: 'tools', fold: true,
        name: 'List every server again', meta: 'Asks each saved server for its tools. No tool is called.', more: '',
        control: { kind: 'custom', label: 'Refresh all' },
        aliases: ['Refresh all', 'Refresh catalog'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },

    // Settings › Models (settings_models.js): the rows around the roles, then the fold; how images reach a model stands
    // under Vision model among the roles. The roles themselves are lines the page draws (HAND_WRITTEN). Context is
    // the room's: the door shows the install's value and opens Main.
    { id: 'OUROBOROS_RETURN_AFTER_OVERLOAD', keys: ['OUROBOROS_RETURN_AFTER_OVERLOAD'], page: 'models', fold: false,
        name: 'Return to the primary model after overload', meta: 'After the delay reported by Claudexor, try the primary once on the next new request.',
        more: 'For new tasks. When Claudexor reports an overload with a retry time, a fallback can keep working. Only a complete reply switches the task back. No extra request is sent to check availability. If an answer is lost, the usual recovery rules apply and another request may cost money.',
        control: { kind: 'switch' }, aliases: ['Fallback', 'Retry-After', 'Automatic return'],
        writer: 'generic', codec: 'bool', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_IMAGE_INPUT_MODE', keys: ['OUROBOROS_IMAGE_INPUT_MODE'], page: 'models', fold: false,
        name: 'Images for models', meta: 'Auto asks a vision model to describe them.',
        more: 'Auto sends images unless the model says it has no vision; then a vision model writes a caption, or a short note takes the image’s place. Always send sends them even then; an image the provider refuses becomes a note. Always describe replaces every image with a caption. Leave out replaces it with a note and starts no caption work. The local model and GigaChat cannot carry images in any mode.',
        control: { kind: 'select', options: [{ value: 'auto', label: 'Auto' }, { value: 'caption', label: 'Always describe' },
            { value: 'inline', label: 'Always send' }, { value: 'off', label: 'Leave out' }] },
        aliases: ['Images for models without vision', 'When a model cannot read images', 'Image Input', 'Caption', 'Inline',
            'Pictures for models that cannot see'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'models:context', keys: [], page: 'models', fold: false,
        name: 'Context', meta: 'Set under the message field in Main. Project rooms and running work keep their own.', more: '',
        control: { kind: 'door', to: 'main:context' },
        aliases: ['Context Mode', 'Nano', 'Low', 'Max'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'models:local', keys: [], page: 'models', fold: false,
        name: 'Local model', meta: 'A model file that runs on this computer.', more: '',
        control: { kind: 'door', to: 'models/local' },
        aliases: ['Local Model Runtime', 'GGUF'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    // Claude Code models for Main are turned on on Claude Code's own page (OUROBOROS_CLAUDE_MODEL_SOURCE): a door there.
    { id: 'models:claude-source', keys: [], page: 'models', fold: false,
        name: 'Claude Code models', meta: 'Turned on under Accounts and keys › Claude Code, with its conditions.', more: '',
        control: { kind: 'door', to: 'accounts/claude' },
        aliases: ['Use Claude Code for Main'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'models:catalogue', keys: [], page: 'models', fold: false,
        name: 'Model catalog', meta: 'The models your accounts and keys offer.', more: '',
        control: { kind: 'custom', label: 'Read again' },
        aliases: ['Refresh model catalog', 'Model catalogue'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_PROMPT_CACHE_TTL', keys: ['OUROBOROS_PROMPT_CACHE_TTL'], page: 'models', fold: true,
        name: 'Prompt cache kept for', meta: 'On Anthropic routes, between calls.',
        more: 'One hour asks to keep the stable part across long waits and reviews. On the Anthropic API, a one-hour write costs twice the base input price instead of 1.25 times. Claude Code receives the request when its engine offers this option. Default sends no lifetime of its own. Codex and other OpenAI routes keep their own cache lifetime, which this does not reach.',
        control: { kind: 'strip', options: [{ value: 'default', label: 'Default' }, { value: '5m', label: '5 min' }, { value: '1h', label: '1 hour' }] },
        aliases: ['Prompt Cache TTL', 'cache'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_MODEL_MAX_CONCURRENCY', keys: ['OUROBOROS_MODEL_MAX_CONCURRENCY'], page: 'models', fold: true,
        name: 'Requests at once per model', meta: 'Direct API and local-model requests, counted per model, key and server; on a local engine, per server. Not set: 1 for the built-in model and for your own server once it has said it is a local engine (llama.cpp, vLLM, LM Studio, Ollama) and the app reaches it directly, no limit for API models. 0 or less: no limit for any.',
        more: 'A request over the limit waits in line until a slot frees, the work is stopped, or its own deadline passes; it is never sent elsewhere for waiting. On a local engine the app reaches directly, your own turn goes first: when every slot is taken (always, with Not set), a background request already running gives the model up and runs again after it. Routes your subscriptions serve are not limited here.',
        control: { kind: 'number', integer: true, empty: 'not set' },
        aliases: ['Concurrent Requests per Model', 'concurrency'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_STANDING_TOOLS', keys: ['OUROBOROS_STANDING_TOOLS'], page: 'models', fold: true,
        name: 'Standing tools from task start',
        meta: 'Extra built-in tool or extension skill names loaded in Low and Max from task start (comma-separated). Nano keeps its compact set.',
        more: 'Tools outside the standing set stay callable from round one via call_tool without changing the request tools array. Applies to new tasks.',
        control: { kind: 'text' },
        aliases: ['Standing tools', 'Schemas from task start', 'Tool residency', 'OUROBOROS_STANDING_TOOLS'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },

    // Settings › Models › Local model (settings_local_model.js): what Start launches. A saved change applies when
    // the local model is stopped and started again, never by restarting Ouroboros.
    { id: 'LOCAL_MODEL_SOURCE', keys: ['LOCAL_MODEL_SOURCE'], page: 'models/local', fold: false,
        name: 'Model', meta: 'A Hugging Face repository, or the path of a GGUF file on this computer.', more: '',
        control: { kind: 'text' },
        aliases: ['Model Source', 'GGUF'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'LOCAL_MODEL_FILENAME', keys: ['LOCAL_MODEL_FILENAME'], page: 'models/local', fold: false,
        name: 'File in the repository', meta: 'The GGUF file to take from a Hugging Face repository.', more: '',
        control: { kind: 'text' },
        aliases: ['GGUF Filename (for HF repos)', 'GGUF Filename'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'LOCAL_MODEL_CONTEXT_LENGTH', keys: ['LOCAL_MODEL_CONTEXT_LENGTH'], page: 'models/local', fold: false,
        name: 'Context length', meta: 'Tokens the model is started with. 0 starts it with 80000.', more: '',
        control: { kind: 'number', min: 0 },
        aliases: ['Context Length'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'LOCAL_MODEL_N_GPU_LAYERS', keys: ['LOCAL_MODEL_N_GPU_LAYERS'], page: 'models/local', fold: true,
        name: 'Layers on the GPU', meta: '-1 puts every layer there when the runtime finds a GPU; 0 keeps the model on the processor.', more: '',
        control: { kind: 'number', min: -1 },
        aliases: ['GPU Layers (-1 = all)', 'GPU Layers'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'LOCAL_MODEL_PORT', keys: ['LOCAL_MODEL_PORT'], page: 'models/local', fold: true,
        name: 'Port', meta: 'Where the local model listens on this computer.', more: '',
        control: { kind: 'number', min: 1, max: 65535, integer: 'exact' },  // as Start reads it (`launchPort`)
        aliases: ['Local model port'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'LOCAL_MODEL_CHAT_FORMAT', keys: ['LOCAL_MODEL_CHAT_FORMAT'], page: 'models/local', fold: true,
        name: 'Chat format', meta: 'Empty lets the model file say it.', more: '',
        control: { kind: 'text' },
        aliases: ['Chat Format'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    // Settings › Agents: the roster (its page draws the switch and the list of agents and writes them), then the fold.
    { id: 'OUROBOROS_SUBAGENTS', keys: ['OUROBOROS_SUBAGENTS'], page: 'agents', fold: false,
        name: 'Subagents', meta: 'Ouroboros decides when to delegate. Off stops it in every room.', more: '',
        control: { kind: 'custom' },
        aliases: ['Delegation', 'Available subagents', 'Subagents', 'Hand work to helpers', 'Reviewers', 'Agents list'],
        writer: 'checker', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS', keys: ['OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS'], page: 'agents', fold: true,
        name: 'Subagents may change files', meta: 'Auto follows Access.',
        more: 'Whether a subagent may write in its own worktree, an outside folder or a new project. Read-only subagents stay available.',
        control: { kind: 'strip', options: [{ value: 'false', label: 'Off' }, { value: '', label: 'Auto' }, { value: 'true', label: 'On' }] },
        aliases: ['Allow mutative subagents', 'write access', 'Helpers may change files'],
        writer: 'generic', codec: 'helperMutation', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT', keys: ['OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT'], page: 'agents', fold: true,
        name: 'At once, for one task',
        meta: 'A number caps the subagents one task runs at once. No limit: Ouroboros decides; this computer\u2019s memory still limits.',
        more: 'The number counts acting subagents: one that waits or sleeps yields its place. One task never has more than 500 waiting and running at once.',
        control: { kind: 'number', min: 1, max: 500, noLimit: true, empty: 'no limit' },
        aliases: ['Active subagents per root', 'Active at once per task'],
        writer: 'generic', codec: 'ownerCap', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_MAX_SUBAGENT_DEPTH', keys: ['OUROBOROS_MAX_SUBAGENT_DEPTH'], page: 'agents', fold: true,
        name: 'Nested subagents', meta: 'How many levels deep. 0 turns subagents off.', more: '',
        control: { kind: 'number', min: 0, max: 10 },
        aliases: ['Subagent depth', 'Depth', 'Helpers of helpers'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_SUBAGENT_WORKTREE_ROOT', keys: ['OUROBOROS_SUBAGENT_WORKTREE_ROOT'], page: 'agents', fold: true,
        name: 'Worktrees folder', meta: 'Blank: ~/Ouroboros/subagent_worktrees. Old worktrees are cleaned up.', more: '',
        control: { kind: 'text' },
        aliases: ['Subagent worktree root', 'worktrees', 'Folder for working copies'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OUROBOROS_SUBAGENT_PROJECTS_ROOT', keys: ['OUROBOROS_SUBAGENT_PROJECTS_ROOT'], page: 'agents', fold: true,
        name: 'Folder for new projects', meta: 'Choose a writable folder separate from Ouroboros data and code. Blank uses the installation default. Projects are kept.', more: '',
        control: { kind: 'text' },
        aliases: ['Subagent projects root (genesis)', 'projects root'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    // Accounts and keys (settings_accounts.js composes the page): after the subscriptions and the API keys, which are
    // lists the page draws (HAND_WRITTEN), the keys Ouroboros itself uses. A stored key is a `secret` row: it says
    // only whether a value is saved (settings_secrets.js). The keys skills asked for and the owner's own keys are
    // rows of the same kind that the page learns of when it reads. The legacy base address stands in the fold of the
    // OpenAI key's page.
    { id: 'GITHUB_TOKEN', keys: ['GITHUB_TOKEN'], page: 'accounts', fold: false,
        name: 'GitHub token', meta: 'Gives tools access to issues and pull requests without connecting a code copy.', more: '',
        control: { kind: 'secret' }, aliases: ['GitHub Token', 'Stored Secrets', 'Secrets', 'personal access token', 'PAT'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'GITHUB_REPO', keys: ['GITHUB_REPO'], page: 'accounts', fold: false,
        name: 'GitHub code copy', meta: 'Optional destination for changes to Ouroboros itself.', more: '',
        control: { kind: 'door', to: 'accounts/github-code' }, aliases: ['GitHub Repo', 'Source Control', 'repository', 'owner/repo-name'],
        writer: '', codec: '', confirm: '', hiddenWhen: '' },
    { id: 'OPENAI_BASE_URL', keys: ['OPENAI_BASE_URL'], page: 'accounts/key/openai', fold: true,
        name: 'Legacy base address', meta: 'An older OpenAI-style server reached with the OpenAI key. Empty uses OpenAI itself.',
        more: 'For installs that still use one. A new custom server gets its own key under OpenAI Compatible. '
            + 'Built-in web search works only with OpenAI itself, so keep this empty when you want it.',
        control: { kind: 'text', empty: 'none' }, aliases: ['Legacy OpenAI Base URL', 'Legacy Compatibility', 'OPENAI_BASE_URL'],
        writer: 'generic', codec: '', confirm: '', hiddenWhen: '' },
    // Claude Code's page (claude_model_source.js draws the row with what the engine offers now): whether the engine
    // Ouroboros starts offers Claude Code as a model source (claudexor_model_source.py). Only that start reads it.
    { id: 'OUROBOROS_CLAUDE_MODEL_SOURCE', keys: ['OUROBOROS_CLAUDE_MODEL_SOURCE'], page: 'accounts/claude', fold: false,
        name: 'Claude Code as a Main model source',
        meta: 'For your own use on this computer, only if Anthropic\'s terms allow it for your account: Ouroboros has '
            + 'no confirmation that they do.',
        more: 'Each call starts the unmodified claude program with the whole conversation, so it is slower than an '
            + 'API. It draws on the same plan limits as Claude Code agents and reviews; the program may retry or '
            + 'continue inside a call and use more of them. ' + CLAUDE_USAGE_NOTICE + '\n\n'
            + 'A text reply that is cut off and resumed returns no text. Images go inline, up to 5 MiB each, and only '
            + 'the newest 20 of a conversation; a PDF, audio or video file is left out with a note.\n\n'
            + 'Leave the Main model’s Context window blank for automatic sizing. Before the engine reports a limit, '
            + 'Ouroboros plans for up to 1M tokens including the reply. You can enter a limit your account confirms '
            + 'for that model, including any [1m] suffix. No output limit is sent, so Max output tokens only affects the '
            + 'room Ouroboros keeps for a reply. A request that still does not fit is shortened, in Low context if '
            + 'needed, and that work stays in Low until it ends.\n\n'
            + 'Every client of this Claudexor that has its token can use the source, through a tunnel too: keep the '
            + 'token private and give no one else access. Sign in to your own claude.ai account in a Claude Code '
            + 'profile managed by this Claudexor. Your regular terminal login, API keys and manually supplied OAuth '
            + 'tokens won’t work here.',
        control: { kind: 'switch' }, aliases: ['Claude Code model source', 'claude -p', 'Claude subscription for Main'],
        writer: 'generic', codec: 'bool', confirm: 'claudeSourceOn', hiddenWhen: '',
        effectWords: { next_task_engine: 'applies when Ouroboros next starts Claudexor' } },
];

/** Rows drawn by their page's own code: `{ id, keys, page }`, read by search and by the "one key, one control" test.
 *  One that has words carries them here (`name`, `meta`, `aliases`), and names its `writer` when its keys are written. */
export const HAND_WRITTEN = [
    // Accounts and keys: the API keys are a list of heads, each opening its key's page (settings_connections.js). A
    // provider's built-in key is its flat settings, written by that page's Save; the keys added beside it are the
    // entries of OUROBOROS_CONNECTIONS, written one at a time by a head's switch and by a key's Save and Remove.
    { id: 'OUROBOROS_CONNECTIONS', keys: ['OUROBOROS_CONNECTIONS'], page: 'accounts', name: 'API keys',
        meta: 'A role or an agent names the key it uses.', aliases: ['Add key', 'Providers', 'API key'] },
    { id: 'accounts:key:openrouter', keys: ['OPENROUTER_API_KEY'], page: 'accounts/key/openrouter', name: 'OpenRouter key', aliases: ['OpenRouter'] },
    { id: 'accounts:key:openai', keys: ['OPENAI_API_KEY', 'OPENAI_API_SURFACE'], page: 'accounts/key/openai', name: 'OpenAI key',
        aliases: ['OpenAI', 'Responses API', 'Chat Completions API'] },
    { id: 'accounts:key:anthropic', keys: ['ANTHROPIC_API_KEY'], page: 'accounts/key/anthropic', name: 'Anthropic key', aliases: ['Anthropic'] },
    { id: 'accounts:key:openai-compatible', keys: ['OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_COMPATIBLE_API_KEY', 'OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED', 'OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE'],
        page: 'accounts/key/openai-compatible', name: 'OpenAI Compatible key', aliases: ['OpenAI Compatible', 'Custom OpenAI-style endpoint', 'Base URL'] },
    { id: 'accounts:key:cloudru', keys: ['CLOUDRU_FOUNDATION_MODELS_API_KEY', 'CLOUDRU_FOUNDATION_MODELS_BASE_URL'], page: 'accounts/key/cloudru',
        name: 'Cloud.ru key', aliases: ['Cloud.ru Foundation Models', 'More providers'] },
    { id: 'accounts:key:minimax', keys: ['MINIMAX_API_KEY', 'MINIMAX_REGION'], page: 'accounts/key/minimax', name: 'MiniMax key', aliases: ['MiniMax', 'More providers'] },
    { id: 'accounts:key:deepseek', keys: ['DEEPSEEK_API_KEY'], page: 'accounts/key/deepseek', name: 'DeepSeek key', aliases: ['DeepSeek', 'More providers'] },
    { id: 'accounts:key:zai', keys: ['ZAI_API_KEY', 'ZAI_PLAN'], page: 'accounts/key/zai', name: 'Z.ai key', aliases: ['Z.ai (GLM)', 'GLM', 'More providers'] },
    { id: 'accounts:key:aimlapi', keys: ['AIMLAPI_API_KEY'], page: 'accounts/key/aimlapi', name: 'AI/ML API key', aliases: ['AI/ML API', 'AIMLAPI', 'More providers'] },
    { id: 'accounts:key:gigachat', keys: ['GIGACHAT_CREDENTIALS', 'GIGACHAT_SCOPE', 'GIGACHAT_USER', 'GIGACHAT_PASSWORD', 'GIGACHAT_BASE_URL', 'GIGACHAT_VERIFY_SSL_CERTS'],
        page: 'accounts/key/gigachat', name: 'GigaChat key', aliases: ['GigaChat', 'More providers'] },
    // Claudexor engines (settings_computers.js): each saved server engine is a head opening its page
    // (settings_engine_connections.js); a page's Accepts new sessions, Save and Remove write one entry of
    // OUROBOROS_ENGINE_CONNECTIONS, and Connect binds the owner's trust to the checked store (OUROBOROS_ENGINE_TRUST).
    { id: 'OUROBOROS_ENGINE_CONNECTIONS', keys: ['OUROBOROS_ENGINE_CONNECTIONS'], page: 'engines', name: 'Claudexor engines',
        meta: 'Where Claude Code, Codex, Cursor and subscription models run. Models paid by key use no engine.',
        aliases: ['Add engine', 'Computers', 'Remote engine', 'SSH', 'VPS', 'Server', 'Claudexor'], writer: 'generic' },
    { id: 'OUROBOROS_ENGINE_TRUST', keys: ['OUROBOROS_ENGINE_TRUST'], page: 'engines', name: 'Trusted engines',
        meta: 'The engine each trust was given to, as its check proved it', aliases: [], writer: 'generic' },
    // Where new sessions start (remote_placement): the engines' default and each agent's own Engine field.
    { id: 'OUROBOROS_NEW_SESSIONS_COMPUTER', keys: ['OUROBOROS_NEW_SESSIONS_COMPUTER'], page: 'engines', name: 'Default engine for agents',
        meta: 'Who decides where it runs: a request in chat first, then the agent, then Settings.',
        aliases: ['Engine', 'Computer', 'Run on server'], writer: 'generic' },
    { id: 'OUROBOROS_SUBAGENT_COMPUTERS', keys: ['OUROBOROS_SUBAGENT_COMPUTERS'], page: 'agents', name: 'Engine',
        meta: 'Who decides where it runs: a request in chat first, then the agent, then Settings.', aliases: ['Computer'], writer: 'generic' },
    // Extensions › MCP servers: the list of tool servers, a head each; a head's switch and a server's Save write one entry.
    { id: 'MCP_SERVERS', keys: ['MCP_SERVERS'], page: 'tools', name: 'MCP servers', aliases: ['MCP Servers', 'Add server', 'Tool servers'], writer: 'generic' },
    // Settings › Models: a line per role, each opening its own page. The routes of Main, Light and the Safety
    // Supervisor, their Local flags and the three maps of per-role choices are the checker's keys.
    { id: 'models:main', keys: ['OUROBOROS_MODEL', 'USE_LOCAL_MAIN'], page: 'models', name: 'Main model',
        meta: 'Leads your chats and tasks.', aliases: ['Main', 'Model Routing'], writer: 'checker' },
    { id: 'models:fallbacks', keys: ['OUROBOROS_MODEL_FALLBACKS', 'USE_LOCAL_FALLBACK'], page: 'models', name: 'Fallback models',
        meta: 'Ouroboros tries these in order. A wait starts only when none of them answers.',
        aliases: ['Fallback', 'Add fallback', 'If Main cannot answer'], writer: 'generic' },
    { id: 'models:light', keys: ['OUROBOROS_MODEL_LIGHT', 'USE_LOCAL_LIGHT'], page: 'models', name: 'Light',
        meta: 'Small jobs: titles, summaries, quick checks.', aliases: ['Light model'], writer: 'checker' },
    { id: 'models:safety', keys: ['OUROBOROS_MODEL_SAFETY'], page: 'models', name: 'Safety Supervisor',
        meta: 'Checks selected actions before they run. Empty uses the Light model.', aliases: ['Safety model', 'Supervisor model'], writer: 'checker' },
    { id: 'models:vision', keys: ['OUROBOROS_MODEL_VISION'], page: 'models', name: 'Vision model',
        meta: 'Reads images for models that cannot; empty uses Main. A separate model gets video, audio and PDF files only when chosen here.', aliases: ['Vision'], writer: 'generic' },
    { id: 'models:consciousness', keys: ['OUROBOROS_MODEL_CONSCIOUSNESS', 'USE_LOCAL_CONSCIOUSNESS'], page: 'models', name: 'Consciousness',
        meta: 'Thinks between your tasks.', aliases: ['Consciousness model'], writer: 'generic' },
    { id: 'models:websearch', keys: ['OUROBOROS_WEBSEARCH_BACKEND', 'OUROBOROS_WEBSEARCH_MODEL'], page: 'models', name: 'Web search',
        meta: 'Auto tries available built-in sources, including DuckDuckGo without a key. DeepSeek and installed search skills run here only when chosen.', aliases: ['Search source', 'Search model'], writer: 'generic' },
    { id: 'models:role-choices', keys: ['OUROBOROS_MODEL_ACCOUNTS', 'OUROBOROS_MODEL_CONTEXT_WINDOWS', 'OUROBOROS_MODEL_PROCESSING_PREFERENCES'],
        page: 'models', name: 'A role’s account, context window and processing', aliases: ['Context window', 'Maximum response', 'Max output tokens', 'Pinned account', 'A role’s account, window and processing', 'Processing', 'Fast', 'Flex', 'Economy', 'Priority'], writer: 'checker' },
    // The owner's model rules and each skill's own model: one profile, a door each on Settings › Models, written by its
    // page's Save (settings_model_rules.js). The Main chat's and a room's choice of the rules is their own.
    { id: 'models:rules', keys: ['OUROBOROS_MODEL_ROUTING'], page: 'models', name: 'Model rules',
        meta: 'Your own words for which model leads each new task.',
        aliases: ['By my rules', 'Router model', 'Automatic model choice', 'Model routing', 'Skill model'], writer: 'generic' },
];

// The home of Settings (settings_home.js): its six groups in this order, each row a door to a Settings page or out of
// Settings (`to`: a path or a door id). Consciousness, Evolution, Costs, Updates and Storage are the pages both lists show
// (live_pages.js): their paths open them here. `glyph` names its picture; the tabs Settings had are aliases, so search still
// finds them, and a title its page had is `was`, which the rows on that page answer to as well. `reads` names the
// sources its answer comes from, read again when its page is left or saved (the home's READS; a row of this device's
// choices reads none, the device is asked at every repaint, and Updates reads none: the home takes the update status
// each reader shares, a save of the channel included, with no read of its own then; Extensions reads none either: a
// skill's change and each status of the servers are heard as they happen).
export const HOME_ROWS = [
    { id: 'home:models', group: 'Mind', name: 'Models', to: 'models', glyph: 'cube', aliases: ['Model', 'Main model'], reads: ['settings'] },
    { id: 'home:agents', group: 'Mind', name: 'Agents', to: 'agents', glyph: 'agents', aliases: ['Subagents', 'Helpers'], reads: ['settings'] },
    { id: 'home:consciousness', group: 'Life', name: 'Consciousness', to: 'consciousness', glyph: 'brain', aliases: ['Background consciousness'], reads: ['state'] },
    { id: 'home:evolution', group: 'Life', name: 'Evolution', to: 'evolution', glyph: 'growth', aliases: ['Self-evolution', 'Post-Task Self-Evolution'], reads: ['state'] },
    { id: 'home:circles', group: 'Life', name: 'Circles', to: 'page:circles', glyph: 'circles', aliases: ['Places'] },
    { id: 'home:rules', group: 'Limits', name: 'Your rules', to: 'rules', glyph: 'rules', aliases: ['Rules', 'Safety rules'], reads: ['settings'] },
    { id: 'home:permissions', group: 'Limits', name: 'Permissions and checks', to: 'permissions', glyph: 'shield', aliases: ['Behavior', 'Access', 'Safety', 'Review'], reads: ['settings'] },
    { id: 'home:costs', group: 'Limits', name: 'Costs', to: 'costs', glyph: 'wallet', aliases: ['Budget', 'Spending'], reads: ['state'] },
    { id: 'home:accounts', group: 'Connections', name: 'Accounts and keys', to: 'accounts', glyph: 'key', aliases: ['Providers', 'Accounts', 'Secrets', 'API keys'], reads: ['settings'] },
    // Claudexor engines (settings_computers.js): where Claude Code, Codex, Cursor and subscription models run.
    { id: 'home:engines', group: 'Connections', name: 'Claudexor engines', to: 'engines', glyph: 'server', aliases: ['Engines', 'Remote engines'], reads: ['settings'] },
    // Extensions holds services, skills and MCP servers (extensions_sheet.js), found by the names its pages and the Skills and Tools rows had.
    { id: 'home:skills', group: 'Connections', name: 'Extensions', to: 'extensions', glyph: 'skills',
        aliases: ['Skills', 'Tools', 'MCP servers', 'Tool servers', 'Plugins'], reads: [] },
    { id: 'home:appearance', group: 'Interface', name: 'Appearance', to: 'appearance', glyph: 'moon', aliases: ['Theme', 'Language', 'Interface size'], reads: [] },
    { id: 'home:notifications', group: 'Interface', name: 'Notifications', to: 'notifications', glyph: 'bell', aliases: ['Sound'], reads: [] },
    { id: 'home:voice', group: 'Interface', name: 'Voice and calls', to: 'voice', glyph: 'mic', aliases: ['Calls', 'Dictation'], reads: [] },
    { id: 'home:updates', group: 'System', name: 'Updates', to: 'updates', glyph: 'refresh', aliases: ['Update channel'], reads: [] },
    { id: 'home:storage', group: 'System', name: 'Storage', to: 'storage', glyph: 'drive', aliases: ['Cleanup', 'GC Retention'], reads: ['storage'] },
    { id: 'home:computer', group: 'System', name: 'Host computer', was: ['This computer'], to: 'computer', glyph: 'monitor', aliases: ['Advanced', 'About', 'Network', 'Startup'], reads: ['settings', 'autostart'] },
];

// Search doors to pages a home row does not open directly (settings_home.js searchEntries).
export const SEARCH_DOORS = [
    { id: 'door:browse', name: 'Browse', where: 'Extensions', to: 'extensions/browse', glyph: 'globe', aliases: ['Browse more', 'Skill catalog', 'Install a skill'] },
    { id: 'door:sources', name: 'Sources', where: 'Extensions', to: 'extensions/sources', glyph: 'webhook', aliases: ['Skill sources', 'Where skills come from'] },
    { id: 'door:skill', name: 'Skill settings', where: 'Extensions', to: 'skill', glyph: 'skills', aliases: ['Extension Settings', 'Advanced', 'Settings of skills'] },
    // One Kimi entry (kimi_code_preset.js KIMI): its page's Plan chooses membership or pay as you go.
    { id: 'door:kimi', name: 'Kimi', where: 'Accounts and keys › More providers', to: 'accounts/key/new/kimi-code', glyph: 'key',
        aliases: ['Kimi Code', 'Kimi Code membership key', 'Kimi Open Platform', 'Kimi PAYG', 'Moonshot API', 'Pay as you go', 'More providers'] },
    { id: 'door:hopscotch', name: 'Hopscotch', where: 'Accounts and keys › More providers', to: 'accounts/key/new/hopscotch', glyph: 'key',
        aliases: ['Hopscotch key', 'Hopscotch Labs', 'More providers'] },
    { id: 'door:codex-credits', name: 'Codex credits', where: 'Accounts and keys › Codex › More on an account', to: 'accounts/codex',
        glyph: 'key', aliases: ['Allow credits', 'Turn off credits', 'Credits after included usage'] },
];

/** A page's rows in order; `fold` true or false keeps only the rows behind (or before) the page's fold. */
export function rowsOf(page, { fold } = {}) {
    return ROWS.filter((row) => row.page === page && (fold === undefined || row.fold === fold));
}

export function rowById(id) {
    return ROWS.find((row) => row.id === id) || null;
}

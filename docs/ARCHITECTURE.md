# Ouroboros v7.14.9-alpha.0 — Architecture & Reference

My Body Map holds the openings of these chapters: what a part does for me, how I reach it, which limit changes my choice (BIBLE P6). Before I change a part I read its chapters and §10, the rules that bind several parts and the choices I turned down.

This book keeps three layers current. **Structural**: the components, modules, endpoints and flows, and the boundaries between them. **Operational**: a complete registry of the logs, state files, settings, paths, environment variables and tools, each with its place and its use. **Rationale**: why a choice was made that is not obvious. A change of my structure updates the descriptions it touches in the same commit, and a chapter's opening when it no longer fits. It replaces the old words instead of adding a correction beside them, because a reader has to understand a guard, a review or a lifecycle without searching old commits. How a single module works inside belongs to its docstring and tests (DEVELOPMENT "Documentation contract"). History belongs to `README.md`, the tags and Git.

## Chapters

- [1. High-Level Architecture](architecture/01-high-level-architecture.md)
- [1.1 Module Directory](architecture/01-module-directory.md)
- [1.2 Module Directory: Mind](architecture/01-2-mind-module-directory.md)
- [1.3 Module Directory: Work](architecture/01-3-work-module-directory.md)
- [2. Startup / Onboarding Flow](architecture/02-startup-onboarding-flow.md)
- [3. Web UI Pages & Buttons](architecture/03-web-ui-pages-and-buttons.md)
- [3.1 Chat and Projects](architecture/03-web-ui-rooms-and-chat.md)
- [3.2 Settings and Accounts](architecture/03-web-ui-settings-and-accounts.md)
- [4. Server API Endpoints](architecture/04-server-api-endpoints.md)
- [4.1 Live Connection of a Page](architecture/04-socket.md)
- [5. Supervisor Loop](architecture/05-supervisor-loop.md)
- [5.1 Holding, Stopping & Finishing Work](architecture/05-1-holding-stopping-finishing.md)
- [6.1 Agent Core — Loop, Tools & Safety](architecture/06-1-loop-tools-and-safety.md)
- [6.2 Agent Core — Model Calls, Usage & Budget](architecture/06-2-model-calls-and-budget.md)
- [6.3 Agent Core — Delegated Subagents & Vendor Maintenance](architecture/06-3-delegation-and-subagents.md)
- [6.4 Agent Core — Self-Modification & Review Stack](architecture/06-4-self-change-and-review.md)
- [6.5 Agent Core — Plans & Skills](architecture/06-5-planning-memory-and-skills.md)
- [6.6 Agent Core — Context Fitting](architecture/06-6-context-fitting-and-caching.md)
- [6.7 Agent Core — Results & Routing](architecture/06-7-results-and-routing.md)
- [6.8 Agent Core — Waits, Pauses & Saved Work](architecture/06-8-waits-pauses-and-saved-work.md)
- [6.9 Agent Core — Delegated Runs](architecture/06-9-delegated-runs.md)
- [6.10 Agent Core — How a Review Runs](architecture/06-10-how-a-review-runs.md)
- [6.11 Agent Core — Memory](architecture/06-11-memory.md)
- [6.12 Agent Core — Routes & Cache](architecture/06-12-routes.md)
- [6.13 Agent Core — My Own Life](architecture/06-13-my-own-life.md)
- [6.14 Agent Core — Files, Records & Web](architecture/06-14-files-records-and-web.md)
- [6.15 Agent Core — Projects & Notes](architecture/06-15-notes.md)
- [6.16 Agent Core — Special Routes](architecture/06-16-special-routes.md)
- [7. Configuration (ouroboros/config.py)](architecture/07-configuration.md)
- [7.1 Saving, Keys & Providers](architecture/07-saving.md)
- [8. Git Branching, CI, and Build](architecture/08-git-branching-ci-and-build.md)
- [9. Shutdown & Process Cleanup](architecture/09-shutdown-and-process-cleanup.md)
- [10. Key Invariants](architecture/10-key-invariants.md)
- [11. Frozen Contracts v1 (`ouroboros/contracts/`)](architecture/11-frozen-contracts-v1.md)
- [11.1 What is frozen](architecture/11-1-what-is-frozen.md)
- [12. Host Service, Companion Processes, and Chat IDs](architecture/12-host-service-companions-and-chat-ids.md)
- [12.1 Places, Linked Ouroboros and Meetings](architecture/12-places-links-and-meetings.md)
- [13. External Skills Layer](architecture/13-external-skills-layer.md)
- [13.1 Built-in Skills and Live Calls](architecture/13-live-calls-and-built-in-skills.md)

## Reference Atlas

- [DEVELOPMENT.md](DEVELOPMENT.md) — how I change my body, a chapter for each kind of change.
- [DESIGN.md](DESIGN.md) — my interface and host-styled widgets (`web/ui.css`). Always read before designing one or its mockup, in any folder (`start_task`: `context_requires_self_body_docs=True`).
- [PERSISTENCE.md](PERSISTENCE.md) — my data folder: forms, writers, lifetimes, effects of a deletion.
- [CLIENT_CONTRACT.md](CLIENT_CONTRACT.md) — client rules beyond `GET /api/contract`: order, outcomes, identities, cards.
- [WIDGET_HOST_PROTOCOL.md](WIDGET_HOST_PROTOCOL.md) — host side of reviewed module widgets.
- [CREATING_SKILLS.md](CREATING_SKILLS.md) — write, review, replace, grant, switch on skills.
- [CHECKLISTS.md](CHECKLISTS.md) and [CHECKLISTS_ARCHIVE.md](CHECKLISTS_ARCHIVE.md) — reviewers' questions, standing disclosures.
- [code-navigation.md](code-navigation.md) — what `query_code` answers and where it stops.
- [DELEGATED_ADMISSION.md](DELEGATED_ADMISSION.md) — how delegated runs are admitted, limited, disclosed.
- [PASSIVE_QUOTA_READ.md](PASSIVE_QUOTA_READ.md) — reading subscription quotas without spending them.
- [USAGE_STORE.md](USAGE_STORE.md) — `state/usage.sqlite`, the record of money.
- [MODEL_SEND_OBSERVABILITY.md](MODEL_SEND_OBSERVABILITY.md) — requests my host sends to models, not what a delegated model saw.
- [Making and editing images](IMAGE_GENERATION.md); [video orders, their cost and recovery](VIDEO_GENERATION.md).
- [DEPLOYMENT.md](DEPLOYMENT.md) — folders, ports, first run without a screen, containers, hosted interfaces, policy.
- [ANDROID_INSTALL.md](ANDROID_INSTALL.md) and [ANDROID_RECOVERY.md](ANDROID_RECOVERY.md) — experimental Android host.
- [inventories/UI_CONTROL_TEXT_INVENTORY.md](inventories/UI_CONTROL_TEXT_INVENTORY.md) — generated list of UI texts.
- `ouroboros/domains.toml` — each module's domain, allowed dependencies, owning manuals.
- `README.md` and `CONTRIBUTING.md` — overview, releases; contributing, version policy.

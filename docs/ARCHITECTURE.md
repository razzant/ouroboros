# Ouroboros v7.14.9-alpha.0 — Architecture & Reference

I use my body map (BIBLE P6) to find each part's capability, address and choice-changing limits in its chapter opening. Before changing a part, read its chapter and §10 (invariants and closed roads); the Reference Atlas lists other books and specs.

Keep three layers current: **Structural** components, modules, endpoints, flows and boundaries, **Operational** complete registry of logs, state, configs, paths, environment variables and tools with locations and use, and **Rationale** for non-trivial decisions. Replace affected descriptions so guards, review and lifecycles need no historical search. Mechanisms live in docstrings. History lives in README.md, tags and Git.

## Chapters

- [1. High-Level Architecture](architecture/01-high-level-architecture.md)
- [1.1 Module Directory](architecture/01-module-directory.md)
- [2. Startup / Onboarding Flow](architecture/02-startup-onboarding-flow.md)
- [3. Web UI Pages & Buttons](architecture/03-web-ui-pages-and-buttons.md)
- [4. Server API Endpoints](architecture/04-server-api-endpoints.md)
- [5. Supervisor Loop](architecture/05-supervisor-loop.md)
- [5.1 Holding, Stopping & Finishing Work](architecture/05-1-holding-stopping-finishing.md)
- [6.1 Agent Core — Loop, Tools & Safety](architecture/06-1-loop-tools-and-safety.md)
- [6.2 Agent Core — Model Calls, Usage & Budget](architecture/06-2-model-calls-and-budget.md)
- [6.3 Agent Core — Delegated Subagents & Vendor Maintenance](architecture/06-3-delegation-and-subagents.md)
- [6.4 Agent Core — Self-Modification & Review Stack](architecture/06-4-self-change-and-review.md)
- [6.5 Agent Core — Planning, Memory, Skills & External Tools](architecture/06-5-planning-memory-and-skills.md)
- [6.6 Agent Core — Context Fitting & Caching](architecture/06-6-context-fitting-and-caching.md)
- [6.7 Agent Core — Results & Routing](architecture/06-7-results-and-routing.md)
- [6.8 Agent Core — Waits, Pauses & Saved Work](architecture/06-8-waits-pauses-and-saved-work.md)
- [6.13 Agent Core — My Own Life](architecture/06-13-my-own-life.md)
- [6.14 Agent Core — Files, Records & Web](architecture/06-14-files-records-and-web.md)
- [6.16 Agent Core — Special Routes](architecture/06-16-special-routes.md)
- [7. Configuration (ouroboros/config.py)](architecture/07-configuration.md)
- [8. Git Branching, CI, and Build](architecture/08-git-branching-ci-and-build.md)
- [9. Shutdown & Process Cleanup](architecture/09-shutdown-and-process-cleanup.md)
- [10. Key Invariants](architecture/10-key-invariants.md)
- [11. Frozen Contracts v1 (`ouroboros/contracts/`)](architecture/11-frozen-contracts-v1.md)
- [12. Host Service, Companion Processes, and Chat IDs](architecture/12-host-service-companions-and-chat-ids.md)
- [13. External Skills Layer](architecture/13-external-skills-layer.md)

## Reference Atlas

- [DEVELOPMENT.md](DEVELOPMENT.md) — authority, naming, size, governance, review/commit, change classes, build & CI.
- [DESIGN.md](DESIGN.md) — my UI and host widget design system (`web/ui.css`). Always read before UI, mockup or host-styled widget design in any folder (delegation: `context_requires_self_body_docs=True`).
- [PERSISTENCE.md](PERSISTENCE.md) — data-root entities, schemas, writers, retention and deletion effects.
- [CLIENT_CONTRACT.md](CLIENT_CONTRACT.md) — client rules beyond `GET /api/contract`: ordering, outcomes, identities, cards.
- [WIDGET_HOST_PROTOCOL.md](WIDGET_HOST_PROTOCOL.md) — host side of reviewed module widgets.
- [CREATING_SKILLS.md](CREATING_SKILLS.md) — author, review, replace, grant and enable skills.
- [CHECKLISTS.md](CHECKLISTS.md) and [CHECKLISTS_ARCHIVE.md](CHECKLISTS_ARCHIVE.md) — reviewer questions and standing disclosures.
- [code-navigation.md](code-navigation.md) — `query_code` operations, architecture facts and coverage limits.
- [DELEGATED_ADMISSION.md](DELEGATED_ADMISSION.md) — delegated admission, enforcement and disclosure.
- [PASSIVE_QUOTA_READ.md](PASSIVE_QUOTA_READ.md) — passive subscription quota and resource reads.
- [USAGE_STORE.md](USAGE_STORE.md) — `state/usage.sqlite`, the monetary authority.
- [MODEL_SEND_OBSERVABILITY.md](MODEL_SEND_OBSERVABILITY.md) — every model-visible send is logged.
- [Create/edit images](IMAGE_GENERATION.md); [video orders, recovery and cost](VIDEO_GENERATION.md).
- [DEPLOYMENT.md](DEPLOYMENT.md) — roots/ports, headless first run, containers, hosted UIs, deployment policy.
- [ANDROID_INSTALL.md](ANDROID_INSTALL.md) and [ANDROID_RECOVERY.md](ANDROID_RECOVERY.md) — experimental Android host.
- [inventories/UI_CONTROL_TEXT_INVENTORY.md](inventories/UI_CONTROL_TEXT_INVENTORY.md) — generated UI control text.
- `ouroboros/domains.toml` — module-to-domain map, dependency baselines and owning manuals.
- `README.md` and `CONTRIBUTING.md` — overview, release history, contribution and version policy.

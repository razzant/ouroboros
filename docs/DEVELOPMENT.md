# DEVELOPMENT.md — Engineering Handbook

This handbook tells how Ouroboros's own code is changed: what a change of each kind has to keep, why, and which test or review holds it. No rule here stands above judgment. When a rule and the code disagree, find out which one is wrong and correct that side in the same change, whether it is the rule or the code (chapter 01).

One chapter is seldom enough. Before a change read section 10 of ARCHITECTURE, the rules that bind several parts and the choices already turned down, and then the chapters of both books that own what you change; the first lines of a chapter say which cases it covers. A new tool, for example, needs chapter 06 here for its registration and its guards, chapter 14 for its tests and ARCHITECTURE §6.1 for what happens between its call and its result. Its description may also stand in the first request of every task, which must not grow (chapter 02, "Size rule"). When a rule changes, rewrite the sentence that states it and keep no record of the past here. How these texts are written and what they may cost is in chapter 02, "Documentation contract".

## Chapters

- [Role and authority](development/01-role-and-authority.md)
- [Naming and boundaries, prompts, books, records, providers](development/02-naming-and-boundaries.md)
- [Module Size & Complexity, stores, shortened views](development/03-module-size-and-complexity.md)
- [Core Governance Artifacts: who reads what, context modes](development/04-core-governance-artifacts.md)
- [Review & Commit Protocol](development/05-review-and-commit-protocol.md)
- [Rules by change class: tools, skills, outside chats, body, Android](development/06-rules-by-change-class.md)
- [Helpers, delegated runs, Stop, Settings](development/06-1-helpers-and-stop.md)
- [Model calls, lost answers, waits, the loop, result review](development/06-2-models-and-loop.md)
- [Managed Update Rule](development/07-managed-update-rule.md)
- [Mutation Attribution Rule: edits a commit takes](development/08-mutation-attribution-rule.md)
- [Process Custody Rule](development/09-process-custody-rule.md)
- [Platform Abstraction Rule](development/10-platform-abstraction-rule.md)
- [Design System](development/11-design-system.md)
- [MCP Client Integration](development/12-mcp-client-integration.md)
- [Gateway Boundary Pattern](development/13-gateway-boundary-pattern.md)
- [Build & CI](development/14-build-and-ci.md)

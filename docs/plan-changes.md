# Plan changes

Dated log of significant changes to the implementation plan in [milestone-2-architecture.md](milestone-2-architecture.md#7-implementation-plan). Each entry states what changed and why.

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-13 | Added measurable pass criteria to the drift failure scenario (Section 6.5), a `drift_events` table, and an alert-only degraded mode while drift is flagged (Sections 3.3, 3.4, 5.5). Timeline unchanged. | Milestone 2 feedback: the failure scenario needed a measurable pass definition. |
| 2026-12-14 | Added `common/` (shared event schemas) and `db/init/` (database schema and roles) to the repository layout in Section 9. | Schemas are used by both the simulator and ingestion, so they need a neutral home. |

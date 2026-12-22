# Plan changes

Dated log of significant changes to the implementation plan in [milestone-2-architecture.md](milestone-2-architecture.md#7-implementation-plan). Each entry states what changed and why.

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-13 | Added measurable pass criteria to the drift failure scenario (Section 6.5), a `drift_events` table, and an alert-only degraded mode while drift is flagged (Sections 3.3, 3.4, 5.5). Timeline unchanged. | Milestone 2 feedback: the failure scenario needed a measurable pass definition. |
| 2026-12-14 | Added `common/` (shared event schemas) and `db/init/` (database schema and roles) to the repository layout in Section 9. | Schemas are used by both the simulator and ingestion, so they need a neutral home. |
| 2026-12-22 | M2 receives the setpoints in force, not only the commands in the current window (Sections 3.3, 4.1). Timeline unchanged. | A setpoint keeps acting long after it was written. In a trial on 20 simulated spoofing attacks, M2 flagged at least 3 windows in 0 attacks without this input and in 18 attacks with it. |
| 2026-12-22 | M2 also trains on ten attack-free sweep runs, seeds 101 to 110, with setpoints far beyond the operator range and safe mode switched on and off (Section 5.2). Timeline unchanged. | M2 trained on normal data predicted 0.51 mg/L of chlorine for a dose of 196 g/h, where the plant physics give 1.56 mg/L. With eight sweep days added it predicted 1.60 mg/L. |
| 2026-12-22 | The drift monitor uses a 3-hour tank balance for sensor drift and a 24-hour PSI on outflow for demand, in place of a 6-hour PSI on every feature (Sections 3.3, 3.4, 5.5, criterion P1 in 6.5). Timeline unchanged. | On normal days the 6-hour PSI flagged outflow and chlorine in every check. The tank balance stayed within 1.5 cm on 65 normal days and reached at least 4.6 cm under the planned sensor drift, so the limit is 3 cm. |
| 2026-12-22 | Criteria P4 and P5 use a baseline from 35 normal days plus a fixed allowance of 3 false alarms per day, in place of the day 1 count (Section 6.5). Changed before the drift scenario has been run. Timeline unchanged. | By calculation, assuming independent false alarms, a system that did not change at all would have passed the old P5 only 5 to 14% of the time. It passes the new one at least 91% of the time, for false alarm rates from 0.5 to 10 per day. |

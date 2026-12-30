# Model server

Written by `python -m evaluation.model_server`. All numbers are in [summary.json](summary.json).

1301 windows of `validation` were sent to a running server, one request after the other, with the rows of the latest 5 windows for `/score` and 41 for `/classify`. 409 of them hold an attack, 205 are among the first 41 of a run, and the intake pump runs in 749 and stands still in 552. Champions: M1 version 1, M2 version 1, M3 version 1.

**Same answers.** The largest difference to a direct call of the model code on the whole split is 0. Up to 1e-09 counts as equal.

**Latency.** Time of a request over HTTP on one machine, as the caller sees it, with the JSON on both sides:

| Endpoint | Median (ms) | 99% are below (ms) | Longest (ms) |
| --- | --- | --- | --- |
| `/score` | 14.0 | 16.1 | 36.0 |
| `/classify` | 18.9 | 21.8 | 26.8 |

The longest `/score` is within the 100 ms per window that the plan allows for the trigger. The time to read the rows from the database is not included.

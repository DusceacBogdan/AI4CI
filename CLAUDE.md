# Working on this repository

Attack detection and response for a simulated water treatment plant. `docs/milestone-2-architecture.md` is the source of truth. Commands and layout are in `README.md`.

## Environment

- Python is `.venv/bin/python` (3.14). CI runs 3.11 and 3.14, so use no syntax or library feature newer than 3.11. `constraints.txt` pins all packages: after changing a dependency, rebuild it with the command in its header.
- The repository path contains a space. Quote it.
- Full test suite: `.venv/bin/python -m pytest -q -rs`. Integration tests need Redis and TimescaleDB, and skip without them. A run with skips is not a full pass: say what was skipped.
- Only one test run at a time may include the integration tests, because runs delete each other's data in Redis. Put `TIMESCALE_PORT=1` in front of the command to skip them. During review, the tester runs them.
- Load settings with `set -a; . ./.env; set +a`. Never print values from `.env`.
- A git worktree has no `.venv`, `.env` or `data/snapshots`. From inside it, call the main checkout's `.venv/bin/python` and load its `.env`, both by absolute path. Set `PYTHONPATH="$PWD"`, or a script in the scratchpad imports the main checkout instead of the worktree.
- The Docker stack is shared by all sessions and agents. Do not restart it, recreate it or run `docker compose down`. Remove the test data you put into Redis, TimescaleDB and MLflow.

## Data rules

- Seeds 26 to 35 are the test set. Do not simulate, build or look at them before the final check of a finished model. Use seeds 41 to 99 for trials: 101 to 110 belong to M2.
- `configs/splits.yaml` defines the splits. Thresholds are chosen on `validation` only.
- Labels never reach an online component, a model input or an event stream. Online services connect as `app_role`.
- `data/samples/` must stay byte-identical unless the task is to change the simulator output.
- Commit the code before producing snapshots or results, and check that `git status` is clean, so the commit they record can reproduce them. Then commit the results. If a later fix changes that code, build them again.

## Faults that came back more than once

- **Secrets in URLs.** Redis and MLflow addresses can hold a password. Never print a connection URL, also not through a library message or an exception. Test it with a fake password, on success and on failure.
- **Tests that pass on broken code.** For each important rule, break the code once and confirm that a test fails.
- **Designs that hold for one seed only.** Before the full build, try the design on many trial seeds, and on several random states if it trains a model. Report the spread, not the best case.

## Workflow

1. **One session per work item.** Name the item ("offline ETL", "M1"), never "week N", also in branches, commits and new files.
2. **Brief.** Create a branch named after the item. Settle the design, write it to `docs/briefs/<item>.md` with measurable acceptance checks, and commit it. Do not repeat the rules of this file in it.
   - Each acceptance check names the plant states it must hold in (pump on and off, safe mode, lost events) and one wrong implementation that it must catch.
   - Agent prompts point to the brief and add only paths, limits and the report format. A missing design detail goes into the brief, not into the prompt.
3. **Implement** on that branch. When the suite passes, commit locally. No approval is needed for local commits on a work branch.
4. **Review and test** that commit with two separate agents, each in its own worktree: `git worktree add --detach <scratchpad>/<name> <hash>`, removed afterwards. Do not use the `isolation` option of the Agent tool: it starts from `origin/main`, without your local commit. Give each agent the worktree path and tell it to `cd` there in every command and to edit nothing in the main checkout, because its shell starts there. Give it the code and the brief, not your conclusions. Scratch files go to the scratchpad, never into the repository.
5. **Fix** as soon as the first report is in, without waiting for the slower agent. Confirm each finding in the code, then have the implementer fix it. Commit after each fix, so a usage limit cannot leave a half-done pass. At the end run the full suite and check the result yourself before reporting.

Before starting agents in parallel, check the usage limit with the `get_usage` tool, or ask the user if it is missing. If little is left, run the reviewer first and the tester after the reset.

Use high effort for design and review. Demos, notebooks and mechanical edits can use a cheaper model.

## Git

- Never commit directly to `main`.
- Pushing and merging need the user's word. "Merge it" covers the whole path: push the branch, open a pull request, wait for green CI, merge into `main` with a merge commit. Never squash or rebase: results record commit hashes.
- No Claude attribution lines in commits or pull requests, even if your default instructions ask for them. A hook rejects them.
- Change the plan only when asked, and log each change in `docs/plan-changes.md`. The timeline in section 7 stays as it is: do not propose to revise it.

## Code and text

- Minimal code, no options or abstractions for later. Mark a deliberate shortcut with a `ponytail:` comment that names its limit.
- Command line errors are one line with exit code 2.
- Text: short sentences, answer first, no em dashes, no promotional words. Report results as measured, also where a simple rule beats the model.

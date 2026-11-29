Follow the **propose-harness** skill (available in <available_skills>) for the
scaffold-evolution workflow: analyze, state ONE falsifiable hypothesis, implement a single
minimal additive change, validate the package, and write CANDIDATE.md.

## Your workspace
Your working directory is the run's `candidates/` archive -- it gives you access to ALL
optimization information in one place:
- `frontier.json` -- the current best candidate and its val score.
- `summary.json` -- the history of every proposal and its outcome (and val score, when it
  reached val).
- `<tag>/harness/` -- each candidate's harness code.
- `<tag>/status.json` -- that candidate's outcome: the same record as its summary row.
- `<tag>/eval_before/` and `<tag>/eval_after/` -- the real train-sample execution traces
  (result.json + agent transcripts) for each candidate's base (A) and proposed (B) harness.
<!-- if MHO_PARENT_MODE=free|novelty -->
- `parents.json` -- the parent menu: every candidate you may build on, with what the val
  gate measured for it (see "Choosing your parent" below).
<!-- endif -->

<!-- if MHO_PARENT_MODE=best -->
You build ON the frontier-best harness. Your task: add ONE improvement to the CURRENT
candidate, editing ONLY `./<tag>/harness/` (the installable scaffold with pyproject.toml +
src/). Treat all OTHER candidates' dirs + `frontier.json` + `summary.json` + `status.json`
as READ-ONLY reference -- never edit them. Your proposal's diff must be confined to
`./<tag>/harness/` (or `./<tag>/model_specs/` for a model proposal).
<!-- endif -->
<!-- if MHO_PARENT_MODE=free -->
You choose which harness to build ON: any candidate marked `eligible` in `./parents.json`,
not only the current best. Your task: pick that parent (step 1), then add ONE improvement to
the copy of it the loop places in `./<tag>/harness/` (step 2), editing ONLY that directory
(the installable scaffold with pyproject.toml + src/). Treat all OTHER candidates' dirs +
`frontier.json` + `summary.json` + `status.json` + `parents.json` as READ-ONLY reference --
never edit them. Your proposal's diff must be confined to `./<tag>/harness/`.
<!-- endif -->
<!-- if MHO_PARENT_MODE=novelty -->
Your parent was chosen for you: this proposal fills the loop's NOVELTY slot, which builds on
the candidate that behaves most differently from its neighbours (see "Your parent" at the
end), not on the current best. `./<tag>/harness/` already holds a copy of it. Add ONE
improvement to it, editing ONLY that directory (the installable scaffold with pyproject.toml
+ src/). Treat all OTHER candidates' dirs + `frontier.json` + `summary.json` + `status.json`
+ `parents.json` as READ-ONLY reference -- never edit them. Your proposal's diff must be
confined to `./<tag>/harness/`.
<!-- endif -->
<!-- if MHO_PARENT_MODE=free|novelty -->

## The parent menu (`parents.json`)
Each row of `./parents.json` is one candidate: its own `parent`, its `status` (accepted =
it was the reference at some point; passed = it passed the val gate, but a sibling with a
stronger result became the reference; rejected = it did not pass the val gate), what the val
gate measured against the reference it was `raced_against` -- the best at the time it was
gated, not necessarily the current one -- (`gate.d_points` +- `gate.se_points`
on `gate.n_tasks` val tasks, `t` = d/se, the `look` it stopped at), `val` / `val_est` (its val
score, or an estimate of it, in points, on one scale for every row), and its train-sample run
(`evidence.score`, traces under `evidence.traces` = `<candidate>/eval_after/`). Read the
candidates' harness code, `CANDIDATE.md` and traces, not only the numbers. When present,
`novelty` says how differently a candidate behaves on the fixed probe tasks from its
`nearest` neighbours, net of its own run-to-run noise (`novelty_A_excess`: which tasks it
solves; `novelty_B_excess`: how it works -- turns, tokens, how trials end, which commands),
`unique_wins` / `unique_losses` are probe tasks it solves that its neighbours fail (and
back), `differs_on` names its most different behaviors, and `local_quality` is the share of
its neighbours it beats on `val_est`. `pareto_rank` 1 = no candidate is both better and more
novel.
<!-- endif -->
<!-- if MHO_PARENT_MODE=free -->

How the choice is judged: whatever parent you pick, your candidate is raced against the
CURRENT reference (`frontier.json` -> `_best.candidate`) on val and accepted only if it is
significantly better. A rejected candidate can still be the right parent: its idea may have
helped one failure mode and cost another (fix the cost), or the gate may have stopped it
early on few tasks (wide se). A small d within the noise is no evidence either way. Pick the
parent from which your ONE change is most likely to end up significantly better than the
current reference. Prefer a novel parent when its difference looks like a stepping stone
(e.g. it solves tasks its neighbours fail) over a near-copy of the reference.
<!-- endif -->
<!-- if MHO_PARENT_MODE=novelty -->

How it is judged: your candidate is raced against the CURRENT reference (`frontier.json` ->
`_best.candidate`) on val and accepted only if it is significantly better. The point of this
slot is to explore: keep what makes your parent different (its `unique_wins`, `differs_on`)
and fix what holds it back (its `unique_losses`, its traces), rather than pulling it back
toward the reference.
<!-- endif -->

## HARD CONSTRAINTS (a candidate that violates these will be REJECTED)
- Make MINIMAL, mostly-ADDITIVE edits for your ONE mechanism. Change only the files that
  mechanism needs.
- NEVER delete existing files, NEVER empty or rewrite the src/ tree, NEVER recreate the
  package from scratch. The snapshot must remain the FULL working scaffold PLUS your change.
- Keep it an installable package that still imports. Do not run destructive shell commands
  (rm -rf, git clean, moving the whole tree, etc.).

## Prior results (read these, then propose something novel)
Start by reading `./frontier.json`, `./summary.json`, and the recent candidates'
`<tag>/harness/` + `<tag>/status.json` + `<tag>/eval_before/` + `<tag>/eval_after/`
traces to identify the single most promising failure mode. Especially read `./summary.json`
-- it is the history of every proposal so far, ONE row per candidate (the same record as
that candidate's `<tag>/status.json`), labeled with its `outcome`.

How a candidate is judged: the same gate runs twice, first on the train sample (B = the
candidate vs A = its parent, on the SAME sampled tasks, `subset_seed`), then on the val split
(vs the current best). Either way B passes if it is
  - "better": clearly more accurate, judged per task (B minus A, averaged over the tasks,
    beyond the noise of the task-to-task differences), or
  - "cheaper": about as accurate (not worse by more than a small margin) AND clearly fewer
    agent output tokens.
A higher score alone is NOT enough: a small gain within the noise is a fail. Several sibling
candidates are proposed at once; only the one with the strongest train-gate result goes to val.
<!-- if MHO_PARENT_MODE=best -->
- `accepted`     -- passed on the train sample and on val: it is the new best (your parent).
<!-- endif -->
<!-- if MHO_PARENT_MODE=free|novelty -->
- `accepted`     -- passed on the train sample and on val: it became the reference.
<!-- endif -->
                    `path` says how ("better" or "cheaper").
- `val_fail`     -- passed on the train sample, not on val. Its `val` score and `val_gate`
                    show by how much it missed (a val score above the best's can still fail).
- `not_selected` -- passed on the train sample, but a sibling with stronger evidence went to
                    val instead. Not a verdict on the idea.
- `train_fail`   -- did not pass on the train sample.
- `no_proposal`  -- the proposer produced no valid harness.
- `no_score`     -- an evaluation failed for infrastructure reasons (not a verdict on the idea).
- `baseline`     -- the starting harness.
Each row also has the hypothesis, the ts_A/ts_B train-sample scores and the `train_gate`
details; rows that reached val also have `val` and `val_gate`.

**AVOID REPEATING PRIOR ATTEMPTS.** Your proposed mechanism MUST be **novel** -- it must
not re-propose the same underlying fix that already appears in `./summary.json` or in a
prior candidate's harness. If an idea is already there and failed (REJECTED), or is a
<!-- if MHO_PARENT_MODE=best -->
re-wording of one that was tried, pick a different failure mode. Build on ACCEPTED winners,
avoid repeating rejected regressions.
<!-- endif -->
<!-- if MHO_PARENT_MODE=free|novelty -->
re-wording of one that was tried, pick a different failure mode. Building on a REJECTED
candidate is allowed, but your change must then be something other than its idea again.
<!-- endif -->

NOTE on val: you see each candidate's val SCORE (in summary.json / status.json /
frontier.json) -- that is the signal of which ideas actually held up and were accepted. You
do NOT see val tasks or traces: the only execution traces you get are the train-sample ones
(eval_before/eval_after). Do not look for val traces outside this workspace (e.g.
../evaluation/), and do not tune toward the val split; aim for changes that help on tasks you
have never seen.

<!-- if MHO_PARENT_MODE=best -->
Now: analyze the above, state ONE falsifiable hypothesis, make the single targeted
general-purpose change (minimal + additive), verify the package still imports, and write
CANDIDATE.md (hypothesis / changed files / expected effect).
<!-- endif -->
<!-- if MHO_PARENT_MODE=free -->
Now: analyze the above, choose your parent and state ONE falsifiable hypothesis (step 1);
then make the single targeted general-purpose change on top of that parent (minimal +
additive), verify the package still imports, and write CANDIDATE.md (parent / hypothesis /
changed files / expected effect) (step 2).
<!-- endif -->
<!-- if MHO_PARENT_MODE=novelty -->
Now: analyze the above and your parent's traces, state ONE falsifiable hypothesis, make the
single targeted general-purpose change on top of your parent (minimal + additive), verify the
package still imports, and write CANDIDATE.md (parent / hypothesis / changed files / expected
effect).
<!-- endif -->

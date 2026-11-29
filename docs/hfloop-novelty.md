# Novelty score for hfloop parent selection

Status: **implemented, not yet run** (2026-11-29, PR #87): `src/mho/novelty.py` (no LLM), hfloop options below,
`MHO_PARENT_MODE=novelty` in the proposer. Run the reference drift check (`scripts/optimize/drift_check.py`) before
relying on gate outcomes, and the open checks at the end before trusting the score.

```json
"parent_selection": "free", "evidence_scope": "gated",
"probe_tasks": 150, "probe_fresh": 0, "evidence_trials": 2,
"novelty_k": 5, "novelty_slot": 1, "passer_choice": "novel"
```
- `probe_tasks` > 0 turns novelty on: every evidence run is the same seeded probe sample (+ `probe_fresh` per round);
  `parents.json` rows get `novelty` + `pareto_rank`; `candidates/novelty.json` holds the table.
- `novelty_slot: n`: the last n siblings of each round build on the most novel eligible parents (local_quality >= 0.5);
  `<tag>/parent.json` has `"slot": "novelty"`; the proposer gets the parent's nearest / differs_on / unique wins.
- `passer_choice: "novel"`: among a gate's passers, the most novel becomes the reference (recorded in
  `hfloop.json` rounds/<r>/passer_choice). Default `"max_t"`.

## Why

hfloop builds proposals on the reference (best so far, `parent_selection: "best"`) or, with PR #87, on any gated
candidate the proposer picks. Novelty search (Lehman & Stanley 2008, 2011) argues that following the best-scoring
lineage gets trapped: the stepping stones to a better harness often do not score well themselves. Free parent choice
makes stepping stones *allowed*; it does not make them *chosen*. An LLM proposer reading `parents.json` will mostly
pick the highest `val_est`. A novelty signal on the menu is what rewards exploring.

Acceptance stays objective: the race against the current reference on val1000 decides what becomes the reference and
the final harness. Novelty only decides where proposals branch from (and, in best mode, which passer wins).

Parent pools today (each contains the previous): `best` ⊂ `passed` ⊂ `not_worse` ⊂ `all`.

## Design

### 1. Behavior characterization (what "different" means)

| | Descriptor | Role |
|---|---|---|
| **A** | Per-task pass rate on a fixed probe set of train tasks | **primary**: solves different tasks |
| **B** | Trajectory statistics: turns, tool-call type mix, output tokens, wall time, how trials end (submitted / timeout / context overflow / format error) | **secondary**: behaves differently on the same tasks |
| **C** | Components the diff vs `candidate_0` touches (prompt / loop / tools / context / parsing), or an embedding of the diff + `CANDIDATE.md` | **tags only**, shown to the proposer, not scored (genotype, not behavior) |

At ~90% pass rates most tasks are passed by every harness. A uses only **contested** tasks: pass rate across the
archive in about [0.1, 0.9] (or weight tasks by their across-archive variance).

### 2. Score

- **Novelty** ρ(x) = mean distance to the k nearest neighbours in the archive (every gated candidate + `candidate_0`;
  keep all, it is tens of entries). k = 3-5. Distance: L1 over contested tasks for A; standardized Euclidean for B.
- **Noise floor.** Two runs of the same harness also differ. Per harness, split its trials (trial 0 vs trial 1) and
  measure that distance; report `novelty_excess = ρ - floor`, else the noisiest harness looks most novel.
- **Local competition** (NSLC, Lehman & Stanley 2011): fraction of x's k nearest neighbours that x beats on
  `val_est`. Keeps a merely strange-and-bad harness from ranking high.

### 3. Use

- **Free mode.** Add `novelty`, `novelty_excess`, `nearest`, `local_quality` (and the C tags) to each `parents.json`
  row; sort the menu by Pareto rank on (`val_est`, `novelty_excess`).
  - soft: the `MHO_PARENT_MODE=free` instructions block tells the proposer to weigh novelty;
  - hard (preferred): reserve one sibling per round for the most novel eligible parent (cf. RRSI's exploration
    slot), so exploring does not depend on the LLM choosing to.
- **Best mode.** Do NOT add novelty to the acceptance score (a non-improvement could become the reference). Use it to
  choose **among passers**: today max t wins; instead the Pareto top on (t, novelty) among the passers. Every option
  passed the test, so the guarantee holds.

### 4. Plumbing

1. Config `probe_tasks: 150`, drawn once (seeded) from `screen_tasks`; probe trials = 2 (for the noise floor).
2. Evidence runs (reference + every gated candidate, `evidence_scope: "gated"`) use the probe set instead of a fresh
   sample per round. Optional: + ~50 fresh tasks per round so the proposer's traces do not go stale.
3. `src/mho/novelty.py`: A from `evals/evidence-*/records.jsonl`, B from the harbor-exported trajectories; writes
   `candidates/novelty.json`; `Loop.write_parents` merges it into the menu. Optional `sibling_novelty_slot: 1`.
4. Tests: synthetic archive (known neighbours, noise-floor subtraction, contested-task filter, Pareto order, slot).

Cost: 150 × 2 = 300 trials per candidate, ~7% of a 4000-trial gate (about what gated evidence costs already).

## Open checks before building

- Is A informative here? On full1's gated candidates' evidence, count tasks contested across harnesses. If almost
  none, B carries the signal.
- Fixed probe = the proposer sees the same 150 tasks every round and may fit them. The val gate still protects
  acceptance; the fresh-task top-up limits it.
- k and the contested band are guesses; set them from the archive size and the noise floor, not tuned on val.

## References

- J. Lehman, K. O. Stanley. *Exploiting Open-Endedness to Solve Problems Through the Search for Novelty.* ALIFE 2008.
- J. Lehman, K. O. Stanley. *Abandoning Objectives: Evolution Through the Search for Novelty Alone.* Evol. Comput. 2011.
- J. Lehman, K. O. Stanley. *Evolving a Diversity of Virtual Creatures Through Novelty Search and Local Competition.*
  GECCO 2011.
- RRSI (arXiv 2609.24972): within-noise acceptance credits unused component types (ν) and reserves exploration slots.
- Meta-Harness (arXiv 2603.28052): no parent heuristic; the proposer picks.

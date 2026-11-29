"""Propose job: evolve the harness OR propose what the model should learn, via an OpenHands agent.

Run as its own batch job by ``optimize_loop`` (via ``MHO_PROPOSE_JOB``). Each proposal emits
EXACTLY ONE kind of output, selected by MHO_PROPOSE_KIND:
  harness  -> edits candidates/<tag>/harness (installable scaffold) + emits two diffs.
  model    -> writes candidates/<tag>/model_specs/ (what-the-model-should-learn specs, S_k).
A joint model-harness run is orchestrated by the LOOP scheduling harness- and model-steps
across iterations; each proposer still emits one output.

  in  (env):
    MHO_RUN_DIR        the experiment root (runs_output/optimize/<run>); EVERYTHING derives
                       from it: the candidate dir <RUN>/candidates/<tag>/, frontier.json,
                       evolution_summary.jsonl, the parent scaffold (frontier-best candidate's
                       harness), the diff dir, and the train-sample eval trials (see _derive_paths).
    MHO_TAG            this iteration's tag (e.g. candidate_1_0_1); the loop picks it
                       (encodes iteration/version/try).
    MHO_PROPOSE_KIND   "harness" (default) or "model".
    MHO_PARENT_MODE    "best" (default): the candidate starts as a copy of the frontier-best. "free" (meta-harness,
                       harness kind): the session first picks its parent from candidates/parents.json (any gated
                       candidate) and writes <tag>/parent.json; the chosen harness is then copied in and the same
                       session makes its change (see choose_note). With one eligible parent it behaves as "best".
    MICRO_SCAFFOLD_BASE  the original/immutable base scaffold (for diff_from_base); default
                       scaffold.DEFAULT_BASE when unset.
    OPTIMIZER_MODEL / OPTIMIZER_LLM_API_KEY / OPTIMIZER_LLM_BASE_URL   the proposer LLM
    OPTIMIZER_MAX_INPUT_TOKENS / OPTIMIZER_MAX_OUTPUT_TOKENS   optional limits for the proposer LLM
                       (needed for self-hosted models litellm has no model info for)
    OPTIMIZER_CONDENSE_AT_TOKENS   optional: enable OpenHands' LLMSummarizingCondenser, which
                       summarizes older history once the conversation passes this many tokens,
                       and also on a context-window-exceeded error. Unset = no condenser.
    OPTIMIZER_CONDENSE_MAX_EVENTS / OPTIMIZER_CONDENSE_KEEP_FIRST   condenser event cap (240) and
                       leading events never summarized (2: system prompt + instructions)
    OPTIMIZER_LLM_TIMEOUT_S  optional per-call LLM timeout (OpenHands default 300 s; raise it when the
                       proposer shares a busy self-hosted pool)
    OPTIMIZER_MAX_ITERATIONS optional agent steps per run (OpenHands default 500)
    OPTIMIZER_NUDGES   optional: if a session ends (finished, step limit, error) while the candidate
                       is still unchanged or broken, send up to N follow-up messages telling it to
                       implement now, and continue the same conversation. Unset/0 = off.
    OPTIMIZER_STEP_BUDGET    optional: append a working-budget note (about N tool calls; edit early;
                       read traces instead of re-running task environments) to the instructions.
  out (harness):
    a VALID installable micro-swe-agent snapshot at <RUN>/candidates/<tag>/harness,
    plus two git-format patches in <candidate>/../diff: diff_from_base.patch + diff_from_parent.patch.
  out (model):
    one or more model spec files under <RUN>/candidates/<tag>/model_specs/ (e.g. spec_1.md).
  exit 0 on success; nonzero if invalid/missing output.

Flow: materialize the PARENT scaffold (frontier-best, so changes ACCUMULATE) into
In the derived candidate dir, drive an OpenHands Conversation (FileEditor + Terminal, workspace = the
snapshot) with the adapted meta-harness instructions (instructions/propose_harness.md) + a digest of prior
results to make ONE targeted general-purpose change, then emit the two provenance diffs. Full
code edits are allowed; the only invariant is the snapshot stays an installable package. The
OpenHands import is lazy so this module can be imported/validated without the SDK present.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from harness import scaffold  # DEFAULT_BASE + _IGNORE (single source of truth for the copy)

_OPT_DIR = Path(__file__).parent
# Each proposer emits EXACTLY ONE kind of output:
#   harness   -> propose-harness/  : edits candidates/<tag>/harness (the installable scaffold)
#   model     -> propose-model/    : writes candidates/<tag>/model_specs/ (what the model should learn)
# A "model-harness" RUN is orchestrated by the LOOP scheduling harness-steps and model-steps
# across iterations (each proposer still emitting one output), not by a combined proposer.
PROPOSE_KINDS = ("harness", "model")
_MAX_TRIAL_DIRS = 20   # bounded: stage at most this many raw trial dirs into eval_prior/
# Diff sections whose path hits one of these fragments are excluded from the candidate
# patch (VCS/cache/venv noise only). Restored from commit 9503596 (dropped in refactor).
_DIFF_EXCLUDE = ("/.git/", "/__pycache__/", "/.venv/", "/venv/", "/.pytest_cache/",
                 "/.ruff_cache/", "/.mypy_cache/", ".egg-info/")


def _skill_dir(kind: str) -> Path:
    return _OPT_DIR / f"propose-{kind}"


def _instructions_md(kind: str) -> Path:
    return _skill_dir(kind) / "instructions.md"


def _original_base() -> Path:
    """The immutable original scaffold, for the cumulative diff_from_base. Defaults to
    scaffold.DEFAULT_BASE; override with MICRO_SCAFFOLD_BASE."""
    return Path(os.environ.get("MICRO_SCAFFOLD_BASE") or scaffold.DEFAULT_BASE)


def _materialize_from(src: Path, dst: Path) -> None:
    """Copy the parent scaffold `src` -> candidate harness dir `dst`. Changes accumulate because
    `src` is the frontier-best (not the fixed base). `scaffold._IGNORE` strips VCS/cache noise."""
    if not (src / "pyproject.toml").exists():
        sys.exit(f"[propose] parent scaffold {src} is not an installable package; "
                 f"set MICRO_SCAFFOLD_BASE / a valid MHO_RUN_DIR layout")
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=scaffold._IGNORE)
    print(f"[propose] materialized parent scaffold {src} -> {dst}")


def _derive_paths(candidate_dir: Path) -> dict[str, Path]:
    """Derive every proposer input path from the run layout + the target candidate dir,
    instead of ~6 individual env vars. Requires MHO_RUN_DIR (the experiment root); the
    candidate's harness dir is derived as <RUN>/candidates/<tag>/harness:
      frontier  = <RUN>/frontier.json
      summary   = <RUN>/evolution_summary.jsonl
      diff_dir  = <candidate>/../diff                 (sibling of harness under the candidate)
      parent    = <RUN>/candidates/<best>/harness     (frontier-best; else the base scaffold)
      trials    = <RUN>/candidates/<best>/eval        (the frontier-best's train-sample eval --
                    the eval the proposer analyzes). `best` is read from frontier _best.candidate.
    """
    run = Path(os.environ.get("MHO_RUN_DIR") or "").expanduser()
    if not run.is_dir():
        sys.exit(f"[propose] MHO_RUN_DIR not set or missing: {run}")
    # Relocated into candidates/ (the optimizer's single accessible root).
    frontier = run / "candidates" / "frontier.json"
    summary = run / "candidates" / "summary.json"
    diff_dir = candidate_dir.parent / "diff"
    best_tag = ""
    if frontier.is_file():
        try:
            best_tag = str(json.loads(frontier.read_text()).get("_best", {}).get("candidate", ""))
        except json.JSONDecodeError:
            pass
    # Parent = the frontier-best candidate's harness dir. The baseline (iter 0) never
    # materializes a harness (it is only an eval), so fall back to the base scaffold when the
    # best candidate has no harness yet.
    # No frontier yet (--skip-baseline): best_tag is empty. Never fall back to Path(""): it is
    # the cwd (the MHO repo, which has a pyproject.toml), not the base scaffold.
    parent = (run / "candidates" / best_tag / "harness") if best_tag else None
    if parent is None or not (parent / "pyproject.toml").exists():
        parent = _original_base()
    cand_trials: list[Path] = []
    _tags = sorted((d for d in (run / "candidates").glob("candidate_*") if d.is_dir()),
                   key=lambda d: d.name, reverse=True)
    _ordered = [run / "candidates" / best_tag] if best_tag else []
    _ordered += [t for t in _tags if t.name != best_tag]
    for _c in _ordered:
        if len(cand_trials) >= _MAX_TRIAL_DIRS:
            break
        _src = _c / "eval_after" if (_c / "eval_after").is_dir() else _c / "eval_before"
        if _src.is_dir() and any(_src.glob("*/result.json")):
            cand_trials.append(_src)
    trials = cand_trials if cand_trials else Path("")
    return {"frontier": frontier, "summary": summary, "diff_dir": diff_dir,
            "parent": parent, "trials": trials, "best": best_tag}


def _stage_prior_results(dst: Path, paths: dict[str, Path]) -> None:
    """Copy prior eval results INTO the workspace (eval_prior/) so the proposer agent can
    open them as files (not only as inline prompt text). Stages: frontier.json,
    evolution_summary.jsonl, aggregated.jsonl, and a bounded sample of the raw trial dirs
    (result.json + the readable + token-sparse trajectory transcripts). No-op when the
    sources are absent (first iteration). Excluded from the candidate diff by /eval_prior/."""
    # VALIDATION ISOLATION: the optimizer only ever sees the TRAIN-SAMPLE eval (the proposer's
    # improvement signal). The val-split eval (eval-val/) is the held-out accept/reject gate and
    # MUST NEVER be staged/read by the proposer -- doing so would contaminate the accept decision
    # and overfit the val set. The trials are derived (paths["trials"]) ONLY from the train-sample eval,
    # so staging from it is safe; refuse any path that looks like a val eval just in case.
    prior = dst / "eval_prior"
    trials = paths["trials"]
    trial_srcs = trials if isinstance(trials, list) else ([trials] if trials and Path(trials).is_dir() else [])
    for _t in trial_srcs:
        if "evaluation" in _t.parts or "eval-val" in _t.parts:
            raise RuntimeError(
                "refusing to stage val-split trials into the proposer workspace: "
                f"{_t} (validation set must stay hidden from the optimizer)"
            )
    # NOTE: frontier.json + evolution_summary.jsonl are intentionally NOT staged into
    # eval_prior/ -- they live at the run root (<RUN>/frontier.json, <RUN>/evolution_summary.jsonl)
    # and the proposer workspace is a subdir of the run, so the agent reads them at ../../.
    prior.mkdir(parents=True, exist_ok=True)
    if trial_srcs:
        traj = prior / "trials"
        _n = 0
        for _src in trial_srcs:
            _cand = _src.parent.name
            for trial_dir in sorted(_src.glob("*")):
                if _n >= _MAX_TRIAL_DIRS:
                    break
                if not trial_dir.is_dir():
                    continue
                tgt = traj / f"{_cand}__{trial_dir.name}"
                tgt.mkdir(parents=True, exist_ok=True)
                for rel in ("result.json", "agent/mini-swe-agent.txt", "agent/mini-swe-agent.trajectory.json"):
                    f = trial_dir / rel
                    if f.is_file():
                        tf = tgt / rel
                        tf.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, tf)
                _n += 1
    print(f"[propose] staged prior eval results in {prior}")


def _filter_diff(diff_text: str) -> str:
    """Drop per-file sections whose path hits an excluded fragment. git-diff output is a sequence
    of sections each starting with 'diff --git '; skip a whole section when its header matches."""
    out_lines: list[str] = []
    skip = False
    for line in diff_text.splitlines(keepends=True):
        if line.startswith("diff --git "):
            skip = any(frag in line for frag in _DIFF_EXCLUDE)
        if not skip:
            out_lines.append(line)
    return "".join(out_lines)


def _diff_only_vcs(a: Path, b: Path) -> bool:
    """True if a and b differ ONLY in excluded (VCS/cache) paths -- i.e. no real code change.
    Uses the same filter as the emitted diffs."""
    r = subprocess.run(["git", "diff", "--no-index", "--no-color", str(a), str(b)],
                       capture_output=True, text=True, errors="replace")
    return _filter_diff(r.stdout).strip() == ""


def _write_diff(a: Path, b: Path, out: Path) -> None:
    """Write a git-format patch of a->b (two dirs) via `git diff --no-index` (no repo needed),
    with VCS/cache noise filtered out. Exit code 1 just means 'differences found'; >1 is a real
    error."""
    r = subprocess.run(
        ["git", "diff", "--no-index", "--no-color", str(a), str(b)],
        capture_output=True, text=True, errors="replace",   # staged trial output can hold non-UTF-8 bytes
    )
    if r.returncode > 1:
        print(f"[propose] WARN: git diff {a} {b} failed rc={r.returncode}: {r.stderr[:200]}", file=sys.stderr)
    filtered = _filter_diff(r.stdout)
    out.write_text(filtered)
    print(f"[propose] wrote {out} ({len(filtered.splitlines())} lines of real changes)")


def _emit_diffs(dst: Path, paths: dict[str, Path]) -> None:
    """Two provenance patches per iteration: cumulative (base->candidate) + incremental
    (parent->candidate). Written OUTSIDE dst so they don't pollute the installable package or
    each other's diff. Loc: <candidate>/../diff (sibling of the harness dir)."""
    diff_dir = paths["diff_dir"]
    diff_dir.mkdir(parents=True, exist_ok=True)
    _write_diff(_original_base(), dst, diff_dir / "diff_from_base.patch")
    _write_diff(paths["parent"], dst, diff_dir / "diff_from_parent.patch")


PARENT_MODES = ("best", "free", "novelty")
_MODE_BLOCK = re.compile(r"<!-- if MHO_PARENT_MODE=([\w|]+) -->\n(.*?)<!-- endif -->\n", re.S)


def render_instructions(text: str, mode: str = "best") -> str:
    """Keep the `<!-- if MHO_PARENT_MODE=<mode>[|<mode>...] -->` ... `<!-- endif -->` blocks that name `mode`, drop
    the others (and every marker). Text outside any block is shared by all modes."""
    if mode not in PARENT_MODES:
        raise ValueError(f"MHO_PARENT_MODE {mode!r}: choose from {PARENT_MODES}")
    for m in _MODE_BLOCK.finditer(text):
        bad = set(m.group(1).split("|")) - set(PARENT_MODES)
        if bad:
            raise ValueError(f"instructions block for unknown MHO_PARENT_MODE {sorted(bad)}")
    return _MODE_BLOCK.sub(lambda m: m.group(2) if mode in m.group(1).split("|") else "", text)


def _build_instructions(instructions_md: Path, sibling_note: str = "", mode: str = "best") -> str:
    """The full proposer message, read from the kind's instructions.md with the parent mode's blocks kept (see
    render_instructions). Prior results are MOUNTED in the workspace, so the message only points the agent at
    them -- nothing is inlined here."""
    text = instructions_md.read_text() if instructions_md.exists() else ""
    return render_instructions(text, mode) + sibling_note


# One direction per sibling (the loop runs --proposals siblings from the same evidence; without
# this they tend to make the same edit). Cycled when there are more siblings than directions.
SIBLING_FOCUS = (
    "the single most frequent failure mode in the trials",
    "a failure mode OTHER than the most frequent one (the obvious fix is covered by a sibling)",
    "efficiency: the same accuracy with fewer wasted turns / output tokens (e.g. stop earlier "
    "when the answer is settled, avoid repeated or redundant steps)",
    "a larger change to the scaffold's strategy (how it plans, checks its work, or decides "
    "when it is done) rather than a local fix",
)


def sibling_note(tag: str, sibling: str) -> str:
    """Extra instructions for sibling k of M (MHO_PROPOSE_SIBLING="k/M"); "" when M == 1."""
    try:
        k, m = (int(x) for x in sibling.split("/"))
    except ValueError:
        return ""
    if m <= 1:
        return ""
    focus = SIBLING_FOCUS[(k - 1) % len(SIBLING_FOCUS)]
    return (f"\n\n## Parallel proposals\nThis is proposal {k} of {m} written at the same time "
            f"from the same evidence; the best one that improves on the train sample is kept. "
            f"Make yours DIFFERENT from what the others are likely to try. Your focus: {focus}.\n"
            f"The sibling candidates (same tag with another letter) are being written right now: "
            f"do not read or copy them. Write only under {tag}/.\n")


def target_note(tag: str, free: bool = False, novelty: bool = False) -> str:
    """Which candidate this session writes (instructions.md only says `<tag>`)."""
    holds = ("it already holds a copy of your novelty-slot parent" if novelty
             else "it will hold a copy of the parent you choose in step 1" if free
             else "it already holds a copy of the current best harness")
    return (f"\n\n## Your candidate\nThis session's candidate is `{tag}`: edit only "
            f"`./{tag}/harness/` ({holds}) and "
            f"write its rationale to `./{tag}/harness/CANDIDATE.md`.\n")


def _novelty_parent(cand_unit: Path, cand_root: Path) -> tuple[str, dict] | None:
    """MHO_PARENT_MODE=novelty: the parent hfloop wrote to <tag>/parent.json, with its parents.json row; None (the
    caller falls back to the frontier-best session) when it is missing or has no harness."""
    try:
        p = str(json.loads((cand_unit / "parent.json").read_text())["parent"])
    except (OSError, ValueError, KeyError):
        return None
    if not (cand_root / p / "harness" / "pyproject.toml").exists():
        return None
    try:
        rows = json.loads((cand_root / "parents.json").read_text()).get("candidates") or []
    except (OSError, ValueError):
        rows = []
    return p, next((r for r in rows if r.get("candidate") == p), {})


def _free_session(cand_root: Path, tags: list[str], paths: dict[str, dict], instructions: str,
                  skill_dir: Path, unfinished=None) -> bool:
    """MHO_PARENT_MODE=free: one session picks a parent per tag (step 1), the loop copies each in, the same session
    makes the changes (step 2). Updates paths[tag]["parent"]. False (nothing done) when the menu has at most one
    parent: the caller then runs the plain single-step session on the frontier-best."""
    eligible = eligible_parents(cand_root)
    if os.environ.get("MHO_PARENT_MODE", "best") != "free" or len(eligible) <= 1:
        return False
    default = paths[tags[0]]["best"] or next(iter(eligible))
    for t in tags:
        (cand_root / t).mkdir(parents=True, exist_ok=True)
        (cand_root / t / "parent.json").unlink(missing_ok=True)

    def then() -> str:
        chosen = {}
        for t in tags:
            unit = cand_root / t
            p, why = resolve_parent(unit, eligible, default)
            h = unit / "harness"
            if h.exists():                     # written in step 1 against the instructions: keep it aside
                aside = unit / "harness.step1"
                if aside.exists():
                    shutil.rmtree(aside)
                os.replace(h, aside)
            _materialize_from(cand_root / p / "harness", h)
            paths[t]["parent"] = cand_root / p / "harness"
            chosen[t] = (p, why)
            print(f"[propose] {t}: parent {p}" + (f" ({why})" if why else ""), flush=True)
        return implement_note(chosen)

    _run_openhands(cand_root, instructions + choose_note(tags, default), skill_dir, then, unfinished=unfinished)
    return True


def joint_note(base: str, tags: list[str], free: bool = False) -> str:
    """Instructions for ONE session that writes every sibling of a round (MHO_PROPOSE_TAGS).
    The point of a joint session over independent ones: it can choose M ideas that differ on
    purpose, instead of M sessions converging on the same obvious fix."""
    n = len(tags)
    dirs = "\n".join(f"  - `./{t}/harness/`  (rationale: `./{t}/harness/CANDIDATE.md`)"
                     for t in tags)
    menu = "\n".join(f"  - {f}" for f in SIBLING_FOCUS)
    holds = ("Each directory will hold a copy of the parent you choose for it in step 1 (they may differ)"
             if free else "Every directory already holds a copy of the current best harness")
    return f"""

## This session writes {n} candidates
This round evaluates {n} candidates side by side on the same train sample; the one with the
strongest train-gate evidence goes to val. You write ALL {n} in this one session. This
overrides "exactly one improved scaffold" in the skill: produce one per directory below, and
each one is still exactly ONE mechanism with its own CANDIDATE.md. {holds}:
{dirs}

1. Analyze first (summary.json, frontier.json, the traces), as the skill describes.
2. Write `./{base}.ROUND_PLAN.md` BEFORE editing any harness: {n} hypotheses, one per
   directory, each naming (a) the failure mode it targets, with evidence from the traces,
   (b) the part of the scaffold it changes (prompt / agent loop / tools / context handling /
   answer extraction / verification / ...), and (c) why it is not a repeat of an earlier
   candidate in summary.json. The {n} must differ in failure mode or in mechanism, not be
   variants of one idea: if two would be judged by the same trace evidence, replace one.
   Directions to spread over (not assignments):
{menu}
3. Implement each hypothesis in its own directory, independently: no candidate may depend on
   another's change, and do not copy one candidate's edit into another.
4. Check every directory still imports, and write each CANDIDATE.md.
A directory you leave unchanged or broken is re-proposed by a separate session, so finish all
{n}. Do not edit anything outside these {n} harness directories and the plan file.
"""


# ----------------------------------------------------------------------------------------- free parent choice
def eligible_parents(cand_root: Path) -> dict[str, dict]:
    """The parent menu: candidates/parents.json rows marked eligible whose harness is on disk (hfloop writes it)."""
    try:
        doc = json.loads((cand_root / "parents.json").read_text())
    except (OSError, ValueError):
        return {}
    return {str(r["candidate"]): r for r in doc.get("candidates", [])
            if r.get("eligible", True) and (cand_root / str(r["candidate"]) / "harness" / "pyproject.toml").exists()}


def resolve_parent(cand_unit: Path, eligible: dict[str, dict], default: str) -> tuple[str, str]:
    """(parent tag, reason) from <tag>/parent.json; `default` when it is missing or names no eligible candidate.
    parent.json is rewritten with the resolved choice (and what was asked for, on a fallback)."""
    f = cand_unit / "parent.json"
    try:
        asked = json.loads(f.read_text())
    except (OSError, ValueError):
        asked = {}
    want = str(asked.get("parent") or "").strip().strip("/").removesuffix("/harness")
    reason = str(asked.get("reason") or "")
    if want in eligible and want != cand_unit.name:
        out = {"parent": want, "reason": reason}
    else:
        why = "no parent.json" if not asked else f"{want or '(empty)'} is not on the parent menu"
        out = {"parent": default, "reason": reason, "fallback": f"{why}; used the current reference",
               "requested": want or None}
    f.write_text(json.dumps(out, indent=1))
    return out["parent"], out.get("fallback") or reason


def choose_note(tags: list[str], reference: str) -> str:
    """Step 1 of a free-parent session: what to write and when to stop (the guidance on choosing is in
    instructions.md's MHO_PARENT_MODE=free blocks)."""
    files = ", ".join(f"`./{t}/parent.json`" for t in tags)
    return f"""

## Step 1 of 2: choose your parent
The current reference (what your candidate will be raced against) is `{reference}`. Analyze,
then write {files} as
  {{"parent": "<candidate tag from parents.json>", "reason": "<one or two sentences>"}}
and END YOUR TURN. Do not create or edit any `harness/` directory in this step: the loop
copies the chosen parent's harness into place and then asks you to make your change.
"""


def novelty_note(parent: str, row: dict | None) -> str:
    """The novelty slot's parent, with what makes it different (from its parents.json row)."""
    nv = (row or {}).get("novelty") or {}
    wins, losses = nv.get("unique_wins") or [], nv.get("unique_losses") or []
    lines = [f"- novelty_A_excess {nv.get('novelty_A_excess')}, novelty_B_excess {nv.get('novelty_B_excess')}, "
             f"local_quality {nv.get('local_quality')}, val_est {(row or {}).get('val_est')}",
             f"- nearest neighbours: {', '.join(nv.get('nearest') or []) or '-'}",
             f"- differs on: {'; '.join(nv.get('differs_on') or []) or '-'}",
             f"- unique wins ({len(wins)}): {', '.join(wins[:15]) or '-'}",
             f"- unique losses ({len(losses)}): {', '.join(losses[:15]) or '-'}"]
    return (f"\n\n## Your parent (novelty slot): `{parent}`\n" + "\n".join(lines)
            + f"\nIts probe traces are under `./{parent}/eval_after/` (the task ids above are `<task>__r<k>` "
              f"dirs there); its code under `./{parent}/harness/`.\n")


def implement_note(chosen: dict[str, tuple[str, str]]) -> str:
    """Step 2 of a free-parent session: the chosen parents are in place."""
    lines = "\n".join(f"  - `./{t}/harness/` now holds a copy of `{p}`'s harness"
                      + (f" (fallback: {why})" if "used the current reference" in why else "")
                      for t, (p, why) in chosen.items())
    return f"""## Step 2 of 2: make your change
{lines}
Make the change you planned on top of it, exactly as the instructions say (one mechanism,
minimal and additive, the package must still import), and write `CANDIDATE.md` in the
harness directory, naming the parent you built on and why.
"""


def _env_int(env, name: str) -> int | None:
    v = (env.get(name) or "").strip()
    if not v:
        return None
    n = int(v)
    if n <= 0:
        raise ValueError(f"{name} must be a positive integer, got {v!r}")
    return n


def _llm_limits(env=os.environ) -> dict:
    """Optional LLM(max_input_tokens=, max_output_tokens=, timeout=) from the env (unset keys omitted)."""
    out = {}
    for key, name in (("max_input_tokens", "OPTIMIZER_MAX_INPUT_TOKENS"),
                      ("max_output_tokens", "OPTIMIZER_MAX_OUTPUT_TOKENS"),
                      ("timeout", "OPTIMIZER_LLM_TIMEOUT_S")):
        n = _env_int(env, name)
        if n is not None:
            out[key] = n
    return out


def _condenser_config(env=os.environ) -> dict | None:
    """LLMSummarizingCondenser kwargs (minus llm), or None when OPTIMIZER_CONDENSE_AT_TOKENS is unset.

    max_tokens triggers a summary before a request would overflow; keep_first keeps the system
    prompt and the task instructions verbatim so the proposer never loses its brief."""
    at = _env_int(env, "OPTIMIZER_CONDENSE_AT_TOKENS")
    if at is None:
        return None
    lim = _llm_limits(env)
    if "max_input_tokens" in lim and at >= lim["max_input_tokens"]:
        raise ValueError("OPTIMIZER_CONDENSE_AT_TOKENS must be below OPTIMIZER_MAX_INPUT_TOKENS")
    max_events = _env_int(env, "OPTIMIZER_CONDENSE_MAX_EVENTS") or 240
    keep_first = int((env.get("OPTIMIZER_CONDENSE_KEEP_FIRST") or "2").strip())
    if not 0 <= keep_first < max_events // 2 - 1:
        raise ValueError("OPTIMIZER_CONDENSE_KEEP_FIRST must be >= 0 and leave room below max_events // 2")
    return {"max_tokens": at, "max_size": max_events, "keep_first": keep_first}


def _budget_note(env=os.environ) -> str:
    """Working-budget paragraph appended to the instructions when OPTIMIZER_STEP_BUDGET is set."""
    n = _env_int(env, "OPTIMIZER_STEP_BUDGET")
    if n is None:
        return ""
    return (f"\n\n## Working budget\nYou have about {n} tool calls and a wall-clock limit for this session. "
            f"Spend at most about {n // 3} on analysis, then make your code change; leave the rest for "
            "checking it imports and writing CANDIDATE.md. A session that ends with the harness unchanged "
            "produces nothing. Read the recorded traces and logs instead of re-running task environments "
            "yourself (no servers, port forwards or long scripts from the tasks): those commands time out "
            "and use up the session.\n")


NUDGE = ("Your session stopped, but {what}. Stop analysing now. Implement your best hypothesis as a code "
         "change in {where}, check that it still imports, write CANDIDATE.md, then finish. Use the terminal "
         "and file_editor tools directly (skills are already loaded; do not call invoke_skill through the "
         "terminal).")


def _run_openhands(workspace: Path, instructions: str, skill_dir: Path,
                   then: Callable[[], str | None] | None = None, unfinished=None) -> None:
    """Run one proposer conversation. `unfinished()` -> (what, where) | None says whether the candidate
    still needs work; with OPTIMIZER_NUDGES > 0 the same conversation is resumed with a nudge that many
    times. An error in the last attempt is re-raised (as before). `then()` (free parent choice): after the
    first message's run, returns the step-2 message (the chosen parents are in place by then); nudges apply
    to step 2 only (in step 1 there is no harness to check yet)."""
    instructions = instructions + _budget_note()
    # Lazy import: only the actual proposal needs the SDK (env must provide it).
    from openhands.sdk import LLM, Agent, AgentContext, Conversation, LocalWorkspace, Tool
    from openhands.sdk.skills.skill import Skill
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.task_tracker import TaskTrackerTool
    from openhands.tools.terminal import TerminalTool

    model = os.environ.get("OPTIMIZER_MODEL", None)
    api_key = os.environ.get("OPTIMIZER_LLM_API_KEY", None)
    base_url = os.environ.get("OPTIMIZER_LLM_BASE_URL", None)
    llm = LLM(model=model, api_key=api_key, base_url=base_url, **_llm_limits())
    condenser = None
    ccfg = _condenser_config()
    if ccfg is not None:
        from openhands.sdk.context.condenser import LLMSummarizingCondenser
        # Same endpoint, separate usage id so summary tokens are reported apart from the agent's.
        condenser = LLMSummarizingCondenser(llm=llm.model_copy(update={"usage_id": "condenser"}), **ccfg)
        print(f"[propose] condenser on: {ccfg}", flush=True)
    # Load the propose-harness skill (AgentSkills standard) so the SDK exposes it in
    # <available_skills> and auto-injects its content when triggered. `Skill.load` directly
    # on SKILL.md is used because load_skills_from_dir's dir discovery did not pick it up.
    skill = Skill.load(skill_dir / "SKILL.md")
    agent_context = AgentContext(
        skills=[skill],
        load_public_skills=False,
    )
    agent = Agent(
        llm=llm,
        tools=[
            Tool(name=TerminalTool.name),
            Tool(name=FileEditorTool.name),
            Tool(name=TaskTrackerTool.name),
        ],
        agent_context=agent_context,
        condenser=condenser,
    )
    # Operate IN-PLACE on the candidate dir. Passing a bare string coerces OpenHands into a
    # default/isolated workspace, so the agent's edits never touch our dir (candidate == parent).
    # LocalWorkspace(working_dir=...) roots the agent's Terminal/FileEditor tools at our snapshot.
    conv_kw = {}
    max_iter = _env_int(os.environ, "OPTIMIZER_MAX_ITERATIONS")
    if max_iter is not None:
        conv_kw["max_iteration_per_run"] = max_iter
    conversation = Conversation(agent=agent, workspace=LocalWorkspace(working_dir=str(workspace)), **conv_kw)
    nudges = _env_int(os.environ, "OPTIMIZER_NUDGES") or 0

    def run(message: str, check) -> None:
        for attempt in range(nudges + 1):
            conversation.send_message(message)
            err = None
            try:
                conversation.run()
            except Exception as e:  # LLM timeout, context error, ...: the conversation can be resumed
                err = e
            todo = check() if (check is not None and attempt < nudges) else None
            if todo is None:
                if err is not None:
                    raise err
                return
            what, where = todo
            print(f"[propose] nudge {attempt + 1}/{nudges}: {what}"
                  + (f" (session ended with {type(err).__name__})" if err is not None else ""), flush=True)
            message = NUDGE.format(what=what, where=where)

    if then is None:
        run(instructions, unfinished)
        return
    run(instructions, None)                      # step 1: choose the parent(s)
    follow = then()                              # free parent: materialize the choice, then step 2
    if follow:
        run(follow, unfinished)


def _py_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*.py") if ".venv" not in p.parts and "__pycache__" not in p.parts]


def _validate_candidate(dst: Path, parent: Path) -> tuple[bool, str]:
    """Reject a broken/gutted candidate. `pyproject.toml` alone is NOT enough -- a proposer can
    delete the whole src tree and still leave an 'installable' shell. Require: pyproject present,
    a non-trivial number of .py files vs the parent (not gutted), and every .py parses."""
    if not (dst / "pyproject.toml").exists():
        return False, "lost pyproject.toml"
    cand_py, parent_py = _py_files(dst), _py_files(parent)
    if not cand_py:
        return False, "no .py files remain (scaffold gutted)"
    # Guard against wholesale deletion: keep at least 70% of the parent's source files.
    floor = max(1, int(len(parent_py) * 0.7))
    if len(cand_py) < floor:
        return False, f"only {len(cand_py)}/{len(parent_py)} .py files remain (< {floor}; likely deleted the scaffold)"
    import ast as _ast
    for f in cand_py:
        try:
            _ast.parse(f.read_text())
        except (SyntaxError, UnicodeDecodeError) as e:
            return False, f"{f.relative_to(dst)} does not parse: {e}"
    return True, f"{len(cand_py)} .py files, all parse"


def main() -> int:
    run = Path(os.environ.get("MHO_RUN_DIR") or "")
    tag = os.environ.get("MHO_TAG", "")
    kind = os.environ.get("MHO_PROPOSE_KIND", "harness")
    if not run.is_dir() or not tag:
        sys.exit("[propose] MHO_RUN_DIR (experiment root) and MHO_TAG are required")
    if kind not in PROPOSE_KINDS:
        sys.exit(f"[propose] unknown MHO_PROPOSE_KIND {kind!r} (choose from {PROPOSE_KINDS})")

    cand_root = run / "candidates"                # optimizer's single accessible root
    cand_unit = cand_root / tag                   # one dir per candidate: harness/ + model_specs/
    harness_dst = cand_unit / "harness"           # installable scaffold (kind == harness)
    spec_dst = cand_unit / "model_specs"          # what-the-model-should-learn specs (kind == model)
    paths = _derive_paths(harness_dst)
    parent = paths["parent"]

    # Workspace = candidates/ (the whole candidate archive). The optimizer thus sees EVERYTHING:
    # frontier.json, summary.json, every candidate's harness/, status.json (accepted/rejected),
    # eval_before/ + eval_after/ train-sample traces -- no eval_prior/ staging needed. The agent
    # edits <tag>/harness (harness) OR writes <tag>/model_specs (model) -- the only writable
    # output; it should treat other candidates + summary/frontier as read-only reference
    # (enforced soft by instructions; the proposal diff only counts harness/ or model_specs/).
    cand_root.mkdir(parents=True, exist_ok=True)
    tags = [t for t in os.environ.get("MHO_PROPOSE_TAGS", "").split(",") if t.strip()]
    if len(tags) > 1:
        if kind != "harness":
            sys.exit("[propose] a joint session (MHO_PROPOSE_TAGS) is harness-only")
        return _main_joint(cand_root, tag, tags)
    cand_unit.mkdir(parents=True, exist_ok=True)
    note = sibling_note(tag, os.environ.get("MHO_PROPOSE_SIBLING", "1/1"))
    if note:
        print(f"[propose] sibling {os.environ.get('MHO_PROPOSE_SIBLING')}: "
              f"{note.split('Your focus: ')[1].splitlines()[0]}", flush=True)
    mode = os.environ.get("MHO_PARENT_MODE", "best")
    free = kind == "harness" and mode == "free" and len(eligible_parents(cand_root)) > 1
    slot_parent = _novelty_parent(cand_unit, cand_root) if kind == "harness" and mode == "novelty" else None
    unfinished = None
    if kind == "harness":
        def unfinished():
            par = paths["parent"]                # the chosen parent (free / novelty) once it is in place
            ok, reason = _validate_candidate(harness_dst, par)
            if not ok:
                return f"candidate {tag}'s harness is invalid ({reason})", str(harness_dst)
            if _diff_only_vcs(par, harness_dst):
                return f"candidate {tag}'s harness is still identical to its parent", str(harness_dst)
            return None
    if slot_parent:
        tag_p, row = slot_parent
        _materialize_from(cand_root / tag_p / "harness", harness_dst)
        paths["parent"] = cand_root / tag_p / "harness"
        print(f"[propose] novelty slot: parent {tag_p}", flush=True)
        _run_openhands(cand_root, _build_instructions(_instructions_md(kind),
                                                      target_note(tag, novelty=True) + note + novelty_note(tag_p, row),
                                                      "novelty"),
                       _skill_dir(kind), unfinished=unfinished)
        parent = paths["parent"]
    elif free:
        _free_session(cand_root, [tag], {tag: paths},
                      _build_instructions(_instructions_md(kind), target_note(tag, True) + note, "free"),
                      _skill_dir(kind), unfinished=unfinished)
        parent = paths["parent"]
    else:
        if kind == "harness":
            _materialize_from(parent, harness_dst)    # accumulate: build on the frontier-best
            note = target_note(tag) + note
            if paths["best"]:
                (cand_unit / "parent.json").write_text(json.dumps({"parent": paths["best"], "reason": "reference"}))
        _run_openhands(cand_root, _build_instructions(_instructions_md(kind), note), _skill_dir(kind),
                       unfinished=unfinished)

    if kind == "model":
        from mho.optimizer import model_spec
        specs = sorted(p for p in spec_dst.rglob("*.md") if "eval_prior" not in str(p)) if spec_dst.is_dir() else []
        if not specs:
            print("[propose] ERROR: model proposer wrote no specs under " + str(spec_dst), file=sys.stderr)
            return 3
        bad: list[str] = []
        for f in specs:
            try:
                model_spec.validate_file(f)
            except (ValueError, OSError) as e:
                bad.append(str(e))
        if bad:
            print("[propose] ERROR: invalid model spec(s):\n  " + "\n  ".join(bad), file=sys.stderr)
            return 3
        print(f"[propose] model proposal: {len(specs)} valid model spec(s) -> {spec_dst}")
        return 0

    # kind == harness
    ok, code, _ = _check_harness(cand_unit, parent, paths)
    return 0 if ok else code


def _check_harness(cand_unit: Path, parent: Path, paths: dict[str, Path]) -> tuple[bool, int, str]:
    """Validate one harness candidate, emit its diffs, and record the verdict in
    <cand>/propose.json (the loop's HarnessKind.proposal_ok reads it). (ok, exit code, reason)."""
    harness_dst = cand_unit / "harness"
    ok, reason = _validate_candidate(harness_dst, parent)
    _emit_diffs(harness_dst, paths)   # always emit diffs -- useful to inspect even a rejected candidate
    code = 0
    if not ok:
        reason, code = f"candidate invalid -- {reason}", 1
    elif _diff_only_vcs(parent, harness_dst):
        ok, reason, code = False, "candidate is identical to the parent (no code change)", 2
    (cand_unit / "propose.json").write_text(json.dumps({"ok": ok, "reason": reason}))
    if not ok:
        print(f"[propose] ERROR: {cand_unit.name}: {reason} (diffs in the candidate diff dir)",
              file=sys.stderr)
        return ok, code, reason
    rationale = harness_dst / "CANDIDATE.md"
    print(f"[propose] candidate ready at {harness_dst} ({reason})"
          + (f"; rationale: {rationale}" if rationale.exists() else "; no CANDIDATE.md written"))
    return ok, code, reason


def _main_joint(cand_root: Path, base: str, tags: list[str]) -> int:
    """ONE session writes every candidate in `tags`; each is then validated on its own.
    Exit 0 if at least one is valid (the loop re-proposes the others on their own)."""
    units = [cand_root / t for t in tags]
    paths = {t: _derive_paths(u / "harness") for t, u in zip(tags, units)}
    parent = paths[tags[0]]["parent"]
    free = os.environ.get("MHO_PARENT_MODE", "best") == "free" and len(eligible_parents(cand_root)) > 1
    for u in units:
        (u / "propose.json").unlink(missing_ok=True)
        if not free:
            _materialize_from(parent, u / "harness")
    print(f"[propose] joint session: {len(tags)} candidates {', '.join(tags)} "
          + ("(free parent choice)" if free else f"from {parent}"), flush=True)
    try:
        def unfinished():
            left = [t for t, u in zip(tags, units)
                    if not _validate_candidate(u / "harness", paths[t]["parent"])[0]
                    or _diff_only_vcs(paths[t]["parent"], u / "harness")]
            if not left:
                return None
            return (f"{len(left)} of {len(tags)} candidates are still unchanged or invalid ({', '.join(left)})",
                    ", ".join(str(cand_root / t / "harness") for t in left))
        msg = _build_instructions(_instructions_md("harness"), joint_note(base, tags, free),
                                  "free" if free else "best")
        if free:
            _free_session(cand_root, tags, paths, msg, _skill_dir("harness"), unfinished=unfinished)
        else:
            _run_openhands(cand_root, msg, _skill_dir("harness"), unfinished=unfinished)
    except Exception as e:   # a crash part way still keeps the candidates already written
        import traceback
        traceback.print_exc()
        print(f"[propose] joint session ended with an error ({e!r}); checking what it wrote",
              file=sys.stderr, flush=True)
    results = {t: _check_harness(u, paths[t]["parent"], paths[t]) for t, u in zip(tags, units)}
    good = [t for t, (ok, _, _) in results.items() if ok]
    print(f"[propose] joint session: {len(good)}/{len(tags)} valid"
          + (f" ({', '.join(good)})" if good else ""), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())

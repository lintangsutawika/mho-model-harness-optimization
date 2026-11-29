"""Behavioral novelty of hfloop candidates, from their train-sample evidence (no LLM; deterministic).

Two behavior descriptors per harness, both computed on the fixed probe tasks (hfloop `probe_tasks`) every gated
candidate's evidence run covers:

  A  outcome vector    a_h[t] = mean reward of h's scored trials on probe task t (records.jsonl)
                       distance d_A = sum_t w_t |a_h[t] - a_g[t]| / sum_t w_t over the tasks both have, with
                       w_t = p_t (1 - p_t), p_t = the archive's mean a[t]: tasks every harness passes (or fails)
                       weigh ~0, contested tasks count. "The fraction of contested tasks where h and g disagree."
  B  trajectory stats  per harness: log-medians of turns / output tokens / wall seconds, the share of trials ending
                       submitted / timeout / context overflow / format error / other, the share of commands that
                       test / edit / inspect / install / run / other (regex classes), and test-before-submit.
                       Standardized across the archive (z); d_B = Euclidean / sqrt(#features).

Per harness: k nearest neighbours by d_A; novelty_A = mean d_A to them; floor_A = the distance between h's even- and
odd-indexed trials' vectors / sqrt(2) (two runs of the same harness also differ; the split halves are half as
precise as a full run); novelty_A_excess = novelty_A - floor_A. The same for B against A's neighbours.
local_quality = the fraction of the neighbours with a lower val_est (novelty search with local competition).
unique_wins / unique_losses: contested tasks h solves (a >= 0.75) that its neighbours fail (mean <= 0.25), and back.
differs_on: the 3 B features where h is farthest from its neighbours' mean, in plain units.

Regex command classes are a heuristic: every harness is classified by the same rules, so comparisons hold.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

END_CLASSES = ("submitted", "timeout", "context_overflow", "format_error", "other")
CMD_CLASSES = ("test", "edit", "inspect", "install", "run", "other")
_CMD_RULES = (   # first match wins; matched against the start of each shell segment
    ("test", re.compile(r"(python\d?(\.\d+)?\s+-m\s+)?(pytest|unittest|tox|nox)\b|(make|npm|yarn|pnpm|cargo|go)\s+test\b"
                        r"|\bctest\b|\bmvn\s+test\b|\./?(run_)?tests?(\.sh)?\b|(bash|sh)\s+\S*test\S*\.sh\b")),
    ("install", re.compile(r"(pip\d?|uv\s+pip|uv|conda|apt(-get)?|npm|yarn|pnpm|cargo|gem|go)\s+(install|add|get)\b"
                           r"|\bapt(-get)?\s+update\b")),
    ("edit", re.compile(r"(sed\s+-i|tee|apply_patch|patch|mv|cp|touch|mkdir|chmod|rm)\b|(cat|echo|printf)\b.*(>|<<)")),
    ("inspect", re.compile(r"(ls|cat|head|tail|less|more|grep|rg|find|tree|wc|file|stat|du|diff|git\s+(status|diff|log|show))\b")),
    ("run", re.compile(r"(python\d?(\.\d+)?|bash|sh|node|ruby|perl|java|go\s+run|cargo\s+run|\./)\S*")),
)
_SEGMENT = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_BASH_BLOCK = re.compile(r"```(?:bash|sh|shell)?\s*\n(.*?)```", re.S)


def classify_command(cmd: str) -> str:
    """The class of one shell command: the first rule any of its segments (split on && || ; |) matches, by rule
    order, so `cd x && pytest` is a test and `cat a | grep b` is inspect."""
    segs = [s.strip() for s in _SEGMENT.split(cmd.strip()) if s.strip()]
    segs = [re.sub(r"^(cd\s+\S+|export\s+\S+|timeout\s+\S+|sudo)\s*", "", s) or s for s in segs]
    for name, rule in _CMD_RULES:
        if any(rule.match(s) for s in segs):
            return name
    return "other"


def end_class(exit_status: str | None, error: str | None = None) -> str:
    s = f"{exit_status or ''} {error or ''}".lower()
    if "context" in s or "too long" in s or "maximum context" in s or "token limit" in s:
        return "context_overflow"
    if "format" in s:
        return "format_error"
    if "timeout" in s or "timed out" in s or "time limit" in s:
        return "timeout"
    if "submit" in s:
        return "submitted"
    return "other"


# ----------------------------------------------------------------------------------------------- per trial
@dataclass
class Trial:
    task: str
    index: int
    reward: float
    turns: int | None = None
    output_tokens: int | None = None
    wall: float | None = None
    end: str = "other"
    commands: list[str] = field(default_factory=list)


def _commands(traj: Mapping[str, Any]) -> tuple[int, list[str], str | None]:
    """(assistant turns, commands, exit status) of a mini-swe-agent trajectory (collected or rebuilt)."""
    turns, cmds, status = 0, [], (traj.get("info") or {}).get("exit_status")
    for m in traj.get("messages") or []:
        if not isinstance(m, Mapping):
            continue
        role = m.get("role")
        if role == "exit":
            status = (m.get("extra") or {}).get("exit_status") or status
        if role != "assistant":
            continue
        turns += 1
        found = []
        for tc in m.get("tool_calls") or []:
            args = ((tc or {}).get("function") or {}).get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    found.append(args)
                    continue
            if isinstance(args, Mapping) and args.get("command"):
                found.append(str(args["command"]))
        if not found:
            for a in ((m.get("extra") or {}).get("actions") or []):
                if isinstance(a, Mapping) and a.get("command"):
                    found.append(str(a["command"]))
        if not found and isinstance(m.get("content"), str):
            found = [b.strip() for b in _BASH_BLOCK.findall(m["content"]) if b.strip()]
        cmds += found
    return turns, cmds, status


def load_trials(trial_dirs: Iterable[Path], tasks: set[str] | None = None) -> list[Trial]:
    """Trials of one harness from its harbor-exported trial dirs (<task>__r<k>/ with harnessforge.json = the
    TrialRecord and agent/mini-swe-agent.trajectory.json). Env-failed and unfinished trials are dropped."""
    out: list[Trial] = []
    seen: set[tuple[str, int]] = set()
    for d in sorted(trial_dirs):
        try:
            rec = json.loads((d / "harnessforge.json").read_text())
        except (OSError, ValueError):
            continue
        if not rec.get("finished") or rec.get("env_failed"):
            continue
        task, idx = str(rec["task"]), int(rec.get("index", 0))
        if (tasks is not None and task not in tasks) or (task, idx) in seen:
            continue
        seen.add((task, idx))
        try:
            traj = json.loads((d / "agent" / "mini-swe-agent.trajectory.json").read_text(errors="replace"),
                              strict=False)
        except (OSError, ValueError):
            traj = {}
        turns, cmds, status = _commands(traj) if traj else (None, [], None)
        out.append(Trial(task, idx, float(rec.get("reward") or 0.0), turns, rec.get("output_tokens"),
                         rec.get("wall_seconds"), end_class(status, rec.get("error")), cmds))
    return out


def trials_from_records(records: Iterable[Mapping[str, Any]], tasks: set[str] | None = None) -> list[Trial]:
    """Outcome-only trials (A) from TrialRecord dicts, e.g. records.jsonl rows; first (task, index) wins."""
    out, seen = [], set()
    for r in records:
        if not r.get("finished") or r.get("env_failed"):
            continue
        key = (str(r["task"]), int(r.get("index", 0)))
        if (tasks is not None and key[0] not in tasks) or key in seen:
            continue
        seen.add(key)
        out.append(Trial(key[0], key[1], float(r.get("reward") or 0.0), output_tokens=r.get("output_tokens"),
                         wall=r.get("wall_seconds"), end=end_class(None, r.get("error"))))
    return out


# ----------------------------------------------------------------------------------------------- descriptors
def outcome_vector(trials: Sequence[Trial], parity: int | None = None) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for t in trials:
        if parity is None or t.index % 2 == parity:
            by.setdefault(t.task, []).append(t.reward)
    return {k: sum(v) / len(v) for k, v in by.items()}


def task_weights(vectors: Iterable[Mapping[str, float]]) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for v in vectors:
        for t, x in v.items():
            acc.setdefault(t, []).append(x)
    return {t: (p := sum(xs) / len(xs)) * (1 - p) for t, xs in acc.items() if len(xs) >= 2}


def dist_a(a: Mapping[str, float], b: Mapping[str, float], w: Mapping[str, float], min_common: int) -> float | None:
    common = [t for t in a.keys() & b.keys() if t in w]
    if len(common) < min_common:
        return None
    tot = sum(w[t] for t in common)
    if tot <= 0:
        return 0.0
    return sum(w[t] * abs(a[t] - b[t]) for t in common) / tot


def features(trials: Sequence[Trial], parity: int | None = None) -> dict[str, float] | None:
    ts = [t for t in trials if parity is None or t.index % 2 == parity]
    if not ts:
        return None
    f: dict[str, float] = {}
    for name, vals in (("turns", [t.turns for t in ts]), ("output_tokens", [t.output_tokens for t in ts]),
                       ("wall_s", [t.wall for t in ts])):
        vals = [v for v in vals if v]
        if vals:
            f[f"log_{name}"] = math.log(statistics.median(vals))
    for c in END_CLASSES:
        f[f"end_{c}"] = sum(t.end == c for t in ts) / len(ts)
    cmds = [classify_command(c) for t in ts for c in t.commands]
    if cmds:
        for c in CMD_CLASSES:
            f[f"cmd_{c}"] = cmds.count(c) / len(cmds)
        sub = [t for t in ts if t.end == "submitted" and t.commands]
        if sub:
            f["test_before_submit"] = sum(any(classify_command(c) == "test" for c in t.commands[-3:])
                                          for t in sub) / len(sub)
    return f


def _standardizer(feats: Mapping[str, Mapping[str, float]]) -> dict[str, tuple[float, float]]:
    keys = set.intersection(*(set(f) for f in feats.values())) if feats else set()
    out = {}
    for k in sorted(keys):
        xs = [f[k] for f in feats.values()]
        sd = statistics.pstdev(xs) if len(xs) > 1 else 0.0
        if sd > 1e-9:
            out[k] = (statistics.fmean(xs), sd)
    return out


def dist_b(f: Mapping[str, float], g: Mapping[str, float], z: Mapping[str, tuple[float, float]]) -> float | None:
    ks = [k for k in z if k in f and k in g]
    if not ks:
        return None
    return math.sqrt(sum(((f[k] - g[k]) / z[k][1]) ** 2 for k in ks) / len(ks))


def _plain(k: str, mine: float, theirs: float) -> str:
    if k.startswith("log_"):
        return f"{k[4:]} {100 * (math.exp(mine - theirs) - 1):+.0f}%"
    return f"{k} {100 * theirs:.0f}% -> {100 * mine:.0f}%"


# ----------------------------------------------------------------------------------------------- the archive
def compute(outcomes: Mapping[str, Sequence[Trial]], behaviors: Mapping[str, Sequence[Trial]],
            val_est: Mapping[str, float | None], *, k: int = 5, min_trials: int = 100,
            min_common: int = 50) -> dict[str, dict[str, Any]]:
    """Novelty of every harness in the archive. `outcomes`: harness -> trials for A (records); `behaviors`:
    harness -> trials with trajectories for B (may be empty for a harness: B is then null for it). Harnesses with
    fewer than `min_trials` scored trials, or an archive of fewer than 3 such harnesses, get null novelty."""
    vec = {h: outcome_vector(ts) for h, ts in outcomes.items() if len(ts) >= min_trials}
    out: dict[str, dict[str, Any]] = {h: {"n_scored": len(outcomes.get(h, ())), "novelty_A": None,
                                          "novelty_A_excess": None, "novelty_B": None, "novelty_B_excess": None,
                                          "nearest": [], "local_quality": None, "unique_wins": [],
                                          "unique_losses": [], "differs_on": []} for h in outcomes}
    if len(vec) < 3:
        return out
    w = task_weights(vec.values())
    contested = {t for t, x in w.items() if x > 0.1}
    feats = {h: f for h in vec if (f := features(behaviors.get(h, ()))) is not None}
    z = _standardizer(feats)
    for h in vec:
        dists = sorted((d, g) for g in vec if g != h and (d := dist_a(vec[h], vec[g], w, min_common)) is not None)
        nn = [g for _, g in dists[:k]]
        if not nn:
            continue
        row = out[h]
        row["nearest"] = nn
        row["novelty_A"] = round(statistics.fmean(d for d, _ in dists[:k]), 4)
        even, odd = outcome_vector(outcomes[h], 0), outcome_vector(outcomes[h], 1)
        fl = dist_a(even, odd, w, min_common)
        if fl is not None:
            row["floor_A"] = round(fl / math.sqrt(2), 4)
            row["novelty_A_excess"] = round(row["novelty_A"] - row["floor_A"], 4)
        mine = val_est.get(h)
        theirs = [val_est.get(g) for g in nn if val_est.get(g) is not None]
        if mine is not None and theirs:
            row["local_quality"] = round(sum(x < mine for x in theirs) / len(theirs), 3)
        nmean = {t: statistics.fmean(vec[g][t] for g in nn if t in vec[g]) for t in contested
                 if t in vec[h] and any(t in vec[g] for g in nn)}
        row["unique_wins"] = sorted(t for t, m in nmean.items() if vec[h][t] >= 0.75 and m <= 0.25)
        row["unique_losses"] = sorted(t for t, m in nmean.items() if vec[h][t] <= 0.25 and m >= 0.75)
        if h in feats and z:
            db = [d for g in nn if g in feats and (d := dist_b(feats[h], feats[g], z)) is not None]
            if db:
                row["novelty_B"] = round(statistics.fmean(db), 4)
                fe, fo = features(behaviors[h], 0), features(behaviors[h], 1)
                fb = dist_b(fe, fo, z) if fe and fo else None
                if fb is not None:
                    row["floor_B"] = round(fb / math.sqrt(2), 4)
                    row["novelty_B_excess"] = round(row["novelty_B"] - row["floor_B"], 4)
                nb = [g for g in nn if g in feats]
                gap = sorted(((abs(feats[h][k_] - statistics.fmean(feats[g][k_] for g in nb)) / z[k_][1], k_)
                              for k_ in z if k_ in feats[h] and all(k_ in feats[g] for g in nb)), reverse=True)
                row["differs_on"] = [_plain(k_, feats[h][k_], statistics.fmean(feats[g][k_] for g in nb))
                                     for _, k_ in gap[:3]]
    return out


def pareto_ranks(points: Mapping[str, tuple[float | None, float | None]]) -> dict[str, int | None]:
    """Pareto rank (1 = not dominated) on two maximized objectives; a point with a None objective gets None."""
    pts = {h: p for h, p in points.items() if p[0] is not None and p[1] is not None}
    ranks: dict[str, int | None] = {h: None for h in points}
    rank, left = 1, dict(pts)
    while left:
        front = [h for h, (a, b) in left.items()
                 if not any(a2 >= a and b2 >= b and (a2 > a or b2 > b) for g, (a2, b2) in left.items() if g != h)]
        for h in front:
            ranks[h] = rank
            del left[h]
        rank += 1
    return ranks


def read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]

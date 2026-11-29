"""Has the evaluation drifted since a cached reference was measured? Re-run that reference on a prefix of the gate's
val tasks NOW, then compare it task by task with its cached records (same harness, same tasks; only time differs).

hfloop races every candidate against the reference's archived val records (`ref/<tag>/records.jsonl`). That is
valid while the evaluation's conditions (inference speed vs the agent timeout, sandbox hosts, pool load, network)
stay as they were; if they moved, the gap is credited to the candidates. This check measures the gap directly.

    # 1. a request cloned from the run's round-1 gate (same endpoint / options / site / concurrency per candidate)
    python scripts/optimize/drift_check.py request RUN_DIR --tasks 250 --out-dir OUT_DIR
    # 2. run it (anywhere hfloop's evals run; writes OUT_DIR/<run_id>/records.jsonl)
    python -m harnessforge.evals run OUT_DIR/<run_id>.request.json --poll 30
    # 3. compare with the cached reference records on the same tasks
    python scripts/optimize/drift_check.py compare RUN_DIR OUT_DIR/<run_id>/records.jsonl

Stdlib only (runs on a login node's python3). It never writes inside RUN_DIR.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


def _records(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def _scored(r: dict) -> bool:
    return bool(r.get("finished")) and not r.get("env_failed")


def cmd_request(a: argparse.Namespace) -> int:
    run = Path(a.run_dir)
    tmpl_path = run / "evals" / f"{a.template}.request.json"
    tmpl = json.loads(tmpl_path.read_text())
    ref = a.reference or json.loads((run / "hfloop.json").read_text())["reference"]
    harness = run / "candidates" / ref / "harness"
    if not (harness / "pyproject.toml").exists():
        sys.exit(f"{harness} is not a harness")
    out = Path(a.out_dir)
    if out.resolve().is_relative_to(run.resolve()):
        sys.exit("--out-dir must be outside the run dir (this check never writes into a run)")
    rid = a.run_id or f"drift-{ref}-{time.strftime('%Y%m%d-%H%M')}"
    req = {**tmpl, "run_id": rid, "candidates": [{"id": ref, "harness_dir": str(harness)}],
           "tasks": list(tmpl["tasks"][: a.tasks]), "trials": a.trials or tmpl["trials"], "out_dir": str(out)}
    if a.concurrency:
        req["concurrency"] = a.concurrency
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{rid}.request.json"
    p.write_text(json.dumps(req, indent=1))
    print(f"{p}\n  {ref} x {len(req['tasks'])} tasks x {req['trials']} trials, concurrency {req['concurrency']}, "
          f"cloned from {tmpl_path.name}")
    return 0


def _side(recs: list[dict], tasks: set[str]) -> dict:
    rs = [r for r in recs if r["task"] in tasks]
    scored = [r for r in rs if _scored(r)]
    errs = Counter(r.get("error") or "none" for r in scored if (r.get("reward") or 0) == 0)
    walls = [r["wall_seconds"] for r in scored if r.get("wall_seconds")]
    toks = [r["output_tokens"] for r in scored if r.get("output_tokens")]
    return {"trials": len(rs), "scored": len(scored), "env_failed": sum(bool(r.get("env_failed")) for r in rs),
            "unfinished": sum(not r.get("finished") for r in rs),
            "score": round(100 * statistics.fmean(r.get("reward") or 0.0 for r in scored), 2) if scored else None,
            "fail_errors": dict(errs.most_common(6)),
            "wall_s_median": round(statistics.median(walls), 1) if walls else None,
            "output_tokens_median": int(statistics.median(toks)) if toks else None}


def cmd_compare(a: argparse.Namespace) -> int:
    run = Path(a.run_dir)
    new = _records(Path(a.records))
    ref = new[0]["candidate"] if new else sys.exit("no records")
    cached = [r for r in _records(run / "ref" / ref / "records.jsonl") if r["candidate"] == ref]
    tasks = {r["task"] for r in new}

    def per_task(recs: list[dict]) -> dict[str, float]:
        by = defaultdict(list)
        for r in recs:
            if r["task"] in tasks and _scored(r):
                by[r["task"]].append(r.get("reward") or 0.0)
        return {t: statistics.fmean(v) for t, v in by.items()}

    now, then = per_task(new), per_task(cached)
    both = sorted(set(now) & set(then))
    diffs = [now[t] - then[t] for t in both]
    n = len(diffs)
    d = statistics.fmean(diffs) if n else float("nan")
    se = statistics.stdev(diffs) / math.sqrt(n) if n > 1 else float("nan")
    t = d / se if se and se > 0 else float("nan")
    moved = Counter("up" if x > 0 else "down" for x in diffs if x != 0)
    report = {"reference": ref, "tasks_paired": n, "d_points": round(100 * d, 2), "se_points": round(100 * se, 2),
              "t": round(t, 2), "tasks_moved": dict(moved),
              "now": _side(new, tasks), "cached": _side(cached, tasks),
              "reading": ("no detectable drift (|t| < 2): the cached reference is fine" if abs(t) < 2 else
                          "drift: the reference scores differently now than when cached -- "
                          + ("candidates were judged against a reference that is too high" if d < 0 else
                             "candidates were judged against a reference that is too low"))}
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("request", help="write the re-run request (cloned from a gate request of the run)")
    q.add_argument("run_dir")
    q.add_argument("--out-dir", required=True, help="where the evals run writes (outside the run dir)")
    q.add_argument("--tasks", type=int, default=250, help="prefix of the gate's task order (default: look 1)")
    q.add_argument("--trials", type=int, default=None, help="default: the template's")
    q.add_argument("--reference", default=None, help="default: hfloop.json's current reference")
    q.add_argument("--template", default="gate-r1", help="evals run id whose request is cloned")
    q.add_argument("--concurrency", type=int, default=None, help="default: the template's per-candidate value")
    q.add_argument("--run-id", default=None)
    q.set_defaults(fn=cmd_request)
    c = sub.add_parser("compare", help="paired comparison of the re-run with the cached reference records")
    c.add_argument("run_dir")
    c.add_argument("records", help="the re-run's records.jsonl")
    c.add_argument("--out", default=None, help="also write the report here")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

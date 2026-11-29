"""mho.hfloop: the harnessforge harness-search driver (pure helpers + the accept / top-up path with fake evals)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packages" / "harnessforge" / "src"))

from harnessforge.race_run import FileRun  # noqa: E402
from harnessforge.records import TrialRecord, read_jsonl, write_jsonl  # noqa: E402
from harnessforge.stats.reference import topup_plan  # noqa: E402
from mho.hfloop import (START, Config, Loop, evidence_tasks, per_candidate_concurrency, round_summary,  # noqa: E402
                        topup_groups, write_static_side)

TASKS = [f"t{i:03d}" for i in range(8)]


def rec(c, t, i, reward=1.0, **kw):
    return TrialRecord(candidate=c, task=t, index=i, finished=True, reward=reward, **kw)


def cfg(tmp: Path, **kw) -> Config:
    base = dict(run_dir=tmp / "run", start_harness=tmp / "start", dataset="/data", val_tasks=list(TASKS),
                screen_tasks=[f"s{i}" for i in range(20)], trials=4, proposals=2, rounds=1)
    base.update(kw)
    return Config(**base)


def test_concurrency_and_evidence_sampling():
    assert per_candidate_concurrency(1120, 4) == 280
    assert per_candidate_concurrency(10, 0) == 10
    a, b = evidence_tasks(list("abcdefghij"), 4, 1, 1), evidence_tasks(list("abcdefghij"), 4, 1, 2)
    assert len(a) == 4 and a == evidence_tasks(list("abcdefghij"), 4, 1, 1) and a != b
    assert len(evidence_tasks(["x"], 5, 1, 1)) == 1


def test_config_rejects_val_screen_overlap(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"run_dir": str(tmp_path / "r"), "start_harness": str(tmp_path), "dataset": "/d",
                             "val_tasks": ["a", "b"], "screen_tasks": ["b", "c"]}))
    with pytest.raises(ValueError, match="val tasks are in the screen pool"):
        Config.load(p)
    (tmp_path / "val.json").write_text(json.dumps({"tasks": ["a", "b"]}))
    (tmp_path / "screen.txt").write_text("c\nd\n")
    p.write_text(json.dumps({"run_dir": str(tmp_path / "r"), "start_harness": str(tmp_path), "dataset": "/d",
                             "val_tasks": str(tmp_path / "val.json"), "screen_tasks": str(tmp_path / "screen.txt"),
                             "fresh_looks": [1, 2]}))
    c = Config.load(p)
    assert c.val_tasks == ["a", "b"] and c.screen_tasks == ["c", "d"] and c.fresh_looks == (1, 2)


def test_topup_groups_by_missing_count():
    recs = [rec("B", t, i) for t in TASKS[:4] for i in range(4)] + [rec("B", TASKS[4], 0), rec("B", TASKS[5], 0),
                                                                    rec("B", TASKS[5], 1)]
    plan = topup_plan(recs, "B", TASKS, 4)
    g = topup_groups(plan)
    assert g == {2: [TASKS[5]], 3: [TASKS[4]], 4: TASKS[6:]}
    assert sum(k * len(v) for k, v in g.items()) == plan.n_units


def test_static_side_is_a_finished_filerun_side(tmp_path):
    recs = [rec("A", t, i) for t in TASKS for i in range(4)] + [rec("other", TASKS[0], 0)]
    side = write_static_side(tmp_path / "ref", "A", recs, TASKS, 4)
    run = FileRun({"A": side})
    assert run.done() and len(run.records()) == 32
    req = json.loads((side / "request.json").read_text())
    assert req["tasks"] == TASKS and req["trials"] == 4 and req["order"] == "task_major"


def test_round_summary_points_and_invalid():
    race = {"decisions": {"states": {"c1": {"verdict": "pass", "look": 2, "acc": {"d": 0.0612, "se": 0.0151, "t": 4.05},
                                            "reason": "look 2: pass"}}}}
    s = round_summary(1, START, race, ["c2"], "c1")
    assert s["candidates"]["c1"]["d_points"] == 6.12 and s["candidates"]["c1"]["se_points"] == 1.51
    assert s["candidates"]["c2"] == {"verdict": "invalid"} and s["accepted"] == "c1"


class FakeEvals:
    """Stands in for `python -m harnessforge.evals run REQ`: writes every requested unit as a finished trial."""

    def __init__(self, reward=1.0):
        self.calls, self.reward = [], reward

    def __call__(self, cmd, **kw):
        if "harnessforge.evals" in cmd and "run" in cmd:
            req = json.loads(Path(cmd[cmd.index("run") + 1]).read_text())
            self.calls.append(req)
            d = Path(req["out_dir"]) / req["run_id"]
            d.mkdir(parents=True, exist_ok=True)
            write_jsonl(d / "records.jsonl", [rec(c["id"], t, i, self.reward) for c in req["candidates"]
                                              for t in req["tasks"] for i in range(req["trials"])])
            (d / "status.json").write_text(json.dumps({"done": True}))
            (d / "request.json").write_text(json.dumps(req))
        return subprocess.CompletedProcess(cmd, 0, "", "")


def _start(tmp: Path) -> Path:
    h = tmp / "start"
    (h / "src").mkdir(parents=True)
    (h / "pyproject.toml").write_text("[project]\nname='x'\n")
    return h


def test_reference_step0_then_accept_with_topup(tmp_path):
    _start(tmp_path)
    fake = FakeEvals()
    loop = Loop(cfg(tmp_path, fresh="never"), "http://ep", runner=fake)
    side = loop.ensure_reference()
    assert fake.calls[0]["run_id"] == f"val-{START}" and fake.calls[0]["trials"] == 4
    assert len(read_jsonl(side / "records.jsonl")) == 32
    fr = json.loads((loop.cands / "frontier.json").read_text())
    assert fr["_best"]["candidate"] == START and fr["_best"]["metric"] == 1.0

    # a gate in which candidate_1_1 passed at look 2 (tasks 0-3 complete, task 4 half done, the rest never run)
    gdir = loop.evals_dir("gate-r1")
    gdir.mkdir(parents=True)
    write_jsonl(gdir / "records.jsonl", [rec("candidate_1_1", t, i) for t in TASKS[:4] for i in range(4)]
                + [rec("candidate_1_1", TASKS[4], i) for i in range(2)])
    (loop.harness("candidate_1_1")).mkdir(parents=True)
    state = {"verdict": "pass", "look": 2, "acc": {"d": 0.06, "se": 0.015, "t": 4.0}, "efficacy": 2.54,
             "fraction": 0.5, "reason": "look 2: pass"}
    race = {"looks": [{}, {}, {}, {}], "decisions": {"states": {"candidate_1_1": state,
                                                               "candidate_1_2": {**state, "verdict": "fail"}},
                                                    "winner": "candidate_1_1", "ranking": ["candidate_1_1"]}}
    assert loop.accept(1, race) == "candidate_1_1"
    topups = [c for c in fake.calls if c["run_id"].startswith("topup-")]
    assert sorted((c["trials"], len(c["tasks"])) for c in topups) == [(2, 1), (4, 3)]
    merged = read_jsonl(loop.ref_side("candidate_1_1") / "records.jsonl")
    assert {(r.task, r.index) for r in merged} == {(t, i) for t in TASKS for i in range(4)}
    assert loop.state["reference"] == "candidate_1_1"
    assert json.loads((loop.cands / "candidate_1_2" / "status.json").read_text())["status"] == "rejected"
    lin = json.loads(loop.lineage_path.read_text())
    assert lin["current"] == "candidate_1_1" and lin["previous"] == START and lin["history"][0]["fresh"] is False


def test_accept_fresh_policy_reruns_everything(tmp_path):
    _start(tmp_path)
    fake = FakeEvals()
    loop = Loop(cfg(tmp_path, fresh="looks", fresh_looks=(1, 2, 4)), "http://ep", runner=fake)
    loop.ensure_reference()
    gdir = loop.evals_dir("gate-r1")
    gdir.mkdir(parents=True)
    write_jsonl(gdir / "records.jsonl", [rec("candidate_1_1", t, i) for t in TASKS[:2] for i in range(4)])
    loop.harness("candidate_1_1").mkdir(parents=True)
    state = {"verdict": "pass", "look": 1, "acc": {"d": 0.1, "se": 0.02, "t": 5.0}, "efficacy": 3.75, "fraction": 0.25}
    loop.accept(1, {"looks": [{}] * 4, "decisions": {"states": {"candidate_1_1": state}, "winner": "candidate_1_1"}})
    topups = [c for c in fake.calls if c["run_id"].startswith("topup-")]
    assert [(c["trials"], len(c["tasks"])) for c in topups] == [(4, len(TASKS))]   # fresh: every unit re-run
    assert json.loads(loop.lineage_path.read_text())["history"][0]["fresh"] is True


def test_no_winner_keeps_reference(tmp_path):
    _start(tmp_path)
    loop = Loop(cfg(tmp_path), "http://ep", runner=FakeEvals())
    loop.ensure_reference()
    race = {"decisions": {"states": {"candidate_1_1": {"verdict": "fail", "look": 1}}, "winner": None}}
    assert loop.accept(1, race) is None and loop.state["reference"] == START


def test_propose_validity_and_eval_prior_moved_out(tmp_path):
    _start(tmp_path)
    loop = Loop(cfg(tmp_path, proposals=2, propose_cmd=["true"]), "http://ep", runner=FakeEvals())
    loop.ensure_reference()

    class P:
        def __init__(self, cmd, env, **kw):
            tag = env["MHO_TAG"]
            h = loop.harness(tag)
            import shutil
            shutil.copytree(loop.harness(START), h)
            (h / "eval_prior").mkdir()
            (h / "eval_prior" / "x.json").write_text("{}")
            if tag.endswith("_1"):
                (h / "src" / "fix.py").write_text("# a change\n")
            assert env["MHO_PROPOSE_SIBLING"] in ("1/2", "2/2") and env["MICRO_SCAFFOLD_BASE"].endswith("harness")

        def wait(self, timeout=None):
            return 0

    loop.popen = P
    valid, invalid = loop.propose(1)
    assert valid == ["candidate_1_1"] and invalid == ["candidate_1_2"]          # an unchanged copy is not a proposal
    assert not (loop.harness("candidate_1_1") / "eval_prior").exists()
    assert (loop.cands / "candidate_1_1" / "eval_prior" / "x.json").exists()


def test_proposer_diff_tolerates_non_utf8(tmp_path):
    """mho.optimizer.agent._write_diff must not crash on non-UTF-8 bytes (staged trial output in the workspace)."""
    import importlib
    import types
    sys.modules.setdefault("harness", types.ModuleType("harness"))
    sys.modules["harness"].scaffold = types.SimpleNamespace(DEFAULT_BASE=tmp_path, _IGNORE=None)
    agent = importlib.import_module("mho.optimizer.agent")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "x.txt").write_bytes(b"same\n")
    (b / "x.txt").write_bytes(b"changed \x95 byte\n")
    out = tmp_path / "d.patch"
    agent._write_diff(a, b, out)
    assert "changed" in out.read_text()


# ----------------------------------------------------------------------------------------------- overlap
class Recorder:
    """Fake proposer launcher + evals runner that log one shared event list (to check what ran when)."""

    def __init__(self, loop):
        self.loop, self.events, self.evals = loop, [], FakeEvals()

    def run(self, cmd, **kw):
        if "harnessforge.evals" in cmd and "run" in cmd:
            self.events.append(("evals", json.loads(Path(cmd[cmd.index("run") + 1]).read_text())["run_id"]))
        return self.evals(cmd, **kw)

    def popen(self, cmd, env, **kw):
        import shutil
        loop, tag = self.loop, env["MHO_TAG"]
        best = json.loads((loop.cands / "frontier.json").read_text())["_best"]["candidate"]
        self.events.append(("propose", tag, best))
        h = loop.harness(tag)
        if h.exists():
            shutil.rmtree(h)
        shutil.copytree(loop.harness(best), h)
        (h / "src" / f"{tag}.py").write_text("# change\n")
        loop_ = self

        class P:
            def wait(self, timeout=None):
                loop_.events.append(("propose_done", tag))
                return 0
        return P()


def _race(r, winner=None):
    st = {f"candidate_{r}_{k}": {"verdict": "fail", "look": 1, "acc": {"d": -0.01, "se": 0.01, "t": -1.0, "B": 0.5}}
          for k in (1, 2)}
    if winner:
        st[winner] = {"verdict": "pass", "look": 2, "acc": {"d": 0.05, "se": 0.01, "t": 5.0, "B": 0.62},
                      "efficacy": 2.6, "fraction": 0.5}
    return {"looks": [{}] * 4, "decisions": {"states": st, "winner": winner, "done": True}}


def _overlap_loop(tmp_path, rounds, winners):
    _start(tmp_path)
    loop = Loop(cfg(tmp_path, overlap=True, rounds=rounds, proposals=2, propose_cmd=["x"]), "http://ep")
    rec_ = Recorder(loop)
    loop.runner, loop.popen = rec_.run, rec_.popen

    def gate(r, valid):
        rec_.events.append(("gate", r))
        w = winners.get(r)
        if w:
            d = loop.evals_dir(f"gate-r{r}")
            d.mkdir(parents=True, exist_ok=True)
            write_jsonl(d / "records.jsonl", [rec(w, t, i) for t in TASKS[:4] for i in range(4)])
        return _race(r, w)
    loop.gate = gate
    return loop, rec_


def test_overlap_no_accept_uses_proposals_started_during_the_gate(tmp_path):
    loop, r = _overlap_loop(tmp_path, rounds=2, winners={})
    loop.drive()
    ev = r.events
    props = [e for e in ev if e[0] == "propose"]
    assert [e[1] for e in props] == ["candidate_1_1", "candidate_1_2", "candidate_2_1", "candidate_2_2"]
    assert all(e[2] == START for e in props)
    # round 2's proposers were launched before round 1's gate ran, and never relaunched
    assert ev.index(("propose", "candidate_2_1", START)) < ev.index(("gate", 1))
    assert loop.state["rounds"]["2"]["base"] == START and loop.state["rounds"]["2"]["proposals"] == [
        "candidate_2_1", "candidate_2_2"]
    assert not (loop.cands / "_superseded").exists()


def test_overlap_accept_supersedes_and_reproposes_on_winner_during_topup(tmp_path):
    loop, r = _overlap_loop(tmp_path, rounds=2, winners={1: "candidate_1_1"})
    loop.drive()
    ev = r.events
    props2 = [e for e in ev if e[0] == "propose" and e[1].startswith("candidate_2_")]
    assert [e[2] for e in props2] == [START, START, "candidate_1_1", "candidate_1_1"]   # speculative, then redone
    first_topup = next(i for i, e in enumerate(ev) if e[0] == "evals" and e[1].startswith("topup-r1"))
    evid = ev.index(("evals", "evidence-r2-candidate_1_1"))
    relaunch = [i for i, e in enumerate(ev) if e == ("propose", "candidate_2_1", "candidate_1_1")][0]
    assert evid < relaunch < first_topup            # winner's evidence, then proposers, THEN the top-up
    sup = loop.state["rounds"]["2"]["superseded"]
    assert sup[0]["base"] == START and sup[0]["tags"] == ["candidate_2_1", "candidate_2_2"]
    assert all((Path(sup[0]["dir"]) / t / "harness").is_dir() for t in sup[0]["tags"])   # moved aside, not deleted
    assert loop.state["rounds"]["2"]["base"] == "candidate_1_1"
    fr = json.loads((loop.cands / "frontier.json").read_text())
    assert fr["_best"]["candidate"] == "candidate_1_1" and "_provisional" not in fr   # final after the top-up


def test_restart_supersedes_proposals_built_on_a_stale_reference(tmp_path):
    loop, r = _overlap_loop(tmp_path, rounds=1, winners={})
    loop.ensure_reference()
    # a previous job finished round 1's proposals on START, then the reference moved on (accepted elsewhere)
    loop.state["rounds"]["1"] = {"base": START, "proposals": ["candidate_1_1"], "invalid": []}
    (loop.cands / "candidate_1_1").mkdir(parents=True)
    import shutil
    shutil.copytree(loop.harness(START), loop.harness("other"))
    write_static_side(loop.ref_side("other"), "other", [rec("other", t, i) for t in TASKS for i in range(4)], TASKS, 4)
    loop.state["reference"] = "other"
    loop.write_frontier()
    loop.drive()
    assert loop.state["rounds"]["1"]["base"] == "other"
    assert loop.state["rounds"]["1"]["superseded"][0]["base"] == START


def test_no_overlap_by_default(tmp_path):
    _start(tmp_path)
    loop = Loop(cfg(tmp_path, rounds=2, proposals=2, propose_cmd=["x"]), "http://ep")
    r = Recorder(loop)
    loop.runner, loop.popen = r.run, r.popen
    loop.gate = lambda rr, v: (r.events.append(("gate", rr)), _race(rr))[1]
    loop.drive()
    assert r.events.index(("gate", 1)) < r.events.index(("propose", "candidate_2_1", START))


# ----------------------------------------------------------------------------------------------- free parent choice
def test_parent_selection_config():
    from mho.hfloop import parent_eligible
    c = cfg(Path("/x"), parent_selection="free")
    assert c.evidence_scope == "gated" and cfg(Path("/x")).evidence_scope == "reference"
    with pytest.raises(ValueError):
        cfg(Path("/x"), parent_selection="tournament")
    worse = {"candidate": "c", "status": "rejected", "gate": {"t": -2.0}}
    flat = {"candidate": "c", "status": "rejected", "gate": {"t": -1.0}}
    assert parent_eligible(worse, "all") and not parent_eligible(worse, "not_worse")
    assert parent_eligible(flat, "not_worse")
    assert parent_eligible({**worse, "status": "accepted"}, "not_worse")


class FreeRecorder(Recorder):
    """A proposer that picks the parent named in `choices[tag]` (else the reference) and writes parent.json."""

    def __init__(self, loop, choices):
        super().__init__(loop)
        self.choices = choices

    def popen(self, cmd, env, **kw):
        import shutil
        loop, tag = self.loop, env["MHO_TAG"]
        assert env["MHO_PARENT_MODE"] == "free"
        menu = json.loads((loop.cands / "parents.json").read_text())
        best = json.loads((loop.cands / "frontier.json").read_text())["_best"]["candidate"]
        par = self.choices.get(tag, best)
        assert par in [r["candidate"] for r in menu["candidates"] if r["eligible"]]
        self.events.append(("propose", tag, par))
        h = loop.harness(tag)
        if h.exists():
            shutil.rmtree(h)
        shutil.copytree(loop.harness(par), h)
        (h / "src" / f"{tag}.py").write_text("# change\n")
        (loop.cands / tag / "parent.json").write_text(json.dumps({"parent": par, "reason": "test"}))
        rec_ = self

        class P:
            def wait(self, timeout=None):
                rec_.events.append(("propose_done", tag))
                return 0
        return P()


def _free_loop(tmp_path, rounds, winners, choices, **kw):
    _start(tmp_path)
    loop = Loop(cfg(tmp_path, overlap=True, rounds=rounds, proposals=2, propose_cmd=["x"],
                    parent_selection="free", **kw), "http://ep")
    rec_ = FreeRecorder(loop, choices)
    loop.runner, loop.popen = rec_.run, rec_.popen

    def gate(r, valid):
        rec_.events.append(("gate", r))
        w = winners.get(r)
        d = loop.evals_dir(f"gate-r{r}")
        d.mkdir(parents=True, exist_ok=True)
        if w:
            write_jsonl(d / "records.jsonl", [rec(w, t, i) for t in TASKS[:4] for i in range(4)])
        race = _race(r, w)
        race["decisions"]["states"][f"candidate_{r}_2"]["acc"].update(t=-3.0, d=-0.03, n=4)
        rdir = loop.run / "rounds" / str(r)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "race.json").write_text(json.dumps(race))
        return race
    loop.gate = gate
    return loop, rec_


def test_free_parent_builds_on_a_rejected_candidate_and_races_the_reference(tmp_path):
    # overlap: round 3's proposers start during round 2's gate, so round 2's candidates are not on their menu yet
    loop, r = _free_loop(tmp_path, rounds=3, winners={2: "candidate_2_1"},
                         choices={"candidate_3_1": "candidate_1_2", "candidate_3_2": "candidate_1_1"})
    loop.drive()
    ev = r.events
    # every gated candidate got its train-sample evidence (traces for the parent menu)
    for t in ("candidate_1_1", "candidate_1_2", "candidate_2_1", "candidate_2_2"):
        assert any(e == ("evals", f"evidence-r{t[10]}-{t}") for e in ev), t
    # an accept does not supersede the speculative next-round proposals in free mode
    assert not (loop.cands / "_superseded").exists()
    rs3 = loop.state["rounds"]["3"]
    assert rs3["parents"] == {"candidate_3_1": "candidate_1_2", "candidate_3_2": "candidate_1_1"}
    assert rs3["proposals"] == ["candidate_3_1", "candidate_3_2"]                 # valid vs THEIR parents
    assert rs3["reference_before"] == "candidate_2_1"                            # raced against the reference
    assert json.loads((loop.cands / "candidate_3_1" / "status.json").read_text())["parent"] == "candidate_1_2"
    summ = {s["round"]: s for s in json.loads((loop.cands / "summary.json").read_text())}
    assert summ[3]["candidates"]["candidate_3_1"]["parent"] == "candidate_1_2"
    menu = {row["candidate"]: row for row in json.loads((loop.cands / "parents.json").read_text())["candidates"]}
    assert set(menu) == {START} | {f"candidate_{i}_{k}" for i in (1, 2, 3) for k in (1, 2)}
    c12 = menu["candidate_1_2"]
    assert c12["status"] == "rejected" and c12["raced_against"] == START and c12["gate"]["t"] == -3.0
    assert c12["val_est"] == pytest.approx(100.0 - 3.0) and c12["evidence"]["traces"] is None   # fake evals: no export
    assert c12["evidence"]["trials"] > 0 and c12["eligible"]                      # pool "all"
    assert menu["candidate_2_1"]["status"] == "accepted" and menu["candidate_2_1"]["val"] == 100.0
    assert menu["candidate_3_1"]["parent"] == "candidate_1_2" and menu["candidate_3_1"]["raced_against"] == "candidate_2_1"


def test_free_parent_not_worse_pool_hides_significantly_worse(tmp_path):
    loop, r = _free_loop(tmp_path, rounds=2, winners={}, choices={}, parent_pool="not_worse")
    loop.drive()
    menu = {row["candidate"]: row for row in json.loads((loop.cands / "parents.json").read_text())["candidates"]}
    assert not menu["candidate_1_2"]["eligible"] and menu["candidate_1_1"]["eligible"]


def test_free_parent_falls_back_to_the_reference_without_a_choice(tmp_path):
    loop, _ = _free_loop(tmp_path, rounds=1, winners={}, choices={})
    loop.drive()
    assert loop.state["rounds"]["1"]["parents"] == {"candidate_1_1": START, "candidate_1_2": START}


def _agent(tmp_path):
    import importlib
    import types
    sys.modules.setdefault("harness", types.ModuleType("harness"))
    sys.modules["harness"].scaffold = types.SimpleNamespace(DEFAULT_BASE=tmp_path, _IGNORE=None)
    return importlib.import_module("mho.optimizer.agent")


def _cand(root, tag, body="x = 1\n"):
    h = root / tag / "harness"
    (h / "src").mkdir(parents=True)
    (h / "pyproject.toml").write_text("[project]\nname='x'\n")
    (h / "src" / "a.py").write_text(body)
    return h


def test_agent_free_session_two_steps(tmp_path, monkeypatch):
    agent = _agent(tmp_path)
    root = tmp_path / "candidates"
    for t, b in ((START, "x = 0\n"), ("candidate_1_1", "x = 11\n"), ("candidate_1_2", "x = 12\n")):
        _cand(root, t, b)
    (root / "parents.json").write_text(json.dumps({"candidates": [
        {"candidate": START, "eligible": True}, {"candidate": "candidate_1_1", "eligible": True},
        {"candidate": "candidate_1_2", "eligible": False}]}))
    monkeypatch.setenv("MHO_PARENT_MODE", "free")
    tags = ["candidate_2_1", "candidate_2_2", "candidate_2_3"]
    paths = {t: {"parent": root / START / "harness", "best": START} for t in tags}
    seen = {}

    def fake_run(ws, msg, skill, then=None, **kw):
        seen["step1"] = msg
        assert not (root / "candidate_2_1" / "harness").exists()        # nothing materialized before the choice
        (root / "candidate_2_1" / "parent.json").write_text(json.dumps({"parent": "candidate_1_1", "reason": "r"}))
        (root / "candidate_2_2" / "parent.json").write_text(json.dumps({"parent": "candidate_1_2"}))   # not eligible
        _cand(root, "candidate_2_3", "x = 'step1'\n")                    # edited too early: moved aside
        seen["step2"] = then()

    monkeypatch.setattr(agent, "_run_openhands", fake_run)
    assert agent._free_session(root, tags, paths, "INSTR", tmp_path)
    assert "Step 1 of 2: choose your parent" in seen["step1"] and "`candidate_0`" in seen["step1"]
    assert (root / "candidate_2_1" / "harness" / "src" / "a.py").read_text() == "x = 11\n"
    assert paths["candidate_2_1"]["parent"] == root / "candidate_1_1" / "harness"
    fb = json.loads((root / "candidate_2_2" / "parent.json").read_text())
    assert fb["parent"] == START and fb["requested"] == "candidate_1_2" and "fallback" in fb
    assert (root / "candidate_2_3" / "harness.step1" / "src" / "a.py").read_text() == "x = 'step1'\n"
    assert (root / "candidate_2_3" / "harness" / "src" / "a.py").read_text() == "x = 0\n"
    assert "copy of `candidate_1_1`" in seen["step2"] and "fallback" in seen["step2"]


def test_agent_free_session_single_parent_is_plain(tmp_path, monkeypatch):
    agent = _agent(tmp_path)
    root = tmp_path / "candidates"
    _cand(root, START)
    (root / "parents.json").write_text(json.dumps({"candidates": [{"candidate": START, "eligible": True}]}))
    monkeypatch.setenv("MHO_PARENT_MODE", "free")
    assert not agent._free_session(root, ["candidate_1_1"], {"candidate_1_1": {"best": START}}, "I", tmp_path)


def test_instructions_render_per_parent_mode(tmp_path):
    agent = _agent(tmp_path)
    md = Path(agent.__file__).parent / "propose-harness" / "instructions.md"
    raw = md.read_text()
    original = subprocess.run(["git", "show", "origin/platoon-port:src/mho/optimizer/propose-harness/instructions.md"],
                              cwd=ROOT, capture_output=True, text=True)
    best, free = agent.render_instructions(raw, "best"), agent.render_instructions(raw, "free")
    if original.returncode == 0:
        assert best == original.stdout                      # best mode: exactly the text the loops used before
    assert "<!--" not in best and "<!--" not in free
    assert "You build ON the frontier-best harness" in best and "parents.json" not in best
    assert "frontier-best harness" not in free and "## The parent menu" in free and "NOVELTY slot" not in free
    nov = agent.render_instructions(raw, "novelty")
    assert "NOVELTY slot" in nov and "## The parent menu" in nov and "You choose which harness" not in nov
    assert "frontier-best harness" not in nov and "<!--" not in nov
    assert "Build on ACCEPTED winners" not in free and "(your parent)" not in free
    assert agent._build_instructions(md, "", "free") == free
    with pytest.raises(ValueError):
        agent.render_instructions(raw, "tournament")
    model_md = Path(agent.__file__).parent / "propose-model" / "instructions.md"
    assert agent.render_instructions(model_md.read_text(), "free") == model_md.read_text()   # no blocks: unchanged


def test_invalid_proposals_record_why(tmp_path):
    import shutil
    _start(tmp_path)
    loop = Loop(cfg(tmp_path, proposals=4, propose_cmd=["true"], propose_timeout_s=60), "http://ep",
                runner=FakeEvals())
    loop.ensure_reference()
    outcome = {"candidate_1_1": 0, "candidate_1_2": "timeout", "candidate_1_3": 0, "candidate_1_4": 1}

    class P:
        def __init__(self, cmd, env, **kw):
            self.tag = tag = env["MHO_TAG"]
            h = loop.harness(tag)
            shutil.copytree(loop.harness(START), h)
            if tag != "candidate_1_3":
                (h / "src" / "fix.py").write_text("# a change\n")       # 1_2 / 1_4 change code but do not finish
            (h / "CANDIDATE.md").write_text("idea\n")                   # 1_3: rationale only
            if tag == "candidate_1_4":
                (loop.cands / tag / "propose.json").write_text(json.dumps({"ok": False, "reason": "x.py does not parse"}))

        def wait(self, timeout=None):
            if outcome[self.tag] == "timeout":
                raise subprocess.TimeoutExpired("x", timeout)
            return outcome[self.tag]

        def kill(self):
            pass

    loop.popen = P
    valid, invalid = loop.propose(1)
    assert valid == ["candidate_1_1"]
    why = loop.state["rounds"]["1"]["invalid_reasons"]
    assert why["candidate_1_2"].startswith("proposer timed out after 60s")
    assert why["candidate_1_3"] == f"no code change from its parent {START}"
    assert why["candidate_1_4"] == "proposer exited 1: x.py does not parse"
    st = json.loads((loop.cands / "candidate_1_2" / "status.json").read_text())
    assert st["status"] == "invalid" and st["reason"] == why["candidate_1_2"]
    loop.state["rounds"]["1"]["invalid"] = invalid
    loop.write_summary(1, None, None)
    row = json.loads((loop.cands / "summary.json").read_text())[0]["candidates"]["candidate_1_3"]
    assert row == {"verdict": "invalid", "reason": why["candidate_1_3"], "parent": START}


def test_passed_pool_keeps_passers_that_lost_the_reference_slot(tmp_path):
    from mho.hfloop import parent_eligible
    assert parent_eligible({"candidate": "c", "status": "passed", "gate": {"t": 3.0}}, "passed")
    assert not parent_eligible({"candidate": "c", "status": "rejected", "gate": {"t": 1.9}}, "passed")
    assert parent_eligible({"candidate": START, "status": "accepted"}, "passed")
    _start(tmp_path)
    loop = Loop(cfg(tmp_path), "http://ep", runner=FakeEvals())
    loop.ensure_reference()
    d = loop.evals_dir("gate-r1")
    d.mkdir(parents=True)
    write_jsonl(d / "records.jsonl", [rec(c, t, i) for c in ("c1", "c2") for t in TASKS for i in range(4)])
    for c in ("c1", "c2", "c3"):
        (loop.cands / c).mkdir(parents=True)
    race = {"looks": [{}], "decisions": {"winner": "c1", "states": {
        "c1": {"verdict": "pass", "look": 1, "acc": {"d": 0.06, "se": 0.01, "t": 6.0}, "efficacy": 2.5, "fraction": 1.0},
        "c2": {"verdict": "pass", "look": 1, "acc": {"d": 0.04, "se": 0.01, "t": 4.0}},
        "c3": {"verdict": "fail", "look": 1, "acc": {"d": 0.0, "se": 0.01, "t": 0.0}}}}}
    loop.accept(1, race)
    assert [json.loads((loop.cands / c / "status.json").read_text())["status"] for c in ("c1", "c2", "c3")] == [
        "accepted", "passed", "rejected"]


def test_free_loop_with_probe_writes_novelty(tmp_path):
    loop, r = _free_loop(tmp_path, rounds=2, winners={}, choices={}, probe_tasks=10, evidence_trials=2)
    loop.drive()
    probe = loop.probe_set()
    ev = [e[1] for e in r.events if e[0] == "evals" and e[1].startswith("evidence-")]
    assert ev and all(json.loads((loop.run / "evals" / f"{rid}.request.json").read_text())["tasks"] == probe
                      for rid in ev)                                      # every evidence run = the same probe
    menu = json.loads((loop.cands / "parents.json").read_text())["candidates"]
    assert all("novelty" in row and "pareto_rank" in row for row in menu)
    nov = json.loads((loop.cands / "novelty.json").read_text())
    assert nov["probe_tasks"] == 10 and set(nov["candidates"]) == {row["candidate"] for row in menu}

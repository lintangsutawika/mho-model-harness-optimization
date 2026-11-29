"""mho.novelty (behavior descriptors A/B, kNN novelty, noise floor) and its hfloop / proposer plumbing."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packages" / "harnessforge" / "src"))

from mho import novelty as nv  # noqa: E402
from mho.hfloop import START, Config, Loop  # noqa: E402

TASKS = [f"p{i:03d}" for i in range(120)]


def trials(pass_prob, seed, n_trials=2, **kw):
    rng = random.Random(seed)
    return [nv.Trial(t, i, float(rng.random() < pass_prob(t)), **kw) for t in TASKS for i in range(n_trials)]


def test_classify_and_end():
    c = nv.classify_command
    assert c("cd /app && pytest -q") == "test" and c("bash tests/test.sh") == "test"
    assert c("grep -r touch .") == "inspect" and c("cat > f.py << EOF\nx\nEOF") == "edit"
    assert c("pip install numpy") == "install" and c("python run.py") == "run" and c("cd x") == "other"
    assert nv.end_class("Submitted") == "submitted" and nv.end_class("AgentTimeout") == "timeout"
    assert nv.end_class("RepeatedFormatError") == "format_error"
    assert nv.end_class(None, "ContextWindowExceededError") == "context_overflow"


def test_novel_harness_ranks_first_and_floor_is_subtracted():
    base = lambda t: 0.9 if int(t[1:]) % 4 else 0.5            # noqa: E731  contested every 4th task
    flip = lambda t: (0.1 if int(t[1:]) % 8 == 0 else 0.95) if int(t[1:]) % 4 == 0 else 0.9  # noqa: E731
    outcomes = {"h0": trials(base, 0), "h1": trials(base, 1), "h2": trials(base, 2), "hx": trials(flip, 3)}
    val = {"h0": 90.0, "h1": 90.5, "h2": 89.5, "hx": 91.0}
    out = nv.compute(outcomes, {}, val, k=3, min_trials=50, min_common=20)
    assert max(out, key=lambda h: out[h]["novelty_A_excess"]) == "hx"
    for h in out:
        assert out[h]["novelty_A_excess"] == pytest.approx(out[h]["novelty_A"] - out[h]["floor_A"], abs=1e-3)
    assert out["hx"]["local_quality"] == 1.0 and set(out["hx"]["nearest"]) == {"h0", "h1", "h2"}
    assert out["hx"]["unique_wins"] and all(int(t[1:]) % 8 == 4 for t in out["hx"]["unique_wins"])
    assert out["h0"]["novelty_B"] is None                        # no trajectories: B is null, A still computed


def test_small_archive_or_few_trials_is_null():
    out = nv.compute({"a": trials(lambda t: 0.5, 0), "b": trials(lambda t: 0.5, 1)}, {}, {}, min_trials=10)
    assert all(r["novelty_A"] is None for r in out.values())
    out = nv.compute({h: trials(lambda t: 0.5, i, n_trials=1)[:30] for i, h in enumerate("abc")}, {}, {},
                     min_trials=100)
    assert all(r["novelty_A"] is None for r in out.values())


def _trial_dir(root, task, i, reward, cmds, status="Submitted", out_tok=500):
    d = root / f"{task}__r{i}"
    (d / "agent").mkdir(parents=True)
    (d / "harnessforge.json").write_text(json.dumps({"candidate": "eval_after", "task": task, "index": i,
                                                     "finished": True, "reward": reward, "output_tokens": out_tok,
                                                     "wall_seconds": 60.0}))
    msgs = [{"role": "user", "content": "do it"}]
    msgs += [{"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "bash", "arguments": json.dumps({"command": c})}}]} for c in cmds]
    msgs += [{"role": "exit", "content": "", "extra": {"exit_status": status}}]
    (d / "agent" / "mini-swe-agent.trajectory.json").write_text(json.dumps({"messages": msgs}))
    return d


def test_load_trials_and_behavior_descriptor(tmp_path):
    dirs = [_trial_dir(tmp_path, "p000", 0, 1.0, ["ls", "sed -i s/a/b/ x.py", "pytest -q"]),
            _trial_dir(tmp_path, "p000", 1, 0.0, ["ls"], status="AgentTimeout"),
            _trial_dir(tmp_path, "zzz", 0, 1.0, ["ls"])]
    ts = nv.load_trials(dirs, set(TASKS))
    assert [(t.task, t.index, t.turns, t.end) for t in ts] == [("p000", 0, 3, "submitted"), ("p000", 1, 1, "timeout")]
    f = nv.features(ts)
    assert f["end_timeout"] == 0.5 and f["cmd_inspect"] == 0.5 and f["test_before_submit"] == 1.0


def test_behavior_novelty_and_differs_on():
    base = lambda t: 0.6                                          # noqa: E731
    outcomes = {h: trials(base, i) for i, h in enumerate(["h0", "h1", "h2", "hv"])}
    beh = {h: [nv.Trial(t.task, t.index, t.reward, turns=10, output_tokens=400, wall=50.0, end="submitted",
                        commands=["ls", "pytest"]) for t in outcomes[h]] for h in ["h0", "h1", "h2"]}
    beh = {h: [nv.Trial(**{**vars(t), "turns": 10 + (j % 3)}) for j, t in enumerate(v)] for h, v in beh.items()}
    beh["hv"] = [nv.Trial(t.task, t.index, t.reward, turns=40, output_tokens=1600, wall=200.0,
                          end="timeout" if t.index else "submitted", commands=["ls"] * 5) for t in outcomes["hv"]]
    out = nv.compute(outcomes, beh, {}, k=3, min_trials=50, min_common=20)
    assert max(out, key=lambda h: out[h]["novelty_B"] or 0) == "hv"
    assert any(s.startswith("turns +") for s in out["hv"]["differs_on"])


def test_pareto_ranks():
    r = nv.pareto_ranks({"a": (1.0, 0.1), "b": (0.5, 0.5), "c": (0.4, 0.4), "d": (None, 1.0)})
    assert r == {"a": 1, "b": 1, "c": 2, "d": None}


# ----------------------------------------------------------------------------------------------- hfloop plumbing
def cfg(tmp, **kw):
    base = dict(run_dir=tmp / "run", start_harness=tmp / "start", dataset="/d", val_tasks=["v1", "v2"],
                screen_tasks=[f"s{i}" for i in range(50)], proposals=3)
    base.update(kw)
    return Config(**base)


def test_probe_is_fixed_and_config_checks(tmp_path):
    with pytest.raises(ValueError):
        cfg(tmp_path, novelty_slot=1, parent_selection="free")          # no probe
    with pytest.raises(ValueError):
        cfg(tmp_path, passer_choice="novel")
    loop = Loop(cfg(tmp_path, probe_tasks=10, probe_fresh=3, parent_selection="free"), "http://ep")
    s1, s2 = loop.evidence_sample(1), loop.evidence_sample(2)
    assert s1[:10] == s2[:10] == loop.probe_set() and len(s1) == 13 and s1[10:] != s2[10:]
    assert not set(s1[10:]) & set(loop.probe_set())
    assert Loop(cfg(tmp_path), "http://ep").probe_set() == []


def _menu(loop, rows):
    loop.cands.mkdir(parents=True, exist_ok=True)
    (loop.cands / "parents.json").write_text(json.dumps({"candidates": rows}))


def test_novelty_parents_pick_most_novel_not_worse(tmp_path):
    loop = Loop(cfg(tmp_path, probe_tasks=10, parent_selection="free", novelty_slot=1), "http://ep")
    _menu(loop, [
        {"candidate": START, "eligible": True, "val_est": 90, "novelty": {"novelty_A_excess": 0.01, "local_quality": 0.5}},
        {"candidate": "c1", "eligible": True, "val_est": 88, "novelty": {"novelty_A_excess": 0.30, "local_quality": 0.0}},
        {"candidate": "c2", "eligible": True, "val_est": 89, "novelty": {"novelty_A_excess": 0.20, "local_quality": 0.6,
                                                                         "unique_wins": ["p1"]}},
        {"candidate": "c3", "eligible": False, "val_est": 91, "novelty": {"novelty_A_excess": 0.50, "local_quality": 1}}])
    got = loop.novelty_parents(2)
    assert [p for p, _ in got] == ["c2", START] and "1 unique wins" in got[0][1]


def test_novelty_slot_launch_and_passer_choice(tmp_path):
    import shutil
    h = tmp_path / "start"
    (h / "src").mkdir(parents=True)
    (h / "pyproject.toml").write_text("[project]\nname='x'\n")
    loop = Loop(cfg(tmp_path, probe_tasks=10, parent_selection="free", novelty_slot=1, passer_choice="novel"),
                "http://ep")
    shutil.copytree(h, loop.harness(START))
    loop.write_parents = lambda: None
    _menu(loop, [{"candidate": START, "eligible": True, "val_est": 90,
                  "novelty": {"novelty_A_excess": 0.1, "local_quality": 0.5}}])
    seen = {}

    class P:
        def __init__(self, cmd, env, **kw):
            seen[env["MHO_TAG"]] = env["MHO_PARENT_MODE"]

    loop.popen = lambda cmd, env, **kw: P(cmd, env)
    loop.start_proposers(1, START)
    assert seen == {"candidate_1_1": "free", "candidate_1_2": "free", "candidate_1_3": "novelty"}
    pj = json.loads((loop.cands / "candidate_1_3" / "parent.json").read_text())
    assert pj["parent"] == START and pj["slot"] == "novelty"
    # passer_choice "novel": the most novel passer becomes the reference, not the max-t one
    _menu(loop, [{"candidate": "a", "novelty": {"novelty_A_excess": 0.05}},
                 {"candidate": "b", "novelty": {"novelty_A_excess": 0.25}}])
    race = {"looks": [{}], "decisions": {"winner": "a", "states": {
        "a": {"verdict": "pass", "look": 1, "acc": {"t": 6.0}}, "b": {"verdict": "pass", "look": 1, "acc": {"t": 4.0}}}}}

    class Stop(Exception):
        pass

    def lineage_stop(*a, **kw):
        raise Stop
    import mho.hfloop as hf
    orig = hf.Lineage.load
    hf.Lineage.load = staticmethod(lineage_stop)
    try:
        with pytest.raises(Stop):
            loop.accept(1, race)
    finally:
        hf.Lineage.load = orig
    pc = loop.state["rounds"]["1"]["passer_choice"]
    assert pc["race_winner"] == "a" and pc["chosen"] == "b"
    assert json.loads((loop.cands / "b" / "status.json").read_text())["status"] == "accepted"
    assert json.loads((loop.cands / "a" / "status.json").read_text())["status"] == "passed"


def test_agent_novelty_mode_builds_on_the_slot_parent(tmp_path, monkeypatch):
    import importlib
    import types
    sys.modules.setdefault("harness", types.ModuleType("harness"))
    sys.modules["harness"].scaffold = types.SimpleNamespace(DEFAULT_BASE=tmp_path, _IGNORE=None)
    agent = importlib.import_module("mho.optimizer.agent")
    run = tmp_path / "run"
    root = run / "candidates"
    for t, body in ((START, "x = 0\n"), ("c2", "x = 2\n")):
        hh = root / t / "harness"
        (hh / "src").mkdir(parents=True)
        (hh / "pyproject.toml").write_text("[project]\nname='x'\n")
        (hh / "src" / "a.py").write_text(body)
    (root / "frontier.json").write_text(json.dumps({"_best": {"candidate": START}}))
    (root / "parents.json").write_text(json.dumps({"candidates": [
        {"candidate": START, "eligible": True},
        {"candidate": "c2", "eligible": True, "val_est": 89.0,
         "novelty": {"novelty_A_excess": 0.2, "unique_wins": ["p7"], "differs_on": ["turns +40%"]}}]}))
    (root / "candidate_2_3").mkdir()
    (root / "candidate_2_3" / "parent.json").write_text(json.dumps({"parent": "c2", "slot": "novelty"}))
    monkeypatch.setenv("MHO_RUN_DIR", str(run))
    monkeypatch.setenv("MHO_TAG", "candidate_2_3")
    monkeypatch.setenv("MHO_PARENT_MODE", "novelty")
    monkeypatch.setenv("MICRO_SCAFFOLD_BASE", str(root / START / "harness"))
    seen = {}

    def fake_run(ws, msg, skill, then=None, **kw):
        seen["msg"] = msg
        (root / "candidate_2_3" / "harness" / "src" / "a.py").write_text("x = 23\n")

    monkeypatch.setattr(agent, "_run_openhands", fake_run)
    assert agent.main() == 0
    assert "NOVELTY slot" in seen["msg"] and "`c2`" in seen["msg"] and "p7" in seen["msg"]
    assert "turns +40%" in seen["msg"] and "You choose which harness" not in seen["msg"]
    patch = (root / "candidate_2_3" / "diff" / "diff_from_parent.patch").read_text()
    assert "-x = 2" in patch and "+x = 23" in patch                     # diffed against the slot parent

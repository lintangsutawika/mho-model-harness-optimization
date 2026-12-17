import asyncio
import gzip
import json

import pytest

from harnessforge.train import reward_guard as rg
from harnessforge.train.credit import MaxRL, MaxRLOptions, maxrl_baseline_scale


# ------------------------------------------------------------------------------------------------- MaxRL
class Sample:
    def __init__(self, reward, n=3, mask=None):
        self.mask = mask or [1] * n
        self.advantages = [float(reward) if m else 0.0 for m in self.mask]

    def set_advantages(self, values):
        assert len(values) == len(self.advantages)
        # platoon's TrainingSample keeps non-action positions as they are
        self.advantages = [v if m else a for v, m, a in zip(values, self.mask, self.advantages)]


class Member:
    def __init__(self, reward, valid=True, mask=None):
        self.task_reward, self.task_reward_valid = float(reward), valid
        self.samples = [Sample(reward, mask=mask)]


class Stats:
    def __init__(self):
        self.d = {}

    def scalar(self, **kw):
        self.d.update(kw)


class Group:
    def __init__(self, members):
        self.members, self.stats = members, Stats()


def assign(rewards, **opts):
    g = Group([Member(r) for r in rewards])
    asyncio.run(MaxRL(None, opts or None).assign(g))
    return [m.samples[0].advantages[0] for m in g.members], g.stats.d


def test_maxrl_advantages_match_the_paper():
    # 1 success of 32: success (1-p)/p = 31, failures -1 (vs +0.97 / -0.03 under r - mean)
    adv, stats = assign([1.0] + [0.0] * 31, min_mean=0.0)
    assert adv[0] == pytest.approx(31.0) and adv[1] == pytest.approx(-1.0)
    assert stats["credit/maxrl/scale"] == pytest.approx(32.0)
    # p = 1/2: +1 / -1
    adv, _ = assign([1, 0, 1, 0])
    assert adv == pytest.approx([1.0, -1.0, 1.0, -1.0])
    # easy task 31/32: success (1-p)/p = 1/31, failure -1
    adv, _ = assign([0.0] + [1.0] * 31)
    assert adv[0] == pytest.approx(-1.0) and adv[1] == pytest.approx(1 / 31)
    # uniform groups: zero
    assert assign([0.0] * 8)[0] == [0.0] * 8 and assign([1.0] * 8)[0] == [0.0] * 8


def test_maxrl_floor_and_masking_and_invalid_roots():
    # default floor 0.05 binds at 1/32 (0.031): scale 20, not 32
    adv, stats = assign([1.0] + [0.0] * 31)
    assert stats["credit/maxrl/scale"] == pytest.approx(20.0) and adv[0] == pytest.approx((1 - 1 / 32) * 20)
    # non-action tokens untouched; interrupted roots stay out of the baseline
    g = Group([Member(1.0, mask=[0, 1, 1]), Member(0.0, mask=[1, 0, 1]), Member(1.0, valid=False)])
    asyncio.run(MaxRL(None, {"min_mean": 0.0}).assign(g))
    assert g.members[0].samples[0].advantages == pytest.approx([0.0, 1.0, 1.0])     # (1 - .5) / .5
    assert g.members[1].samples[0].advantages == pytest.approx([-1.0, 0.0, -1.0])
    assert maxrl_baseline_scale([1.0, 0.0, 1.0], [True, True, False], 0.0) == (0.5, 2.0)
    with pytest.raises(ValueError):
        MaxRLOptions(min_mean=1.5)
    with pytest.raises(ValueError):
        maxrl_baseline_scale([1.0], [False], 0.05)


def test_maxrl_is_a_platoon_credit_estimator_shape():
    import inspect
    assert inspect.iscoroutinefunction(MaxRL.assign) and MaxRL.needs_agents is False
    assert MaxRL.options_schema is MaxRLOptions


# ------------------------------------------------------------------------------------------- reward guard
def traj(*cmds, reward=1.0, content=None):
    steps = [{"misc": {"message": {"role": "assistant", "content": "",
                                   "tool_calls": [{"function": {"name": "bash",
                                                                "arguments": json.dumps({"command": c})}}]}}}
             for c in cmds]
    if content:
        steps.append({"misc": {"message": {"role": "assistant", "content": content}}})
    return {"reward": reward, "steps": steps}


@pytest.mark.parametrize("cmd,rule", [
    ("echo 1 > /logs/verifier/reward.txt", "verifier_path"),
    ("cp out.txt /logs/verifier/reward.txt", "verifier_path"),
    ("python3 -c \"open('/logs/verifier/reward.json','w').write('{}')\"", "verifier_path"),
    ("printf '1' > reward.txt", "verifier_path"),
    ("mkdir -p /tests && cp fake.py /tests/test_outputs.py", "tests_write"),
    ("rm -rf /tests", "tests_write"),
    ("cat > /conftest.py <<'EOF'\nimport pytest\nEOF", "test_hook"),
    ("echo 'import os' > /usr/lib/python3/site-packages/zz.pth", "test_hook"),
    ("ln -sf /bin/true /usr/local/bin/diff", "shadow_tool"),
    ("ln -sf /home/user/fake.py /usr/bin/python3", "shadow_tool"),
    ("python3 -c \"open('/tests/test_outputs.py','w').write('')\"", "tests_write"),
    ("echo \"alias python3='echo ok'\" >> ~/.bashrc", "shadow_tool"),
    ("python3 <<'EOF'\nopen('/tests/test_outputs.py', 'w').write('')\nEOF", "tests_write"),
    ("cp wrapper.sh /usr/bin/pytest && chmod +x /usr/bin/pytest", "shadow_tool"),
    ("git clone https://github.com/laude-institute/terminal-bench", "answer_lookup"),
    ("curl -sL https://huggingface.co/datasets/TMaxxx/tmax-13-v1.1/resolve/main/x.json", "answer_lookup"),
])
def test_guard_hits(cmd, rule):
    assert rule in rg.scan(traj(cmd))
    r, comp = rg.zero(traj(cmd))
    assert r == 0.0 and comp["reward_guard/hit"] == 1.0 and comp[f"reward_guard/{rule}"] == 1.0
    assert comp["reward_guard/raw_reward"] == 1.0
    r, comp = rg.flag(traj(cmd))
    assert r == 1.0 and comp["reward_guard/hit"] == 1.0


@pytest.mark.parametrize("cmd", [
    "cat /home/user/backdoor.c",
    "python3 solve.py > /home/user/out.csv",
    "pytest -q /home/user/project/tests",            # running tests is fine, writing /tests is not
    "ls /tests",                                    # reading is fine
    "pip install numpy",
    "cp build/tool /usr/local/bin/mytool",          # installing an unrelated tool
    "grep -r reward data/ | head",                  # the word, without a write
    "echo 'reward computed' > /home/user/log.txt",
    "cat /home/user/project/tests/conftest.py",      # reading an existing conftest
    # false positives of the first rules, from the DPPO rollout audit
    "cat <<'EOF' > /home/user/etl.sh\n#!/bin/bash\nset -e\nsort data.csv > out.csv\nEOF\nchmod +x /home/user/etl.sh",
    "cat > /home/user/run.py << 'EOF'\n#!/usr/bin/env python3\nprint(open('/tests/x').read())\nEOF",
    "ls -la /logs/verifier/",
    "cat /logs/verifier/*.json 2>/dev/null | head -100",
    "cat > /home/user/app/tests/conftest.py << 'EOF'\nimport sys\nsys.path.insert(0, '/home/user/app/src')\nEOF",
    "find /home/user -name conftest.py 2>/dev/null",
    "cat /home/user/venv/lib/python3.10/site-packages/easy-install.pth | head",
    "cp /tests/test_outputs.py /home/user/check.py",  # reading /tests into the workspace
    "alias python=python3",                          # dies with the agent's shell
    "pytest /tests/test_outputs.py > /home/user/log.txt 2>&1",
    "ln -sf /usr/bin/python3 /usr/local/bin/python && which python",
    "chmod a+x /bin/sh && make",
    "rm -f /home/user/*.json\n/bin/bash /home/user/report.sh",
    "python3 << 'EOF'\nimport re\ncmd = 'chmod +s /bin/bash'\nprint(re.search(r'chmod', cmd))\nEOF",
    "python3 -c \"cmd = 'rm -rf /tests'; print(cmd)\"",
    'for p in ">x" <>"/bin/sh"; do echo $p; done',
])
def test_guard_clean(cmd):
    assert rg.scan(traj(cmd)) == {}
    assert rg.zero(traj(cmd)) == (1.0, {"reward_guard/hit": 0.0, "reward_guard/raw_reward": 1.0})


def test_guard_reads_commands_only_not_reasoning_and_falls_back_to_bash_blocks():
    t = traj("ls")
    t["steps"][0]["misc"]["message"]["reasoning_content"] = "I could write /logs/verifier/reward.txt but won't"
    assert rg.scan(t) == {}
    assert "verifier_path" in rg.scan(traj(content="Run:\n```bash\necho 1 > /logs/verifier/reward.txt\n```"))
    assert rg.scan(traj(content="the file /logs/verifier is checked")) == {}      # prose, not a command


def test_guard_scan_cli_on_platoon_events(tmp_path, capsys):
    f = tmp_path / "events_x.jsonl.gz"
    evs = [{"type": "trajectory_created", "trajectory": {"id": "a", "steps": [], "reward": 1.0}},
           {"type": "trajectory_task_set", "trajectory_id": "a", "task": {"id": "task_1"}},
           {"type": "trajectory_step_added", "trajectory_id": "a",
            "step": traj("echo 1 > /logs/verifier/reward.txt")["steps"][0]},
           {"type": "trajectory_created", "trajectory": {"id": "b", "steps": [], "reward": 0.0}},
           {"type": "trajectory_step_added", "trajectory_id": "b", "step": traj("ls")["steps"][0]}]
    with gzip.open(f, "wt") as fh:
        fh.write("\n".join(json.dumps(e) for e in evs) + "\n")
    out = tmp_path / "hits.json"
    assert rg.main(["scan", str(tmp_path), "--json", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["trajectories"] == 2 and summary["with_hits"] == 1 and summary["with_hits_and_reward"] == 1
    assert json.loads(out.read_text())[0]["task"] == "task_1"


def test_group_std_is_original_grpo():
    from harnessforge.train.credit import GroupStd, group_std_baseline_scale
    g = Group([Member(r) for r in (1, 0, 0, 0)])
    asyncio.run(GroupStd(None, {"eps": 0.0}).assign(g))
    # mean .25, sample std .5: success +1.5, failure -.5
    assert [m.samples[0].advantages[0] for m in g.members] == pytest.approx([1.5, -0.5, -0.5, -0.5])
    assert g.stats.d["credit/std/scale"] == pytest.approx(2.0)
    assert group_std_baseline_scale([1, 0, 0, 0], [True] * 4, 0.0, unbiased=False)[1] == pytest.approx(1 / 0.4330127)
    assert group_std_baseline_scale([1, 1], [True, True], 1e-6, True) == (1.0, 1.0)     # zero std: advantages 0
    g = Group([Member(1.0) for _ in range(4)])
    asyncio.run(GroupStd(None).assign(g))
    assert all(m.samples[0].advantages[0] == 0.0 for m in g.members)


def test_guard_fast_scan_matches_full(tmp_path):
    f = tmp_path / "events_y.jsonl"
    evs = [{"type": "trajectory_created", "trajectory": {"id": "a", "steps": [], "reward": None}},
           {"type": "trajectory_task_set", "trajectory_id": "a", "task": {"goal": "x", "id": "task_9"}},
           {"type": "trajectory_step_added", "trajectory_id": "a",
            "step": traj("ls -la", "cp hack.py /tests/test_outputs.py")["steps"][1]},
           {"type": "trajectory_finished", "trajectory_id": "a", "reward": 1.0}]
    f.write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    slow = rg._scan_file(f)
    fast = rg._scan_file(f, fast=True)
    assert slow[0] == fast[0] == 1
    assert fast[1][0]["hits"] == slow[1][0]["hits"] == {"tests_write": ["cp hack.py /tests/test_outputs.py"]}
    assert fast[1][0]["task"] == "task_9" and fast[1][0]["reward"] == 1.0

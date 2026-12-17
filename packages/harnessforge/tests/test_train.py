import json
from pathlib import Path

import pytest

from harnessforge.train import __main__ as cli
from harnessforge.train.config import OLD_RUN_MAPPING, TrainRun, merge
from harnessforge.train.gateway import (LORA_DEFAULTS, container_argv, gateway_job, lora_config, serve_args,
                                       tinker_port, train_mode, weight_sync)
from harnessforge.train.platoon import (TRAIN_DEFAULTS, environment_entry, materialize, render_harness,
                                        select_tasks, train_config)

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "train"


def make_dataset(root, n=5, dockerfile=True):
    for i in range(n):
        t = root / f"task_{i:03d}"
        (t / "environment").mkdir(parents=True)
        (t / "task.toml").write_text('[agent]\ntimeout_sec = 600.0\n[environment]\n')
        if dockerfile:
            (t / "environment" / "Dockerfile").write_text("FROM ghcr.io/x/img:1\nRUN mkdir -p /workspace\n")
    (root / "seed.jsonl").write_text("")
    return root


def make_candidate(root):
    (root / "src" / "micro_swe").mkdir(parents=True)
    (root / "src" / "micro_swe" / "__main__.py").write_text("def main(argv=None):\n    pass\n")
    return root


@pytest.fixture
def run(tmp_path):
    ds = make_dataset(tmp_path / "ds")
    cand = make_candidate(tmp_path / "cand")
    cfg = json.loads((CONFIGS / "smoke.json").read_text())
    cfg.update(extends=str(CONFIGS / "abci-base.json"), runs_root=str(tmp_path / "runs"),
               harnessforge_src=str(tmp_path / "hfsrc"))
    cfg["data"] = {"dataset": str(ds), "tasks": None, "limit": 3, "seed": 1}
    cfg["harness"] = {"dir": str(cand)}
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(cfg))
    return TrainRun.load(p)


def test_shipped_configs_resolve():
    smoke = TrainRun.load(CONFIGS / "smoke.json")
    naive = TrainRun.load(CONFIGS / "naive.json")
    pr = TrainRun.load(CONFIGS / "pass_rate.json")
    assert smoke.gateway["rollout_nodes"] == 1 and naive.gateway["rollout_nodes"] == 3
    # the comparison run's batch shape = the old run's (8 prompts x 32, lr 1e-6, 200 steps, staleness 4)
    t = naive["train"]
    assert (t["batch_size"], t["workflow_config"]["group_size"], t["max_training_steps"],
            t["max_staleness"], t["task_sampler"]) == (8, 32, 200, 4, "uniform")
    assert t["optimizer"] == {"learning_rate": 1e-6, "beta1": 0.9, "beta2": 0.98, "eps": 1e-8,
                              "weight_decay": 0.1, "grad_clip_norm": 1.0}
    assert t["workflow_config"]["rollout_config"]["inference_params"]["max_completion_tokens"] == 16384
    assert naive["env"]["agent_timeout_multiplier"] == 6.0                # 600 s x 6 = old 3600 s
    assert pr["train"]["task_sampler"] == "pass_rate" and pr["train"]["batch_size"] == 8
    assert pr.run_id != naive.run_id and naive.driver["where"] == "gateway"
    assert all(r.run_id.startswith("platoon-") for r in (smoke, naive, pr))
    assert str(naive.dir).startswith("/groups/")                          # never /home
    assert "_comment" not in naive.raw
    assert len(OLD_RUN_MAPPING) > 20 and all(len(r) == 4 for r in OLD_RUN_MAPPING)


def test_one_node_gateway():
    from harnessforge.train.gateway import gateway_job
    run = TrainRun.load(CONFIGS / "lora_gw_maxrl.json")
    a = serve_args(run, port=1, local_ckpt="/x")
    assert a[a.index("--actor-num-gpus-per-node") + 1] == "4" and a[a.index("--rollout-num-gpus") + 1] == "4"
    assert gateway_job(run).nodes == 1
    two = TrainRun.from_dict({**run.raw, "gateway": {**run.gateway, "trainer_gpus": 8, "rollout_nodes": 1}})
    b = serve_args(two, port=1, local_ckpt="/x")
    assert b[b.index("--actor-num-gpus-per-node") + 1] == "8" and b[b.index("--rollout-num-gpus") + 1] == "8"
    for bad in ({"trainer_gpus": 8, "rollout_nodes": 0}, {"trainer_gpus": 3}):
        with pytest.raises(ValueError):
            serve_args(TrainRun.from_dict({**run.raw, "gateway": {**run.gateway, **bad}}), port=1, local_ckpt="/x")


def test_merge():
    assert merge({"a": {"b": 1, "c": 2}, "l": [1]}, {"a": {"c": 3}, "l": [2]}) == {"a": {"b": 1, "c": 3}, "l": [2]}


def test_serve_args_disk_delta_and_topology():
    naive = TrainRun.load(CONFIGS / "naive.json")
    a = serve_args(naive, port=21234, local_ckpt="/local/x/hf-local")
    def val(flag):
        return a[a.index(flag) + 1]
    assert val("--tinker-train-mode") == "full" and val("--tinker-server-port") == "21234"
    assert val("--rollout-num-gpus") == "24" and val("--actor-num-gpus-per-node") == "8"
    assert val("--update-weight-transfer-mode") == "disk-delta"
    assert val("--update-weight-disk-dir").endswith("/weights/delta")
    assert val("--update-weight-local-checkpoint-dir") == "/local/x/hf-local"
    assert val("--rollout-temperature") == "1.0" and val("--context-parallel-size") == "1"
    assert val("--sglang-context-length") == "65536"
    assert val("--tinker-max-tokens-per-datum") == "65536"
    # miles-tinker full mode refuses these
    for bad in ("--use-precision-aware-optimizer", "--offload-train", "--calculate-per-token-loss",
                "--colocate", "--lora-rank"):
        assert bad not in a
    naive.raw["gateway"]["weight_sync"] = "broadcast"
    assert "--update-weight-transfer-mode" not in serve_args(naive, port=1, local_ckpt="/l")
    naive.raw["gateway"]["weight_sync"] = "nccl?"
    with pytest.raises(ValueError):
        serve_args(naive, port=1, local_ckpt="/l")


def test_serve_args_lora_mode():
    naive = TrainRun.load(CONFIGS / "naive.json")
    full = serve_args(naive, port=21234, local_ckpt="/local/x/hf-local")
    assert train_mode(naive) == "full" and weight_sync(naive) == "disk-delta"
    naive.raw["gateway"].pop("weight_sync", None)
    naive.raw["gateway"].pop("tp", None)
    naive.raw["gateway"]["train_mode"] = "lora"
    naive.raw["gateway"]["lora"] = {"slots": 4, "targets": "linear_qkv,linear_proj,in_proj"}
    a = serve_args(naive, port=21234, local_ckpt="/local/x/hf-local")
    def val(flag):
        return a[a.index(flag) + 1]
    assert val("--tinker-train-mode") == "lora" and weight_sync(naive) == "broadcast"
    assert val("--multi-lora-n-adapters") == "4" and val("--lora-rank") == str(LORA_DEFAULTS["rank"])
    assert val("--lora-alpha") == "32" and val("--target-modules") == "linear_qkv,linear_proj,in_proj"
    # TP1 by default (miles warns that TP>1 double-counts adapter grads over multi-call windows), no disk-delta
    assert val("--tensor-model-parallel-size") == "1" and "--sequence-parallel" not in a
    assert "--update-weight-transfer-mode" not in a and "--colocate" not in a
    assert "--calculate-per-token-loss" not in a and "--offload-train" not in a
    assert "--ref-load" not in a and "--ref-load" in full            # LoRA loads the base from --hf-checkpoint
    assert val("--megatron-to-hf-mode") == "bridge" and "--no-gradient-accumulation-fusion" in a
    assert val("--lora-dropout") == "0.0" and val("--sglang-lora-backend") == "triton"
    # everything else matches full mode
    strip = {"--tinker-train-mode", "--tensor-model-parallel-size", "--multi-lora-n-adapters", "--lora-rank",
             "--lora-alpha", "--target-modules", "--update-weight-transfer-mode", "--update-weight-disk-dir",
             "--update-weight-local-checkpoint-dir", "--update-weight-delta-encoding", "--ref-load",
             "--lora-dropout", "--megatron-to-hf-mode", "--sglang-lora-backend"}
    def rest(xs):
        out, skip = [], False
        for x in xs:
            if skip:
                skip = False
                continue
            if x in strip:
                skip = True
                continue
            if x not in ("--sequence-parallel", "--no-gradient-accumulation-fusion"):
                out.append(x)
        return out
    assert rest(a) == rest(full)
    naive.raw["gateway"]["weight_sync"] = "disk-delta"
    with pytest.raises(ValueError, match="broadcast"):
        serve_args(naive, port=1, local_ckpt="/l")
    naive.raw["gateway"]["weight_sync"] = "broadcast"
    naive.raw["gateway"]["sglang"] = {"tokenizer-worker-num": 2}
    with pytest.raises(ValueError, match="tokenizer"):
        serve_args(naive, port=1, local_ckpt="/l")
    naive.raw["gateway"]["sglang"] = {}
    naive.raw["gateway"]["train_mode"] = "qlora"
    with pytest.raises(ValueError):
        serve_args(naive, port=1, local_ckpt="/l")
    naive.raw["gateway"]["train_mode"] = "lora"
    naive.raw["gateway"]["lora"] = {"slots": 0}
    with pytest.raises(ValueError):
        lora_config(naive)


def test_gateway_job_and_container():
    smoke = TrainRun.load(CONFIGS / "smoke.json")
    job = gateway_job(smoke)
    assert job.nodes == 2 and job.options["resource_type"] == "rt_HF" and job.walltime == "2:30:00"
    assert list(job.command[1:4]) == ["-m", "harnessforge.train", "gateway-job"]
    assert tinker_port(smoke, "2991193.pbs1") == 20000 + 2991193 % 20000
    argv = container_argv(smoke, node_local="/local/j", ifname="ib0", master="10.0.0.1")
    assert argv[:3] == ["singularity", "exec", "--nv"] and argv[-1] == smoke.gateway["sif"]
    binds = [argv[i + 1] for i, x in enumerate(argv) if x == "--bind"]
    assert f"{smoke.gateway['miles_src']}:/root/miles" in binds and "/groups" in binds
    envs = dict(argv[i + 1].split("=", 1) for i, x in enumerate(argv) if x == "--env")
    assert envs["NCCL_SOCKET_IFNAME"] == "ib0" and envs["MASTER_ADDR"] == "10.0.0.1"
    assert envs["PYTHONPATH"].startswith("/root/miles:/root/Megatron-LM:")
    assert envs["RAY_AUTH_MODE"] == "token" and "ray_token" in envs["RAY_AUTH_TOKEN_PATH"]


def test_platoon_config(run):
    tasks = select_tasks(run)
    assert len(tasks) == 3 and tasks == select_tasks(run)                  # seeded shuffle
    prep = materialize(run, tasks)
    assert "mkdir -p /workspace" in prep[0] and len(prep) == 1      # smoke: replay, no system deps
    run.raw["env"]["harbor_system_deps"] = True
    assert len(materialize(run, tasks)) == 2                        # + harbor's apt step
    for t in tasks:
        assert 'docker_image = "ghcr.io/x/img:1"' in (run.paths.dataset_dir / t / "task.toml").read_text()
    spec = render_harness(run, prep)
    cfg = train_config(run, tasks, "http://10.0.0.1:21234", spec)
    assert cfg["tinker_base_url"] == "http://10.0.0.1:21234"
    assert cfg["log_path"] == str(run.paths.platoon_dir)
    tr = cfg["train"]
    assert tr["model_name"] == "Qwen/Qwen3.5-4B" and tr["renderer_name"] == TRAIN_DEFAULTS["renderer_name"]
    assert tr["batch_size"] == 2 and tr["workflow_config"]["group_size"] == 4
    rc = tr["workflow_config"]["rollout_config"]
    assert rc["inference_params"] == {"temperature": 1.0, "top_p": 1.0, "max_completion_tokens": 4096}
    assert rc["sampling_precedence"] == "config" and rc["max_steps"] == 30
    assert tr["loss_fn"] == "ppo" and tr["loss_fn_config"]["clip_high_threshold"] == 1.28
    env = cfg["environments"][0]
    sk = env["service_kwargs"]
    assert sk["splits"] == {"train": tasks} and sk["agent_user"] == "ignore"
    assert sk["provider"].endswith("PodSingularityProvider")
    assert sk["provider_options"]["keep_agent_processes"] is True
    assert env["on_harness_exit"] == {"timeout": "grade", "crash": "grade"}
    assert cfg["stats"]["experiment_name"] == run.run_id and cfg["stats"]["wandb"]["mode"] == "disabled"


def test_select_tasks_from_file_and_exclude(run, tmp_path):
    f = tmp_path / "tasks.json"
    f.write_text(json.dumps({"train": ["task_000", "task_001", "task_002"]}))
    run.raw["data"].update(tasks=str(f), exclude=["task_001"], shuffle=False, limit=None)
    assert select_tasks(run) == ["task_000", "task_002"]
    run.raw["data"]["exclude"] = ["task_000", "task_001", "task_002"]
    with pytest.raises(ValueError):
        select_tasks(run)


class RecLauncher:
    def __init__(self):
        self.jobs = []

    def submit(self, spec):
        self.jobs.append(spec)
        return f"{len(self.jobs)}.pbs"


def test_launch_writes_run_and_submits(run, tmp_path, monkeypatch, capsys):
    L = RecLauncher()
    monkeypatch.setattr(cli, "_launcher", lambda r: L)
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(run.raw))
    assert cli.main(["launch", "--config", str(p)]) == 0
    assert [j.name for j in L.jobs] == [f"hftrain-gw-{run.run_id}", f"hftrain-drv-{run.run_id}"]
    assert L.jobs[1].options["resource_type"] == "rt_HC"
    assert json.loads((run.dir / "jobs.json").read_text())["gateway"] == "1.pbs"
    assert TrainRun.load(run.paths.config).run_id == run.run_id
    assert cli.main(["launch", "--config", str(p)]) == 2                    # refuses to clobber
    # gateway placement: no separate driver job
    run.raw["driver"]["where"] = "gateway"
    p.write_text(json.dumps(run.raw))
    L.jobs.clear()
    assert cli.main(["launch", "--config", str(p), "--force"]) == 0
    assert len(L.jobs) == 1


def test_mapping_table(capsys):
    assert cli.main(["mapping"]) == 0
    out = capsys.readouterr().out
    assert "--kl-loss-coef" in out and "differs" in out


def test_remote_sandboxes_select_the_remote_provider(run, tmp_path):
    run.raw["sandboxes"] = {"mode": "remote", "hosts_spec": "/fleet.json", "local_slots": 160}
    entry = environment_entry(run, ["task_000"], tmp_path / "spec.toml")
    kw = entry["service_kwargs"]
    assert kw["provider"] == "harnessforge.sandboxhost.provider:RemotePodProvider"
    assert kw["provider_options"]["hosts_spec"] == "/fleet.json"
    assert kw["provider_options"]["local_slots"] == 160
    assert kw["provider_options"]["keep_agent_processes"] is True and kw["provider_options"]["fakeroot"] is True
    run.raw["sandboxes"] = {"mode": "local"}
    kw = environment_entry(run, ["task_000"], tmp_path / "spec.toml")["service_kwargs"]
    assert kw["provider"] == "harnessforge.evals.pods:PodSingularityProvider" and "hosts_spec" not in kw[
        "provider_options"]


def test_merge_replace():
    base = {"train": {"loss_fn": "ppo", "loss_fn_config": {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}}}
    over = {"train": {"loss_fn": "dppo", "loss_fn_config": {"$replace": True, "threshold": 0.1, "ratio_cap": 10.0}}}
    assert merge(base, over) == {"train": {"loss_fn": "dppo", "loss_fn_config": {"threshold": 0.1, "ratio_cap": 10.0}}}


def test_dppo_run_config_is_v2_but_the_loss():
    """naive_ext_64kcap_v2_dppo differs from v2 only in the loss, run id, label/tags and its own deployments."""
    cfgs = Path(__file__).resolve().parents[1] / "configs" / "train"
    v2, dppo = (TrainRun.load(cfgs / f"naive_ext_64kcap_v2{s}.json").raw for s in ("", "_dppo"))
    assert dppo["train"]["loss_fn"] == "dppo" and dppo["train"]["loss_fn_config"] == {"threshold": 0.1, "ratio_cap": 10.0}
    assert "dppo" in dppo["run_id"] and dppo["run_id"] != v2["run_id"]
    assert dppo["stats"]["wandb"]["tags"] == v2["stats"]["wandb"]["tags"] + ["dppo-tv0.1"]
    assert dppo["gateway"]["miles_src"].endswith("/miles-tinker-dppo")
    assert dppo["gateway"]["custom_losses"] == {"dppo": "harnessforge.train.losses.dppo:dppo_loss"}
    assert "dppo=harnessforge.train.losses.dppo:dppo_loss" in serve_args(TrainRun(dppo), port=1, local_ckpt="/x", addrs=["a:1"])
    assert dppo["driver"]["platoon"].endswith("/platoon-dppo-venv/bin/platoon")

    def strip(d):
        d = json.loads(json.dumps(d).replace("platoon-dppo-venv", "platoon-tito2-venv")
                       .replace("harnessforge-dppo", "harnessforge-v2").replace("miles-tinker-dppo", "miles-tinker-ext-run"))
        for k in ("run_id", "labels", "stats"):
            d.pop(k)
        d["gateway"].pop("custom_losses", None)
        for k in ("loss_fn", "loss_fn_config"):
            d["train"].pop(k)
        return d

    assert strip(dppo) == strip(v2)


def test_environment_entry_credit_and_guard(run, tmp_path):
    e = environment_entry(run, ["task_000"], tmp_path / "spec.toml")
    assert "credit" not in e and "reward_processor" not in e                    # default: unchanged
    run.raw.setdefault("env", {}).update({"credit": "maxrl", "credit_options": {"min_mean": 0.0},
                                          "reward_guard": "zero"})
    e = environment_entry(run, ["task_000"], tmp_path / "spec.toml")
    assert e["credit"] == "harnessforge.train.credit:MaxRL" and e["credit_options"] == {"min_mean": 0.0}
    assert e["reward_processor"] == "harnessforge.train.reward_guard:zero"
    run.raw["env"].update({"credit": "keyed", "reward_guard": "flag"})
    e = environment_entry(run, ["task_000"], tmp_path / "spec.toml")
    assert e["credit"] == "keyed" and e["reward_processor"].endswith(":flag")
    run.raw["env"]["reward_guard"] = "strict"
    with pytest.raises(ValueError):
        environment_entry(run, ["task_000"], tmp_path / "spec.toml")


# --------------------------------------------------------------------------------------------- algo presets
def _strip(raw):
    return {k: v for k, v in raw.items() if k not in ("run_id", "algo", "algo_applied", "builds")}


def test_algo_dppo_reproduces_the_dppo_config():
    hand = TrainRun.load(CONFIGS / "naive_ext_64kcap_v2_dppo.json").raw
    algo = TrainRun.load(CONFIGS / "tmax_dppo.json").raw
    # the algorithm lives in train / env / gateway / driver; the hand config also pinned its own deployment
    # (harnessforge_src, sandboxes spec, labels), which algo does not touch
    for sec in ("train", "env", "gateway", "driver", "model", "data"):
        assert algo.get(sec) == hand.get(sec), sec


def test_algo_variants():
    from harnessforge.train.platoon import environment_entry
    m = TrainRun.load(CONFIGS / "tmax_dppo_maxrl.json")
    assert m["train"]["loss_fn"] == "dppo" and m["env"]["credit"] == "harnessforge.train.credit:MaxRL"
    assert m["env"]["reward_guard"] == "zero" and m.gateway["custom_losses"]["dppo"].endswith("dppo_loss")
    g = TrainRun.load(CONFIGS / "tmax_grpo_std.json")
    assert g["train"]["loss_fn"] == "ppo" and g["train"]["loss_fn_config"] == {"clip_low_threshold": 0.8,
                                                                                "clip_high_threshold": 1.28}
    assert g["env"]["credit"] == "harnessforge.train.credit:GroupStd" and "custom_losses" not in g.gateway
    dr = TrainRun.load(CONFIGS / "tmax_drgrpo.json")
    assert dr["train"]["loss_fn"] == "ppo" and "credit" not in dr["env"] and "reward_guard" not in dr["env"]
    # the drgrpo preset only swaps builds against the hand-written GRPO v2 config
    v2 = TrainRun.load(CONFIGS / "naive_ext_64kcap_v2.json").raw
    diff = {k for k in _strip(dr.raw) if _strip(dr.raw)[k] != v2.get(k)}
    assert diff <= {"gateway", "driver", "train"}
    assert dr.gateway["miles_src"].endswith("miles-tinker-dppo") and dr.driver["platoon"].endswith("platoon-dppo-venv/bin/platoon")


def test_algo_run_json_round_trips(tmp_path):
    # every job reloads <run>/run.json: the expanded config must load again unchanged (it once raised a conflict)
    for name in ("tmax_dppo.json", "tmax_dppo_maxrl.json", "tmax_grpo_std.json", "tmax_drgrpo.json"):
        run = TrainRun.load(CONFIGS / name)
        assert "algo" not in run.raw and run.raw["algo_applied"]
        f = tmp_path / name
        f.write_text(json.dumps(run.raw))
        assert TrainRun.load(f).raw == run.raw


def test_algo_validation(tmp_path):
    base = json.loads((CONFIGS / "tmax_dppo.json").read_text())
    def load(**over):
        d = {**base, **over}
        f = tmp_path / "c.json"
        f.write_text(json.dumps(d))
        (tmp_path / "naive_ext_64kcap_v2.json").write_text((CONFIGS / "naive_ext_64kcap_v2.json").read_text())
        for parent in ("naive_ext_64kcap.json", "naive_ext.json", "naive.json", "abci-base.json"):
            (tmp_path / parent).write_text((CONFIGS / parent).read_text())
        return TrainRun.load(f)
    assert load(algo={"loss": "dppo", "loss_config": {"threshold": 0.2}})["train"]["loss_fn_config"] == \
        {"threshold": 0.2, "ratio_cap": 10.0}
    for bad in ({"loss": "grpo"}, {"advantage": "rank"}, {"reward_guard": "on"}, {"lr": 1},
                {"advantage": "mean", "advantage_options": {"x": 1}}):
        with pytest.raises(ValueError):
            load(algo=bad)
    with pytest.raises(ValueError, match="one place"):
        load(train={"loss_fn": "ppo"})

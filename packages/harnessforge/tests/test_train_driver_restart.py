import json
import threading
import time
from pathlib import Path

from harnessforge.train import __main__ as cli
from harnessforge.train.config import TrainRun
from harnessforge.train.gateway import driver_exit_action

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "train"


def test_driver_exit_action_consumes_keep(tmp_path):
    assert driver_exit_action(tmp_path) == "stop"
    (tmp_path / "KEEP_GATEWAY").write_text("1")
    assert driver_exit_action(tmp_path) == "restart"
    assert not (tmp_path / "KEEP_GATEWAY").exists()          # one restart per request
    assert driver_exit_action(tmp_path) == "stop"


def test_train_driver_on_gateway_head_restarts_through_gateway(tmp_path, monkeypatch):
    cfg = json.loads((CONFIGS / "naive.json").read_text())
    cfg.update(extends=str(CONFIGS / "abci-base.json"), runs_root=str(tmp_path / "runs"))
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    run = TrainRun.load(p)
    assert run.driver["where"] == "gateway"
    run.write()
    (run.dir / "jobs.json").write_text(json.dumps({"gateway": "1.pbs"}))
    run.paths.driver_file.write_text(json.dumps({"status": "training", "started_at": 1.0}))
    monkeypatch.setattr(cli, "_launcher", lambda r: None)

    real_sleep = time.sleep

    def gateway():                              # what the gateway + new driver do
        while not (run.dir / "DRIVER_STOP").exists():
            real_sleep(0.01)
        assert driver_exit_action(run.dir) == "restart"
        run.paths.driver_file.write_text(json.dumps({"status": "waiting", "started_at": 2.0}))
    real_sleep = time.sleep
    t = threading.Thread(target=gateway)
    t.start()
    monkeypatch.setattr(cli.time, "sleep", lambda s: real_sleep(0.01))
    assert cli.main(["driver", "--run-dir", str(run.dir), "--grace", "5",
                     "--set", "stats.wandb.mode=\"online\""]) == 0
    t.join()
    assert TrainRun.load(run.paths.config)["stats"]["wandb"]["mode"] == "online"



def test_release_previous_models(tmp_path):
    from harnessforge.train import driver as D
    cfg = json.loads((CONFIGS / "naive.json").read_text())
    cfg.update(extends=str(CONFIGS / "abci-base.json"), runs_root=str(tmp_path / "runs"))
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    run = TrainRun.load(p)
    d = run.paths.platoon_dir / "x" / "train"
    d.mkdir(parents=True)
    (d / "checkpoints.jsonl").write_text(
        json.dumps({"state_path": "tinker://model-aaa/weights/recovery-000000"}) + "\n" +
        json.dumps({"state_path": "tinker://model-aaa/weights/000002_interrupted",
                    "sampler_path": "tinker://model-bbb/sampler_weights/x"}) + "\n")
    assert D.previous_model_ids(run) == ["model-aaa", "model-bbb"]
    calls = []
    def post(u, body):
        calls.append((u, body["model_id"]))
        return 200 if body["model_id"] == "model-aaa" else 404     # bbb: unknown to a fresh gateway
    assert D.release_previous_models(run, "http://g:1/", post=post, wait_s=0) == ["model-aaa"]
    assert calls[0][0] == "http://g:1/api/v1/unload_model"


def test_attached_tenant_runs(tmp_path, monkeypatch):
    """gateway.attach: a run trains as its own tenant on another run's (LoRA) gateway."""
    from harnessforge.train import driver as D
    runs = tmp_path / "runs"
    def load(name, **over):
        cfg = json.loads((CONFIGS / name).read_text())
        cfg.update(extends=str(CONFIGS / cfg["extends"]), runs_root=str(runs), **over)
        p = tmp_path / f"{over.get('run_id', name)}.json"
        p.write_text(json.dumps(cfg))
        return TrainRun.load(p)
    owner = load("lora_phase0.json")
    owner.write()
    full = load("naive.json")
    assert D.tinker_key(full) == "tml-local" and D.tinker_key(owner) == "tml-platoon-lora-phase0-1"
    a = load("smoke.json", run_id="tenant-a", gateway={"attach": owner.run_id})
    b = load("smoke.json", run_id="tenant-b", gateway={"attach": str(owner.dir)})
    assert a.serving().run_id == owner.run_id == b.serving().run_id
    assert D.tinker_key(a) == "tml-tenant-a" != D.tinker_key(b) == "tml-tenant-b"
    assert D.platoon_env(a, "http://g:1")["TINKER_API_KEY"] == "tml-tenant-a"
    # waits on the owner's gateway file, not its own
    owner.paths.gateway_file.write_text(json.dumps({"status": "ready", "url": "http://g:1"}))
    assert D.wait_gateway(a, timeout=1, poll=0.01)["url"] == "http://g:1"
    # launch: only a driver job; refused before the owner has a gateway, or with a head-node driver
    submitted = []
    class L:
        def submit(self, job):
            submitted.append(job.name)
            return f"{len(submitted)}.pbs"
    monkeypatch.setattr(cli, "_launcher", lambda run: L())
    pa = tmp_path / "tenant-a.json"
    assert cli.main(["launch", "--config", str(pa)]) == 0
    assert submitted == ["hftrain-drv-tenant-a"]
    jobs = json.loads((a.dir / "jobs.json").read_text())
    assert jobs["driver"] == "1.pbs" and jobs["attached_to"] == str(owner.dir)
    owner.paths.gateway_file.unlink()
    pb = tmp_path / "tenant-b.json"
    assert cli.main(["launch", "--config", str(pb)]) == 2


def test_attached_tenant_needs_the_owners_custom_loss(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    def write(name, **over):
        cfg = json.loads((CONFIGS / name).read_text())
        cfg.update(extends=str(CONFIGS / cfg["extends"]), runs_root=str(runs), **over)
        p = tmp_path / f"{over['run_id']}.json"
        p.write_text(json.dumps(cfg))
        return p
    owner = TrainRun.load(write("lora_phase0.json", run_id="gw"))     # registers no custom loss
    owner.write()
    owner.paths.gateway_file.write_text(json.dumps({"status": "starting"}))
    monkeypatch.setattr(cli, "_launcher", lambda run: type("L", (), {"submit": lambda self, j: "1.pbs"})())
    dppo = write("tmax_dppo.json", run_id="t-dppo", gateway={"attach": "gw"}, driver={"where": "hc"})
    assert cli.main(["launch", "--config", str(dppo)]) == 2
    ppo = write("tmax_drgrpo.json", run_id="t-ppo", gateway={"attach": "gw"}, driver={"where": "hc"})
    assert cli.main(["launch", "--config", str(ppo)]) == 0
    owner.raw["gateway"]["custom_losses"] = {"dppo": "harnessforge.train.losses.dppo:dppo_loss"}
    owner.write()
    assert cli.main(["launch", "--config", str(dppo)]) == 0

# Multi-tenant LoRA training: plan and TODO

Status: planned 2026-11-30. Phase 0 passed on 2026-12-16 (see the results under Phase 0); P1.1–P1.3 are done. Owner: MHO / harnessforge.

## Goal

A rollout is a **pair: harness + LoRA adapter** on a shared frozen base. Several pairs (tenants) train
concurrently. They share:
- one miles-tinker gateway (trainer node + rollout engines);
- the sandbox fleet.

Each tenant has its own platoon driver, its own adapter and its own optimizer state. Capacity scales by
adding rollout nodes and, past one trainer node's worth of tenants, more gateways.

## What already exists (no new code)

miles-tinker (`~/miles-tinker`, branch `miles-tinker`). See `docs/fork/README.md`,
`docs/examples/multi-lora.md` and `docs/fork/acceptance.md`.
- **Slots.**
  - `--tinker-train-mode lora --multi-lora-n-adapters N` gives N slots on one frozen base, with one
    adapter and one optimizer state per slot. Rank is up to 32.
  - The targets are `linear_qkv`, `linear_proj`, `linear_fc1` and `linear_fc2`.
  - The launcher default is 8 slots.
- **Tenants.** The tenant is the `X-API-Key`. Models, checkpoints, promises and sampling sessions are
  per tenant.
- **Leases.** A lease lasts 600 s past the last heartbeat. When it lapses, the slot is freed; checkpoints
  survive. `POST /api/v1/unload_model` frees a slot at once.
- **Sampling.** `save_weights_for_sampler` loads `<model_id>@<v>` into the gateway's SGLang engines, and
  each request names the adapter (`lora_path`). The last 3 versions are kept resident.
- **Acceptance (2026-09-06).** Qwen3-4B-Instruct-2507, rank 32:
  - SDK smoke: PASS.
  - On-policy KL: 0.0013.
  - MFU: 36.8% (vs 40.2% full).
  - guess_number: learns at lr 1e-5 (alpha 64 collapses).
  - platoon textcraft: 5 steps OK.
- **Constraint.** Multi-LoRA forbids `--colocate`; the trainer and the engines are disaggregated.
- **Async: no conflict.** miles' own `--fully-async` rollout cannot be combined with multi-LoRA
  (`miles/utils/arguments.py`, `_resolve_rollout_functions`). Our gateway never passes `--fully-async`: platoon's
  client does the async part (`max_staleness`) through the sampling and training API. Phase 0 confirms this.
- **Qwen3.5 DeltaNet in code.** `miles/backends/megatron_utils/lora/utils.py` maps the GDN fused `in_proj` to SGLang's
  `in_proj_qkvz` / `in_proj_ba`. It is untested on Qwen3.5-4B (P0.4).

## What is missing (our side)

| Gap | Where | Size |
|---|---|---|
| Gateway always starts in full mode | `harnessforge/train/gateway.py:85` hardcodes `--tinker-train-mode full` | small |
| One driver, one fixed tenant | `train/driver.py:38` `TINKER_API_KEY = "tml-local"`; `release_previous_models` uses it | small–medium |
| Run config has one `train` block / one platoon | `train/config.py`, `train/platoon.py` | medium |
| Disk-delta / HF export assume full weights | `driver.py:399` (`weight_sync`), `train/export.py` | medium (LoRA: skip delta, export adapters) |
| External rollout (pool engines lent to the run) | `train/external.py`; pool engines start without `--enable-lora` (`pool/node.py:engine_argv`) | medium |
| Evals of a (harness, adapter) pair through the pool | `contracts.PolicyRef` has no adapter; records carry only the candidate | medium |
| Qwen3.5 (hybrid DeltaNet) LoRA unverified | acceptance used Qwen3-4B-Instruct-2507 | **unknown, test first** |

## Phases

### Phase 0: verify that LoRA mode works on our model (first job once PBS is back)

Gate: if Qwen3.5 LoRA fails or the sampler and trainer disagree, stop and decide (Qwen3-4B, or fix the
LoRA targets) before writing harnessforge code beyond P1.

- [ ] P0.1 Bring up a miles-tinker LoRA gateway on Qwen3.5-4B. Use `deploy/abci/tinker_gateway.pbs`
      `MODE=lora`, 1 trainer + 1 rollout node (2 rt_HF), 4 slots.
- [ ] P0.2 `deploy/clients/tinker_sdk_smoke.py --lora-rank 32` passes.
- [ ] P0.3 `tinker_onpolicy_check.py`: mean abs delta < 0.02 nats and KL < 0.002.
- [ ] P0.4 Check which modules received adapters on Qwen3.5. Do the linear-attention (DeltaNet)
      projections have adapters, or only full-attention layers + MLP? Record the parameter count.
- [ ] P0.5 Run two tenants at once (two API keys, smoke in parallel). Check that the slots stay
      isolated: different markers, no cross-talk, and each tenant's adapter versions are sampled
      correctly.
- [ ] P0.6 Run `tinker_mfu_bench.py` with 1, 2 and 4 concurrent tenants. Record the step time per
      tenant (how the trainer is shared).

#### Phase 0 results (2026-12-16, run `platoon-lora-phase0-1`, gateway 3213651 + checks 3213652)

The setup was Qwen3.5-4B, 1 trainer node (TP1) + 1 rollout node (8 TP1 engines), 4 slots, rank 32, alpha 32. The
targets were linear_qkv, linear_proj, linear_fc1 and linear_fc2. The tinker 0.16.1 SDK ran from platoon-dppo-venv.

- [x] P0.1 Gateway up in about 8 min. It needed bridge loading from `--hf-checkpoint` (no `--ref-load`; a torch_dist
      load fails on hidden adapters), `--no-gradient-accumulation-fusion` and `--sglang-lora-backend triton`.
- [x] P0.2 SDK smoke: PASS. This covers train, save_for_sampler, sample, save_state, resume with optimizer, step
      and stop strings.
- [x] P0.3 On-policy: PASS. KL(sampler‖trainer) was 0.00025–0.00028 and mean |Δ| 0.0064–0.0074 nats over two runs.
- [x] P0.4 Targets. The four linear_* modules cover attention only in the 8 of 32 full-attention layers; the
      GatedDeltaNet layers then get MLP adapters only.
      - Adding `in_proj` (follow-up run `platoon-lora-phase0-gdn`, 2026-12-16) works. The engines serve
        `in_proj_qkvz` + `in_proj_ba` adapters, the smoke test passes, on-policy KL is 0.00029, and two tenants pass.
      - GDN `out_proj` has no LoRA mapping in miles yet.
      - Use `configs/train/lora_phase0_gdn.json`'s target list for real runs.
- [x] P0.5 Isolation: across 4 rounds of 2 concurrent tenants, no marker ever leaked between tenants, and the
      starting loss was identical each time (4.049 / 4.296), so adapters reset on slot reuse.
      - Final loss varied: 0.008–0.049 in 4 rounds; one round failed at 1.09, in run 2 right after the on-policy
        check freed its slot. One greedy completion was off by a token (r2).
      - Slot reuse is clean. The code (`miles/backends/megatron_utils/lora/slots.py`) zeros the slot's
        exp_avg / exp_avg_sq and its Adam step on load and on unload.
      - The probe agrees (`p0b/reuse_probe_*.log`). A polluter trained at lr 1e-2 and was unloaded; then R (the
        reused slot), F1 and F2 (fresh slots) ran the same 12 steps. R's first steps match fresh slots (step-1 loss
        0.85–0.88 vs 0.87–0.92; grad norm 478–482 vs 467–479).
      - The uneven final losses are lr-1e-3 instability: every slot, fresh or reused, has loss spikes to 1–2.7
        mid-run.
- [x] P0.6 Trainer sharing. 64 datums × 8k tokens per step:

      | Tenants | Server time per tenant step | Client wall per step |
      |---|---|---|
      | 1 | 7.2 s | 8.4 s |
      | 2 | 6.4 s | 13.7 s |
      | 4 | 6.4 s | 27.4 s |

      The trainer runs tenants' steps one after another at about 79k tok/s, 23–25% MFU. Sharing neither speeds up
      nor slows down a tenant's step; it only queues them. For the race this means the trainer is shared
      round-robin. At DPPO-like 5–14M tokens per step, each tenant step costs about 65–180 s of trainer time, so
      10 tenants need several gateways (trainer nodes).
- Harness lesson: check clients must unload their models (or the lease must be short; Phase 0 used 90 s).
  Otherwise the next client gets "no free adapter slots".

### Phase 1: gateway LoRA mode in harnessforge

- [x] P1.1 Add `gateway.train_mode: full | lora` (default `full`) and `gateway.lora_slots` (default 8).
  - `serve_args` emits `--tinker-train-mode lora --multi-lora-n-adapters N`.
  - It also emits `--lora-rank` / `--lora-alpha` if miles-tinker needs them at launch; check
    `serve_tinker.py:29,58`.
- [x] P1.2 Validate the mode combinations:
  - LoRA forbids colocate.
  - LoRA keeps `--pause-generation-mode`; `retract` is only required for full.
  - In LoRA mode, `weight_sync` must be `adapter` (no disk-delta).
- [x] P1.3 Unit tests for `serve_args` in both modes. Keep the `full` argv byte-identical.
- [ ] P1.4 `platoon.py`: in LoRA mode, pass `lora_rank` / `lora_alpha` (alpha 32) and the LoRA learning
      rate (1e-5 default; the full-mode 1e-6 is wrong here).

### Phase 2: tenants (N drivers on one gateway)

- [ ] P2.1 Config shape. `run.tenants: [{id, harness, train overrides, seed}]`. Each tenant gets:
  - its own `log_path`;
  - its own `TINKER_API_KEY` = `tml-<run>-<tenant>`;
  - its own W&B run (grouped by the run).

  The gateway is shared; the sandbox fleet is shared or split per tenant via `local_slots`.
- [ ] P2.2 Driver supervisor. Start, guard and auto-restart N platoon processes. The `StallGuard` and
      `auto_restart` logic works per tenant. One tenant's crash must not stop the gateway or the
      other tenants.
- [ ] P2.3 `release_previous_models` / resume per tenant (its own key and checkpoints). The
      `tinker_meta.json` tenant field already supports this.
- [ ] P2.4 Stop and resume. `train stop --tenant X` stops one tenant, freeing its slot through
      `unload_model`. Plain `train stop` stops all of them.
- [ ] P2.5 Sandbox fairness. Each tenant's rollouts draw from the shared fleet: give each tenant a fixed
      slot quota so a fast tenant can't starve the others.
- [ ] P2.6 Tests with fake platoon processes: N tenants start, one dies and is restarted alone, and a stop
      of one tenant frees its slot.

### Phase 3: adapters in the persistent pool (external rollout + evals)

- [ ] P3.1 `pool/node.py:engine_argv`: with `spec.lora` set, add `--enable-lora`, `--max-loras-per-batch`,
      `--max-lora-rank` and `--lora-target-modules` (must match the trainer's targets).
- [ ] P3.2 Pool API. `load_adapter(name, path)` / `unload_adapter(name)` on every routed engine
      (SGLang `/load_lora_adapter`, `/unload_lora_adapter`). Keep the loaded set in pool state so a
      restarted engine reloads it.
- [ ] P3.3 Pass the adapter through on requests: `model = "policy:<adapter>"` or `lora_path`. Check what
      sglang-router forwards, and whether cache-aware routing should key on the adapter.
- [ ] P3.4 External rollout in LoRA mode. Lent engines must start with `--enable-lora` and receive the
      gateway's adapter pushes. Needs a miles-tinker check: does `--rollout-external` push adapters to
      attached engines?
- [ ] P3.5 `PolicyRef` gains `adapter: str | None` (the path to the HF/PEFT adapter export).
  - Eval requests and records carry `adapter`.
  - The race, novelty and `drift_check` compare (harness, adapter) pairs.
- [ ] P3.6 Adapter export. Convert `sampler_weights/<name>` to a PEFT directory the pool engines load.
      This replaces the full HF export for LoRA runs and costs MB instead of 9 GB per export.

### Phase 4: first real run (harness × LoRA)

- [ ] P4.1 Pilot: 1 gateway (1 trainer + R rollout), 2–4 tenants = the same task set under 2–4 different
      harnesses (e.g. the toy-r1 base harness and its accepted and passed candidates), each training its
      own adapter for about 50 steps.
- [ ] P4.2 Compare with the full-mode baseline on the same harness and steps: reward curves and the
      val gate. Is LoRA RL competitive at this scale?
- [ ] P4.3 Cross evaluation through the pool. Run the adapter × harness matrix: does adapter A trained
      under harness A transfer to harness B? This is the point of the pairing.
- [ ] P4.4 Decide how hfloop uses pairs:
  - (a) Each accepted harness gets an adapter trained under it, and the pair is gated.
  - (b) Joint proposals (harness edit + training config).
  - (c) Adapters only as a reranker / final stage.

  Write the decision in `docs/hfloop-*.md`.

## Why sharing engines is cheap (DPPO profile, 2026-12-15)

The DPPO run (Qwen3.5-4B, 24 TP1 engines on 3 nodes, 640 concurrent rollouts) used little of its engines:
- about 5 running requests per engine;
- about 5% KV usage and no queueing;
- a 94% prefix-cache hit rate.

Rollouts spend about 40% of their time in tools. So one set of rollout engines can serve several tenants; the
limits are sandbox slots and trainer time per tenant (P0.6). Data: `/groups/gai51740/aci18914wh/mho/runs/speedprof/`.

## Budget and scaling (ABCI rt_HF, MHO cap 12)

- **One gateway** = 1 trainer node + R rollout nodes, up to 8 tenants per trainer node.
- **Rollout scales with R.** In external mode it can use the pool's engines instead.
- **Training scales by adding gateways.** The LoRA trainer is one node; multi-node LoRA training is
  unverified.
- **Fits in 12:**
  - Phase 0: 2 nodes.
  - Pilot: 1 + 3.
  - Two gateways × (1 + 5).
  - Or 1 + 3 plus a 4–8-node inference pool.
- **New evals stay at ≤2 GPUs per job** until the user says otherwise (see memory `mho-eval-gpu-limit`).

## Open questions

1. Is the LoRA rank per tenant or fixed per gateway? `--max-lora-rank` sets the engine maximum; slots
   may differ below it.
2. Does `optim_step` step only the calling tenant's slot? The per-slot metrics suggest yes; confirm in
   `miles/backends/megatron_utils/lora/optimizer.py`.
3. Qwen3.5 DeltaNet layers: are they LoRA targets, and does it matter for agentic RL?
4. Adapter lifetime in the pool: how many adapters stay resident (SGLang `max-loras-per-batch` and
   memory), and how is one evicted?
5. W&B: one run per tenant, or one run with tenant-prefixed keys?

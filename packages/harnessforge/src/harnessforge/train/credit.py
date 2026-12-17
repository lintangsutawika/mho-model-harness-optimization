"""Credit estimators for platoon's ``environments[].credit`` hook (platoon >= 0.6, ``platoon.train.credit``).

  (none)    platoon's own: A = r - mean (Dr. GRPO's advantage; what our GRPO and DPPO runs used)
  GroupStd  A = (r - mean) / (std + eps): original GRPO (DeepSeekMath), algo.advantage "std"
  MaxRL     A = (r - mean) / mean: algo.advantage "maxrl"

MaxRL (Tajwar et al., "Maximum Likelihood Reinforcement Learning", arXiv 2602.02710, Algorithm 1):

    A_j = (r_j - r_hat) / r_hat        r_hat = the group's mean reward over completed roots

whereas platoon's default ``group`` credit (what every run used so far) is A_j = r_j - r_hat. For 0/1 rewards with
pass rate p:
- a success gets (1 - p) / p and a failure -1;
- a hard task's rare success is upweighted by up to 1/p (x31 at 1 of 32);
- a failure on an easy task keeps the full -1.

The objective moves from the expected reward toward log pass probability (maximum likelihood): with N samples per
task it optimises sum_k<=N (1/k) pass@k. All-fail and all-pass groups get zero advantage, as before.

Options:
- ``min_mean`` (default 0.05) floors r_hat for partial rewards. With 0/1 rewards and 32 samples r_hat >= 1/32, so the
  floor binds below 2/32; set it to 0 to disable it.

Turn it on with ``env.credit: "maxrl"`` in a train run config (harnessforge.train.platoon.environment_entry); the
class is ``harnessforge.train.credit:MaxRL``. Only the scale changes: the baseline, the trainable-member rules, error
filtering and the loss (DPPO, PPO) are platoon's and the run's.

Mind reward hacking: the x(1/p) weight amplifies a hacked rare success as much as a real one. Run it with the reward
guard (``env.reward_guard``, harnessforge.train.reward_guard).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Sequence


@dataclass(frozen=True)
class MaxRLOptions:
    """``credit_options`` under ``credit: maxrl``."""

    min_mean: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.min_mean) < 1.0:
            raise ValueError(f"maxrl min_mean must be in [0, 1), got {self.min_mean!r}")


def maxrl_baseline_scale(rewards: Sequence[float], valid: Sequence[bool], min_mean: float) -> tuple[float, float]:
    """(baseline, scale) of a group: the completed roots' mean reward, and 1 / max(mean, min_mean); scale 1.0 for a
    group whose mean is not positive (every completed root failed: its root advantages are 0 anyway)."""
    completed = [float(r) for r, ok in zip(rewards, valid, strict=True) if ok]
    if not completed:
        raise ValueError("a MaxRL baseline needs at least one completed root reward")
    mean = sum(completed) / len(completed)
    return mean, (1.0 / max(mean, min_mean) if mean > 0 else 1.0)


class MaxRL:
    """``credit: harnessforge.train.credit:MaxRL``: each member's rows centered on the group mean (platoon's ``group``
    credit) and divided by that mean. Duck-typed to platoon's CreditEstimator protocol (async ``assign``,
    ``needs_agents``) so this module imports without platoon or torch."""

    needs_agents: ClassVar[bool] = False
    options_schema: ClassVar[Any] = MaxRLOptions

    def __init__(self, setup: Any, options: MaxRLOptions | dict | None = None) -> None:
        self.setup = setup
        if options is None:
            options = MaxRLOptions()
        elif isinstance(options, dict):
            options = MaxRLOptions(**options)
        self.options = options

    _metric = "credit/maxrl/scale"

    def _baseline_scale(self, members: Sequence[Any]) -> tuple[float, float]:
        return maxrl_baseline_scale([m.task_reward for m in members], [m.task_reward_valid for m in members],
                                    self.options.min_mean)

    async def assign(self, group: Any) -> None:
        members = group.members
        baseline, scale = self._baseline_scale(members)
        for member in members:
            for sample in member.samples:
                adv = sample.advantages
                if hasattr(adv, "sub"):                       # torch tensor (in platoon)
                    sample.set_advantages((adv - baseline) * scale)
                else:
                    sample.set_advantages([(float(a) - baseline) * scale for a in adv])
        completed = [m.task_reward for m in members if m.task_reward_valid]
        if completed:
            group.stats.scalar(**{
                "credit/baseline/avg": baseline,
                "credit/baseline/spread": 0.0,
                "credit/root_advantage/abs_avg": sum(abs(r - baseline) for r in completed) / len(completed) * scale,
                self._metric: scale,
            })


@dataclass(frozen=True)
class GroupStdOptions:
    """``credit_options`` under GroupStd: ``eps`` added to the std; ``unbiased`` uses the n-1 sample std (as
    torch.std and TRL's GRPO do)."""

    eps: float = 1e-6
    unbiased: bool = True

    def __post_init__(self) -> None:
        if float(self.eps) < 0:
            raise ValueError(f"GroupStd eps must be >= 0, got {self.eps!r}")


def group_std_baseline_scale(rewards: Sequence[float], valid: Sequence[bool], eps: float,
                             unbiased: bool) -> tuple[float, float]:
    """(mean, 1 / (std + eps)) over the completed roots; scale 1.0 when the std is 0 (every advantage is 0 then)."""
    completed = [float(r) for r, ok in zip(rewards, valid, strict=True) if ok]
    if not completed:
        raise ValueError("a GroupStd baseline needs at least one completed root reward")
    n = len(completed)
    mean = sum(completed) / n
    ddof = 1 if unbiased and n > 1 else 0
    var = sum((r - mean) ** 2 for r in completed) / (n - ddof) if n - ddof > 0 else 0.0
    std = var ** 0.5
    return mean, (1.0 / (std + eps) if std > 0 else 1.0)


class GroupStd(MaxRL):
    """``credit: harnessforge.train.credit:GroupStd``: original GRPO's advantage, (r - mean) / (std + eps) over the
    group's completed roots. Shares MaxRL's row update; only the scale differs."""

    options_schema: ClassVar[Any] = GroupStdOptions

    def __init__(self, setup: Any, options: GroupStdOptions | dict | None = None) -> None:
        self.setup = setup
        if options is None:
            options = GroupStdOptions()
        elif isinstance(options, dict):
            options = GroupStdOptions(**options)
        self.options = options

    def _baseline_scale(self, members: Sequence[Any]) -> tuple[float, float]:
        return group_std_baseline_scale([m.task_reward for m in members], [m.task_reward_valid for m in members],
                                        self.options.eps, self.options.unbiased)

    _metric = "credit/std/scale"

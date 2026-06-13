"""HyperGrid environments for SA-GFN.

This module is a thin factory around ``torchgfn``'s ``HyperGrid``
(``gfn.gym.hypergrid.HyperGrid``).  We deliberately reuse torchgfn's
implementation of the HyperGrid DAG (states, forward/backward steps, masks,
canonical state indexing, enumeration of the true distribution) instead of
re-implementing it, and only configure the *reward structure* to match the two
settings studied in the SA-GFN paper (Madan et al., ICLR 2025):

* ``zero_reward``  -- "Sparse HyperGrid with zero rewards" (Section 5.1.1).
  Reward is +1 at a sparse set of corners and 0 (numerically ``eps``)
  everywhere else.  This is exactly the sparse reward from the GAFN paper
  (Pan et al., 2022), which torchgfn ships as ``reward_fn_str="sparse"``.

* ``low_reward``   -- "Sparse HyperGrid with hard-to-explore rewards"
  (Section 5.1.2).  High-reward modes sit at the ``2**d`` corners of the grid
  with very low (but non-zero) reward elsewhere.  This is the reward structure
  from Malkin et al. (2022), which torchgfn ships as
  ``reward_fn_str="original"`` parameterized by ``(R0, R1, R2)``.

Both built-in rewards come with torchgfn mode-detection utilities
(``env.mode_mask``, ``env.modes_found``, ``env.n_modes``) and -- when
``store_all_states=True`` -- an exact ``env.true_dist()`` and
``env.log_partition()`` that we use for the L1-error metric.
"""

from __future__ import annotations

from typing import Literal

import torch

# torchgfn API: the HyperGrid gym environment (a DiscreteEnv subclass).
from gfn.gym.hypergrid import HyperGrid

Setting = Literal["zero_reward", "low_reward"]


def make_hypergrid_env(
    setting: Setting = "low_reward",
    ndim: int = 2,
    height: int = 8,
    R0: float = 1e-4,
    R1: float = 1.0,
    R2: float = 3.0,
    device: str | torch.device = "cpu",
    store_all_states: bool | None = None,
    calculate_partition: bool | None = None,
) -> HyperGrid:
    """Builds a torchgfn ``HyperGrid`` configured for an SA-GFN reward setting.

    Args:
        setting: ``"zero_reward"`` (+1 at sparse corners, 0 elsewhere) or
            ``"low_reward"`` (high modes at the ``2**d`` corners, low reward
            elsewhere).
        ndim: Grid dimensionality ``d``.
        height: Grid side length ``H`` (number of cells per axis).
        R0, R1, R2: Reward levels for the ``low_reward`` setting.  Paper uses
            ``R0 in {1e-4, 1e-5}``, ``R1=1.0``, ``R2=3.0``.  Ignored for
            ``zero_reward``.
        device: Torch device.
        store_all_states: If True (default for grids with <= ~2e5 states),
            torchgfn enumerates every state so that the exact true distribution
            and log-partition are available for the L1 metric.  For very large
            grids this is disabled automatically to avoid an explosion in
            memory/time.
        calculate_partition: Whether to compute ``log Z`` of the reward.
            Defaults to the same value as ``store_all_states``.

    Returns:
        A configured ``HyperGrid`` environment.
    """
    n_states = height**ndim
    if store_all_states is None:
        # Enumerating all states is only feasible for moderate grids; the exact
        # true distribution / L1 metric require it.
        store_all_states = n_states <= 200_000
    if calculate_partition is None:
        calculate_partition = store_all_states

    if setting == "zero_reward":
        # torchgfn API: SparseReward (Pan et al., 2022). Modes (reward 1+eps)
        # sit at the sparse target corners, everything else gets ~eps.
        env = HyperGrid(
            ndim=ndim,
            height=height,
            reward_fn_str="sparse",
            device=device,
            store_all_states=store_all_states,
            calculate_partition=calculate_partition,
            # The sparse reward is, by construction, near-zero almost everywhere;
            # skip torchgfn's "a mode must exist" pre-check (it always does here).
            validate_modes=False,
        )
    elif setting == "low_reward":
        # torchgfn API: OriginalReward (Malkin et al., 2022) -> modes at the
        # 2**d corners with low reward R0 in the bulk of the grid.
        env = HyperGrid(
            ndim=ndim,
            height=height,
            reward_fn_str="original",
            reward_fn_kwargs={"R0": R0, "R1": R1, "R2": R2},
            device=device,
            store_all_states=store_all_states,
            calculate_partition=calculate_partition,
            validate_modes=False,
        )
    else:
        raise ValueError(f"Unknown setting: {setting!r}")

    return env


def env_has_true_distribution(env: HyperGrid) -> bool:
    """Returns whether the env can provide an exact true distribution / logZ.

    This is True only when ``store_all_states=True`` was feasible at
    construction time. The L1-error metric is skipped otherwise.
    """
    return bool(getattr(env, "store_all_states", False))

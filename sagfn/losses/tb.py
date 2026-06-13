"""Trajectory Balance loss and SA-GFN reward shaping.

The Trajectory Balance (TB) objective (Malkin et al., 2022; Eq. 1 in the
SA-GFN paper) enforces, for every complete trajectory ``tau = (s0 -> ... -> sn)``:

    Z * prod_t P_F(s_{t+1}|s_t) = R(sn) * prod_t P_B(s_t|s_{t+1}) .

torchgfn implements this directly in ``TBGFlowNet.loss``.  Crucially, that loss
accepts an optional ``log_rewards`` argument so we can substitute a *custom*
terminal (log) reward per trajectory -- which is exactly what SA-GFN needs:

* the Sibling Network is trained against the intrinsic-augmented reward
  ``r_SN`` (Eq. 2), and
* the Behavior Network is trained against the *true extrinsic* reward, even for
  trajectories that were collected by the Sibling Network (relabeling).

This module provides:

* :func:`tb_loss`           -- a thin, well-documented wrapper around the
  torchgfn TB loss with custom log-rewards;
* :func:`sibling_log_reward`-- Eq. 2, the Sibling Network reward; and
* :func:`behavior_log_reward` -- the (true-reward) Behavior Network reward.
"""

from __future__ import annotations

import torch

from gfn.containers import Trajectories
from gfn.env import Env
from gfn.gflownet.trajectory_balance import TBGFlowNet

# Small positive floor so that log() of a reward is always finite.
_LOG_EPS = 1e-12


def tb_loss(
    gflownet: TBGFlowNet,
    env: Env,
    trajectories: Trajectories,
    log_rewards: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes the Trajectory Balance loss for a batch of trajectories.

    Args:
        gflownet: The TB GFlowNet to score with.
        env: The environment (required by the torchgfn signature; unused inside).
        trajectories: The trajectories to evaluate.
        log_rewards: Optional custom terminal log-rewards of shape
            ``(batch_size,)``.  When ``None``, torchgfn uses the environment
            log-rewards stored on the trajectories.

    Returns:
        Scalar TB loss (mean over the batch).
    """
    # torchgfn API: TBGFlowNet.loss(env, trajectories, log_rewards=...).
    # ``recalculate_all_logprobs=True`` re-evaluates P_F/P_B on the current
    # parameters, which is what we want for off-policy (relabeled) trajectories.
    return gflownet.loss(
        env,
        trajectories,
        recalculate_all_logprobs=True,
        log_rewards=log_rewards,
    )


def sibling_log_reward(
    extrinsic_reward: torch.Tensor,
    intrinsic_sum: torch.Tensor,
    beta_e_sn: float,
    beta_i: float,
    beta_sn: float,
) -> torch.Tensor:
    """Eq. 2: the Sibling Network terminal (log) reward.

        r_SN(tau) = ( r_ext^{beta_e_SN} + (sum_t r_i_t)^{beta_i} )^{beta_SN}

    Args:
        extrinsic_reward: True extrinsic reward ``r_ext`` per trajectory,
            shape ``(N,)`` (strictly positive).
        intrinsic_sum: Per-trajectory sum of (coefficient-scaled) intrinsic
            rewards ``sum_t r_i_t``, shape ``(N,)`` (non-negative).
        beta_e_sn: Exponent on the extrinsic reward for the Sibling Network.
        beta_i: Exponent on the summed intrinsic reward.
        beta_sn: Outer exponent on the combined Sibling reward.

    Returns:
        ``log r_SN(tau)`` per trajectory, shape ``(N,)``.
    """
    ext = extrinsic_reward.clamp_min(_LOG_EPS)
    intr = intrinsic_sum.clamp_min(0.0)
    combined = ext.pow(beta_e_sn) + intr.pow(beta_i)
    r_sn = combined.clamp_min(_LOG_EPS).pow(beta_sn)
    return torch.log(r_sn.clamp_min(_LOG_EPS))


def behavior_log_reward(
    extrinsic_reward: torch.Tensor,
    beta_e_bn: float,
    beta_bn: float,
) -> torch.Tensor:
    """The Behavior Network terminal (log) reward, using the *true* reward only.

        r_BN(tau) = ( r_ext^{beta_e_BN} )^{beta_BN}

    With the paper's defaults ``beta_e_BN = beta_BN = 1.0`` this is simply the
    true extrinsic reward.  The Behavior Network never sees intrinsic rewards.

    Args:
        extrinsic_reward: True extrinsic reward ``r_ext`` per trajectory,
            shape ``(N,)`` (strictly positive).
        beta_e_bn: Exponent on the extrinsic reward for the Behavior Network.
        beta_bn: Outer exponent on the Behavior reward.

    Returns:
        ``log r_BN(tau)`` per trajectory, shape ``(N,)``.
    """
    ext = extrinsic_reward.clamp_min(_LOG_EPS)
    # log( (r^a)^b ) = a*b*log(r) -- computed directly for numerical stability.
    return beta_e_bn * beta_bn * torch.log(ext)

"""SA-GFN trainer: Algorithm 1 of Madan et al. (ICLR 2025).

This implements the Sibling Augmented GFlowNet training loop with a decoupled
dual-network architecture:

* the **Sibling Network (SN)** explores using the intrinsic-augmented reward, and
* the **Behavior Network (BN)** learns the *true* extrinsic reward distribution
  from both its own on-policy trajectories and *relabeled* SN trajectories.

One training iteration (Algorithm 1):

    (a) sample tau_SN from the Sibling Network;
    (b) compute the Sibling reward r_SN (Eq. 2) from extrinsic + intrinsic rewards;
    (c) update the Sibling Network with TB loss on (tau_SN, r_SN);
    (d) sample tau_BN from the Behavior Network;
    (e) relabel tau_SN with the *true extrinsic* reward;
    (f) combine tau_BN with relabeled tau_SN;
    (g) update the Behavior Network with TB loss using the true reward;
    (h) update the RND predictor on sampled states.

The Behavior Network never sees intrinsic rewards (step 5 of the spec): its
target distribution stays stationary while it still benefits from the Sibling
Network's exploratory, off-policy data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from gfn.containers import Trajectories
from gfn.gym.hypergrid import HyperGrid
from gfn.samplers import Sampler

from ..losses.tb import behavior_log_reward, sibling_log_reward, tb_loss
from ..models.gfn import build_gflownet, build_optimizer
from ..models.rnd import RND


@dataclass
class SAGFNConfig:
    """Hyperparameters for SA-GFN (HyperGrid defaults from the paper)."""

    # Environment.
    setting: str = "low_reward"  # "zero_reward" or "low_reward"
    ndim: int = 2
    height: int = 8
    R0: float = 1e-4
    R1: float = 1.0
    R2: float = 3.0

    # Reward exponents (paper HyperGrid values).
    beta_e_bn: float = 1.0
    beta_e_sn: float = 0.25
    beta_i: float = 1.0
    beta_sn: float = 1.0
    beta_bn: float = 1.0

    # RND.
    rnd_coef: float = 1e-3  # one of {5e-5,1e-5,5e-4,1e-4,5e-3,1e-3,5e-2,1e-2}
    rnd_hidden_dim: int = 256
    rnd_output_dim: int = 64
    rnd_n_layers: int = 2
    rnd_normalize: bool = True

    # Policies.
    hidden_dim: int = 256
    n_layers: int = 2
    shared_trunk: bool = True

    # Optimization.
    batch_size: int = 16
    lr: float = 0.001  # one of {0.001, 0.005, 0.01, 0.03}
    logz_lr_multiplier: float = 10.0
    n_iterations: int = 20000

    # Bookkeeping.
    seed: int = 0
    device: str = "cpu"
    eval_every: int = 100


@dataclass
class Metrics:
    """Container for training metrics over time."""

    steps: list[int] = field(default_factory=list)
    n_modes_found: list[int] = field(default_factory=list)
    l1_error: list[float] = field(default_factory=list)
    avg_terminal_reward: list[float] = field(default_factory=list)
    sn_loss: list[float] = field(default_factory=list)
    bn_loss: list[float] = field(default_factory=list)
    rnd_loss: list[float] = field(default_factory=list)


class SAGFNTrainer:
    """Implements the SA-GFN training loop for HyperGrid."""

    def __init__(self, env: HyperGrid, config: SAGFNConfig):
        self.env = env
        self.cfg = config
        self.device = torch.device(config.device)

        torch.manual_seed(config.seed)

        # --- Two independent TB GFlowNets: Behavior (BN) and Sibling (SN). ---
        self.bn = build_gflownet(
            env,
            hidden_dim=config.hidden_dim,
            n_layers=config.n_layers,
            shared_trunk=config.shared_trunk,
            device=config.device,
        )
        self.sn = build_gflownet(
            env,
            hidden_dim=config.hidden_dim,
            n_layers=config.n_layers,
            shared_trunk=config.shared_trunk,
            device=config.device,
        )

        # --- RND intrinsic-reward network (shared by the Sibling Network). ---
        self.rnd = RND(
            ndim=env.ndim,
            height=env.height,
            hidden_dim=config.rnd_hidden_dim,
            output_dim=config.rnd_output_dim,
            n_layers=config.rnd_n_layers,
            normalize=config.rnd_normalize,
            device=config.device,
        )

        # --- Optimizers (logZ gets 10x LR; RND predictor optimized separately). ---
        self.bn_optimizer = build_optimizer(
            self.bn, config.lr, config.logz_lr_multiplier
        )
        self.sn_optimizer = build_optimizer(
            self.sn, config.lr, config.logz_lr_multiplier
        )
        self.rnd_optimizer = torch.optim.Adam(
            self.rnd.predictor_parameters(), lr=config.lr
        )

        # torchgfn API: a Sampler wraps a forward-policy estimator and rolls out
        # complete trajectories from s0 to a terminal state.
        self.bn_sampler = Sampler(estimator=self.bn.pf)
        self.sn_sampler = Sampler(estimator=self.sn.pf)

        # --- Metric accumulators. ---
        self.metrics = Metrics()
        self.found_modes: set[int] = set()
        self.has_true_dist = bool(getattr(env, "store_all_states", False))
        if self.has_true_dist:
            # Cumulative visit counts over terminal states (for the L1 metric).
            self.visit_counts = torch.zeros(env.n_states, device=self.device)
            self._true_dist = env.true_dist().to(self.device)
        self.total_modes = env.n_modes  # may be None for huge grids

    # ------------------------------------------------------------------ #
    # Intrinsic-reward bookkeeping                                        #
    # ------------------------------------------------------------------ #
    def _valid_state_mask(self, traj: Trajectories) -> torch.Tensor:
        """Mask of "real" states in a trajectory tensor (exclude s0 and padding).

        ``traj.states.tensor`` has shape ``(T+1, N, ndim)`` and is padded with
        sink states (``-1``).  We exclude both the sink padding and the (shared)
        initial state ``s0`` when summing intrinsic rewards over a trajectory.
        """
        sink = traj.states.is_sink_state  # (T+1, N)
        init = traj.states.is_initial_state  # (T+1, N)
        return (~sink) & (~init)

    def _per_trajectory_intrinsic(self, traj: Trajectories) -> torch.Tensor:
        """Computes ``sum_t r_i_t`` per trajectory (coefficient-scaled).

        Returns a tensor of shape ``(N,)``.
        """
        raw = traj.states.tensor  # (T+1, N, ndim)
        valid = self._valid_state_mask(traj)  # (T+1, N)

        out = torch.zeros(raw.shape[:2], device=self.device)
        if valid.any():
            valid_states = raw[valid]  # (M, ndim)
            ir = self.rnd.intrinsic_reward(valid_states)  # (M,)
            out[valid] = ir.to(self.device)
        # Scale by the RND coefficient (intrinsic reward weight) then sum over t.
        return self.cfg.rnd_coef * out.sum(dim=0)  # (N,)

    def _sampled_states_for_rnd(self, traj: Trajectories) -> torch.Tensor:
        """Flat tensor of sampled (non-padding) states to train the predictor on."""
        raw = traj.states.tensor
        valid = self._valid_state_mask(traj)
        return raw[valid]  # (M, ndim)

    # ------------------------------------------------------------------ #
    # One SA-GFN training iteration (Algorithm 1)                         #
    # ------------------------------------------------------------------ #
    def step(self) -> dict[str, float]:
        cfg = self.cfg
        env = self.env

        # (a) Sample trajectories tau_SN from the Sibling Network.
        traj_sn = self.sn_sampler.sample_trajectories(
            env, n=cfg.batch_size, save_logprobs=False
        )

        # (b) Compute the Sibling reward r_SN (Eq. 2).
        ext_sn = env.reward(traj_sn.terminating_states).to(self.device)  # r_ext
        intrinsic_sum_sn = self._per_trajectory_intrinsic(traj_sn)  # sum_t r_i_t
        sn_log_rewards = sibling_log_reward(
            ext_sn,
            intrinsic_sum_sn,
            beta_e_sn=cfg.beta_e_sn,
            beta_i=cfg.beta_i,
            beta_sn=cfg.beta_sn,
        )

        # (c) Update the Sibling Network with TB loss on (tau_SN, r_SN).
        self.sn_optimizer.zero_grad()
        sn_loss = tb_loss(self.sn, env, traj_sn, log_rewards=sn_log_rewards)
        sn_loss.backward()
        self.sn_optimizer.step()

        # (d) Sample trajectories tau_BN from the Behavior Network.
        traj_bn = self.bn_sampler.sample_trajectories(
            env, n=cfg.batch_size, save_logprobs=False
        )

        # (e) Relabel tau_SN with the TRUE extrinsic reward (intrinsic discarded).
        # (f)+(g) Combine tau_BN with relabeled tau_SN and update the BN with the
        # true reward.  Because both batches have the same size, averaging the TB
        # loss over the two equal-size batches is identical to computing it over
        # the concatenated batch -- we use that here to avoid torchgfn's
        # variable-length ``extend`` recombination path.
        ext_bn = env.reward(traj_bn.terminating_states).to(self.device)
        bn_log_rewards_own = behavior_log_reward(
            ext_bn, beta_e_bn=cfg.beta_e_bn, beta_bn=cfg.beta_bn
        )
        bn_log_rewards_relabeled = behavior_log_reward(
            ext_sn, beta_e_bn=cfg.beta_e_bn, beta_bn=cfg.beta_bn
        )

        self.bn_optimizer.zero_grad()
        loss_bn_own = tb_loss(self.bn, env, traj_bn, log_rewards=bn_log_rewards_own)
        loss_bn_relabeled = tb_loss(
            self.bn, env, traj_sn, log_rewards=bn_log_rewards_relabeled
        )
        bn_loss = 0.5 * (loss_bn_own + loss_bn_relabeled)
        bn_loss.backward()
        self.bn_optimizer.step()

        # (h) Update the RND predictor using sampled (exploratory) states.
        rnd_states = self._sampled_states_for_rnd(traj_sn)
        self.rnd_optimizer.zero_grad()
        rnd_loss = self.rnd.predictor_loss(rnd_states)
        rnd_loss.backward()
        self.rnd_optimizer.step()

        # --- Metric bookkeeping (uses the just-sampled batches). ---
        self._update_mode_tracking(traj_bn, traj_sn)
        self._update_terminal_stats(traj_bn, ext_bn)

        return {
            "sn_loss": float(sn_loss.detach()),
            "bn_loss": float(bn_loss.detach()),
            "rnd_loss": float(rnd_loss.detach()),
            "avg_terminal_reward": float(ext_bn.mean()),
        }

    # ------------------------------------------------------------------ #
    # Metrics                                                            #
    # ------------------------------------------------------------------ #
    def _update_mode_tracking(
        self, traj_bn: Trajectories, traj_sn: Trajectories
    ) -> None:
        """Accumulate the set of distinct mode-states discovered so far.

        Modes are discovered by *either* network (exploration counts), so we
        union the mode states found in both batches' terminal states.
        """
        self.found_modes |= self.env.modes_found(traj_bn.terminating_states)
        self.found_modes |= self.env.modes_found(traj_sn.terminating_states)

    def _update_terminal_stats(
        self, traj_bn: Trajectories, ext_bn: torch.Tensor
    ) -> None:
        """Accumulate BN on-policy terminal-state visit counts for the L1 metric."""
        if not self.has_true_dist:
            return
        idx = self.env.get_terminating_states_indices(traj_bn.terminating_states)
        self.visit_counts.scatter_add_(
            0, idx.to(self.device), torch.ones_like(idx, dtype=torch.float)
        )

    def compute_l1_error(self) -> float | None:
        """L1 error between the empirical BN terminal distribution and the truth.

            L1 = sum_x | p_empirical(x) - p_true(x) |

        Returns ``None`` when the exact true distribution is unavailable
        (very large grids with ``store_all_states=False``).
        """
        if not self.has_true_dist:
            return None
        total = self.visit_counts.sum()
        if total <= 0:
            return None
        emp = self.visit_counts / total
        return float((emp - self._true_dist).abs().sum())

    def evaluate(self, step_idx: int, running: dict[str, float]) -> None:
        """Records metrics at the given step."""
        self.metrics.steps.append(step_idx)
        self.metrics.n_modes_found.append(len(self.found_modes))
        l1 = self.compute_l1_error()
        self.metrics.l1_error.append(float("nan") if l1 is None else l1)
        self.metrics.avg_terminal_reward.append(running["avg_terminal_reward"])
        self.metrics.sn_loss.append(running["sn_loss"])
        self.metrics.bn_loss.append(running["bn_loss"])
        self.metrics.rnd_loss.append(running["rnd_loss"])

    # ------------------------------------------------------------------ #
    # Training loop                                                       #
    # ------------------------------------------------------------------ #
    def train(self, n_iterations: int | None = None, verbose: bool = True) -> Metrics:
        n_iterations = n_iterations or self.cfg.n_iterations
        for it in range(1, n_iterations + 1):
            running = self.step()
            if it % self.cfg.eval_every == 0 or it == 1:
                self.evaluate(it, running)
                if verbose:
                    l1 = self.metrics.l1_error[-1]
                    print(
                        f"[{it:6d}] modes={len(self.found_modes)}"
                        + (f"/{self.total_modes}" if self.total_modes else "")
                        + f"  L1={l1:.3e}  avgR={running['avg_terminal_reward']:.4f}"
                        f"  SN={running['sn_loss']:.3e}  BN={running['bn_loss']:.3e}"
                        f"  RND={running['rnd_loss']:.3e}"
                    )
        return self.metrics

"""GFlowNet policy construction for SA-GFN.

SA-GFN trains two *independent* GFlowNets with identical architecture:

* the **Behavior Network (BN)** -- the main policy that learns the true
  extrinsic reward distribution, and
* the **Sibling Network (SN)** -- the exploratory policy trained with the
  intrinsic-augmented reward.

Each network is a Trajectory-Balance GFlowNet parameterized (as in the paper's
HyperGrid experiments) by a *shared trunk with multiple heads* for the forward
policy ``P_F`` and backward policy ``P_B``, plus a scalar ``log Z``.

All of the heavy lifting (estimators, samplers, the TB loss, the trajectory
container) is provided by torchgfn; this module just wires it together.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# torchgfn API surface used here:
from gfn.estimators import DiscretePolicyEstimator  # wraps a module into a policy
from gfn.gflownet.trajectory_balance import TBGFlowNet  # the TB objective
from gfn.gym.hypergrid import HyperGrid
from gfn.preprocessors import KHotPreprocessor  # state -> K-hot features
from gfn.utils.modules import MLP  # simple configurable MLP


class _SharedTrunk(nn.Module):
    """Shared MLP trunk feeding two heads: ``P_F`` logits and ``P_B`` logits.

    The paper uses "a shared network architecture with multiple heads to
    parameterize the GFlowNet parameters P_F, P_B, F".  For Trajectory Balance
    we only need ``P_F`` and ``P_B`` heads (the flow ``F`` is summarized by the
    scalar ``log Z``).
    """

    def __init__(self, input_dim: int, hidden_dim: int, n_actions: int, n_layers: int):
        super().__init__()
        trunk_layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 1):
            trunk_layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        self.trunk = nn.Sequential(*trunk_layers)
        # Forward policy: n_actions logits (ndim coordinate increments + exit).
        self.pf_head = nn.Linear(hidden_dim, n_actions)
        # Backward policy: n_actions - 1 logits (no exit action backwards).
        self.pb_head = nn.Linear(hidden_dim, n_actions - 1)

    def forward_pf(self, x: torch.Tensor) -> torch.Tensor:
        # KHotPreprocessor returns int64 features; cast to float for the MLP.
        return self.pf_head(self.trunk(x.float()))

    def forward_pb(self, x: torch.Tensor) -> torch.Tensor:
        return self.pb_head(self.trunk(x.float()))


class _PFModule(nn.Module):
    """Adapter exposing the trunk's forward-policy head as a standalone module."""

    def __init__(self, shared: _SharedTrunk):
        super().__init__()
        self.shared = shared

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared.forward_pf(x)


class _PBModule(nn.Module):
    """Adapter exposing the trunk's backward-policy head as a standalone module."""

    def __init__(self, shared: _SharedTrunk):
        super().__init__()
        self.shared = shared

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared.forward_pb(x)


def build_gflownet(
    env: HyperGrid,
    hidden_dim: int = 256,
    n_layers: int = 2,
    shared_trunk: bool = True,
    init_logZ: float = 0.0,
    device: str | torch.device = "cpu",
) -> TBGFlowNet:
    """Builds one Trajectory-Balance GFlowNet for the given HyperGrid env.

    Args:
        env: A torchgfn ``HyperGrid`` environment.
        hidden_dim: Hidden width of the policy network(s).
        n_layers: Number of hidden layers.
        shared_trunk: If True, ``P_F`` and ``P_B`` share a trunk with two heads
            (paper setup). If False, two independent MLPs are used.
        init_logZ: Initial value of the scalar ``log Z`` estimate.
        device: Torch device.

    Returns:
        A ``TBGFlowNet`` ready for sampling and loss computation.
    """
    # torchgfn API: KHotPreprocessor maps a discrete grid state to a K-hot
    # feature vector of width ndim*height.
    preprocessor = KHotPreprocessor(height=env.height, ndim=env.ndim)

    if shared_trunk:
        shared = _SharedTrunk(
            input_dim=preprocessor.output_dim,
            hidden_dim=hidden_dim,
            n_actions=env.n_actions,
            n_layers=n_layers,
        )
        pf_module: nn.Module = _PFModule(shared)
        pb_module: nn.Module = _PBModule(shared)
    else:
        pf_module = MLP(
            input_dim=preprocessor.output_dim,
            output_dim=env.n_actions,
            hidden_dim=hidden_dim,
            n_hidden_layers=n_layers,
        )
        pb_module = MLP(
            input_dim=preprocessor.output_dim,
            output_dim=env.n_actions - 1,
            hidden_dim=hidden_dim,
            n_hidden_layers=n_layers,
        )

    # torchgfn API: DiscretePolicyEstimator wraps a logits module + preprocessor
    # into a policy that yields action distributions over the (masked) actions.
    pf_estimator = DiscretePolicyEstimator(
        pf_module, env.n_actions, preprocessor=preprocessor, is_backward=False
    )
    pb_estimator = DiscretePolicyEstimator(
        pb_module, env.n_actions, preprocessor=preprocessor, is_backward=True
    )

    # torchgfn API: TBGFlowNet implements the Trajectory Balance objective
    # (Eq. 1 in the paper): Z * prod P_F = R * prod P_B.
    gflownet = TBGFlowNet(pf=pf_estimator, pb=pb_estimator, init_logZ=init_logZ)
    return gflownet.to(device)


def build_optimizer(
    gflownet: TBGFlowNet, lr: float, logz_lr_multiplier: float = 10.0
) -> torch.optim.Optimizer:
    """Builds an Adam optimizer with a separate, higher LR for ``log Z``.

    The paper sets the ``log Z`` learning rate to ``10x`` the policy LR.

    Args:
        gflownet: The TB GFlowNet whose parameters to optimize.
        lr: Learning rate for the ``P_F`` / ``P_B`` parameters.
        logz_lr_multiplier: Multiplier applied to ``lr`` for ``log Z``.

    Returns:
        An ``Adam`` optimizer with two parameter groups.
    """
    # torchgfn API: TBGFlowNet exposes pf_pb_parameters() and logz_parameters()
    # so we can give logZ its own (larger) learning rate.
    param_groups = [
        {"params": list(gflownet.pf_pb_parameters()), "lr": lr},
        {"params": list(gflownet.logz_parameters()), "lr": lr * logz_lr_multiplier},
    ]
    return torch.optim.Adam(param_groups)

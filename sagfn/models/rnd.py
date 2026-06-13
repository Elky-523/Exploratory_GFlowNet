"""Random Network Distillation (RND) intrinsic-reward module.

RND (Burda et al., 2018) is the intrinsic-reward method used by SA-GFN
(Madan et al., ICLR 2025).  It consists of:

* a *fixed*, randomly-initialized **target** network ``phi_bar(s)``, and
* a *trainable* **predictor** network ``phi(s)``.

The intrinsic reward of a state is the squared prediction error

    r_i(s) = || phi_bar(s) - phi(s) ||^2 ,

which is large for novel states (the predictor has not yet learned to imitate
the target there) and shrinks as the predictor is trained on visited states.
The predictor is trained by minimizing exactly this quantity (the RND loss).

This module is environment-agnostic: it takes *raw integer* HyperGrid states of
shape ``(..., ndim)`` and one-hot encodes them internally (the same K-hot
encoding that torchgfn's ``KHotPreprocessor`` uses), so it does not depend on
torchgfn ``States`` objects and can be reused for other discrete domains.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RunningMeanStd:
    """Tracks a running mean/variance for intrinsic-reward normalization.

    Standard RND normalizes intrinsic rewards by their running standard
    deviation so that their scale stays stable as the predictor improves.
    """

    def __init__(self, epsilon: float = 1e-8, device: str | torch.device = "cpu"):
        self.mean = torch.zeros((), device=device)
        self.var = torch.ones((), device=device)
        self.count = epsilon

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().flatten()
        if x.numel() == 0:
            return
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = x.numel()

        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + 1e-8)


def _mlp(input_dim: int, hidden_dim: int, output_dim: int, n_layers: int) -> nn.Module:
    layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers += [nn.Linear(hidden_dim, output_dim)]
    return nn.Sequential(*layers)


class RND(nn.Module):
    """Random Network Distillation intrinsic-reward model for HyperGrid.

    Args:
        ndim: Grid dimensionality (number of coordinates per state).
        height: Grid side length (used for the one-hot encoding width).
        hidden_dim: Hidden width of both target and predictor MLPs.
        output_dim: Embedding dimensionality (length of ``phi``/``phi_bar``).
        n_layers: Number of hidden layers in each MLP.
        normalize: If True, intrinsic rewards are divided by their running std.
        device: Torch device.
    """

    def __init__(
        self,
        ndim: int,
        height: int,
        hidden_dim: int = 256,
        output_dim: int = 64,
        n_layers: int = 2,
        normalize: bool = True,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.ndim = ndim
        self.height = height
        self.input_dim = ndim * height

        # phi_bar: fixed random target network (never trained).
        self.target = _mlp(self.input_dim, hidden_dim, output_dim, n_layers)
        # phi: trainable predictor network.
        self.predictor = _mlp(self.input_dim, hidden_dim, output_dim, n_layers)

        # Freeze the target network: it stays at its random initialization.
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.normalize = normalize
        self.rms = RunningMeanStd(device=device)
        self.to(device)

    def _encode(self, states: torch.Tensor) -> torch.Tensor:
        """K-hot encodes raw integer states ``(..., ndim)`` -> ``(..., ndim*height)``.

        This matches torchgfn's ``KHotPreprocessor`` encoding (a concatenation of
        per-coordinate one-hot vectors), so RND sees the same state features as
        the GFlowNet policies.
        """
        states = states.long()
        onehot = F.one_hot(states, num_classes=self.height)  # (..., ndim, height)
        return onehot.flatten(start_dim=-2).float()  # (..., ndim*height)

    def _sq_error(self, states: torch.Tensor) -> torch.Tensor:
        """Per-state squared error ``||phi_bar(s) - phi(s)||^2`` -> shape ``(...,)``."""
        x = self._encode(states)
        target = self.target(x)
        pred = self.predictor(x)
        return ((target - pred) ** 2).sum(dim=-1)

    @torch.no_grad()
    def intrinsic_reward(self, states: torch.Tensor) -> torch.Tensor:
        """Computes the (optionally normalized) intrinsic reward for states.

        Args:
            states: Raw integer states of shape ``(..., ndim)``.

        Returns:
            Non-negative intrinsic rewards of shape ``(...,)``.
        """
        err = self._sq_error(states)
        if self.normalize:
            self.rms.update(err)
            err = err / self.rms.std
        return err

    def predictor_loss(self, states: torch.Tensor) -> torch.Tensor:
        """RND training loss for the predictor: mean ``||phi_bar(s) - phi(s)||^2``.

        Only the predictor receives gradients (the target is frozen).

        Args:
            states: Raw integer states of shape ``(..., ndim)`` (sampled states).

        Returns:
            Scalar loss tensor.
        """
        return self._sq_error(states).mean()

    def predictor_parameters(self):
        """Parameters to be optimized (the predictor only)."""
        return self.predictor.parameters()

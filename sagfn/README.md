# SA-GFN: Sibling Augmented GFlowNets (HyperGrid)

A clean, runnable PyTorch / [torchgfn](https://github.com/GFNOrg/torchgfn)
implementation of **Sibling Augmented Generative Flow Networks (SA-GFN)** from

> Kanika Madan, Alex Lamb, Emmanuel Bengio, Glen Berseth, Yoshua Bengio.
> *Towards Improving Exploration Through Sibling Augmented GFlowNets.* ICLR 2025.

This repository implements the **HyperGrid** experiments (paper Section 5.1) and
is structured so the same trainer/loss/RND code can be reused for bit-sequence
and molecule tasks (see [Extending to other domains](#extending-to-other-domains)).

## What SA-GFN does

SA-GFN uses a **decoupled dual-network architecture** to separate *exploration*
from *learning*:

| Network | Role | Trained on |
| --- | --- | --- |
| **Sibling Network (SN)** | exploratory policy | intrinsic-augmented reward `r_SN` (Eq. 2) |
| **Behavior Network (BN)** | the policy we keep | the **true extrinsic** reward only |

Intrinsic rewards come from **Random Network Distillation (RND)**: a fixed random
target `phi_bar(s)` and a trainable predictor `phi(s)`, with
`r_i(s) = ||phi_bar(s) - phi(s)||^2`.

The Behavior Network is trained off-policy on **both** its own trajectories and
the Sibling Network's trajectories **relabeled with the true reward**. This keeps
the BN's target distribution stationary (it never chases the moving intrinsic
reward) while still benefiting from the SN's exploration — this is the paper's
core idea, laid out in Algorithm 1.

### Training loop (Algorithm 1), per iteration

1. Sample `tau_SN` from the Sibling Network.
2. Compute the Sibling reward
   `r_SN = (r_ext^{beta_e_SN} + (sum_t r_i_t)^{beta_i})^{beta_SN}`  (Eq. 2).
3. Update the Sibling Network (TB loss on `tau_SN`, `r_SN`).
4. Sample `tau_BN` from the Behavior Network.
5. Relabel `tau_SN` with the true extrinsic reward.
6. Combine `tau_BN` with the relabeled `tau_SN`.
7. Update the Behavior Network (TB loss with the true reward).
8. Update the RND predictor on sampled states.

## Installation

```bash
# (recommended) fresh environment
python -m venv .venv && source .venv/bin/activate

# install dependencies
pip install -r sagfn/requirements.txt
# or directly:
pip install torchgfn>=2.4.1 torch pyyaml matplotlib
```

## Minimal run

```bash
# from the repository root
python -m sagfn.train_sagfn_hypergrid --config sagfn/configs/hypergrid.yaml
```

A short sanity run that finishes in seconds:

```bash
python -m sagfn.train_sagfn_hypergrid \
    --config sagfn/configs/hypergrid.yaml \
    --n_iterations 300 --eval_every 50 --plot
```

Any config field can be overridden on the command line, e.g. switch reward
setting / grid size / RND coefficient / learning rate:

```bash
python -m sagfn.train_sagfn_hypergrid \
    --setting zero_reward --ndim 2 --height 32 \
    --rnd_coef 1e-3 --lr 0.001 --n_iterations 20000 --plot
```

Outputs (`runs/sagfn_hypergrid/` by default):
- `metrics.json` — per-eval metrics over training.
- `metrics.png`  — plots of discovered modes, L1 error, and average reward
  (with `--plot`).

## Reward settings (paper Section 5.1)

* **`zero_reward`** — Sparse HyperGrid with zero rewards (Section 5.1.1): reward
  `+1` at a sparse set of corners, `0` elsewhere. (torchgfn's `sparse` reward,
  i.e. the GAFN reward of Pan et al., 2022.)
* **`low_reward`** — Sparse HyperGrid with hard-to-explore rewards
  (Section 5.1.2): high-reward modes at the `2^d` corners with very low reward
  `R0` in the bulk. Paper uses `(R0=1e-4, R1=1.0, R2=3.0)` and the harder
  `(R0=1e-5, ...)`. (torchgfn's `original` reward, i.e. Malkin et al., 2022.)

## Metrics

* **Number of discovered modes** — distinct mode-states found by *either*
  network so far (exploration counts), via `env.modes_found`.
* **L1 error** — `sum_x |p_empirical(x) - p_true(x)|` between the Behavior
  Network's empirical terminal distribution and the exact reward distribution
  (available when the grid is small enough to enumerate, `store_all_states`).
* **Average terminal reward** — mean true reward of the Behavior Network's
  sampled terminal states.

## Hyperparameters (paper HyperGrid defaults)

| Name | Value | Notes |
| --- | --- | --- |
| `beta_e_bn` | 1.0 | extrinsic exponent, Behavior Network |
| `beta_e_sn` | 0.25 | extrinsic exponent, Sibling Network (HyperGrid) |
| `beta_i` | 1.0 | intrinsic (summed) exponent |
| `beta_sn` | 1.0 | outer exponent, Sibling reward |
| `beta_bn` | 1.0 | outer exponent, Behavior reward |
| `rnd_coef` | one of `{5e-5, 1e-5, 5e-4, 1e-4, 5e-3, 1e-3, 5e-2, 1e-2}` | intrinsic reward weight |
| `batch_size` | 16 | |
| `lr` | one of `{0.001, 0.005, 0.01, 0.03}` | policy LR (Adam) |
| `logz_lr_multiplier` | 10.0 | `logZ` LR = 10× policy LR |
| `n_iterations` | 20000 | |

## Project layout

```
sagfn/
  envs/hypergrid.py            # HyperGrid factory (zero_reward / low_reward)
  models/gfn.py                # TB GFlowNet (shared trunk + P_F/P_B heads) + optimizer
  models/rnd.py                # Random Network Distillation intrinsic reward
  losses/tb.py                 # TB loss wrapper + SA-GFN reward shaping (Eq. 1, Eq. 2)
  trainers/sagfn_trainer.py    # Algorithm 1 training loop + metrics
  configs/hypergrid.yaml       # hyperparameters
  train_sagfn_hypergrid.py     # CLI entry point
  requirements.txt
  README.md
```

### Where torchgfn is used

* `gfn.gym.hypergrid.HyperGrid` — the environment (DAG, masks, `reward`,
  `log_reward`, `true_dist`, `modes_found`, canonical state indices).
* `gfn.preprocessors.KHotPreprocessor` — state → K-hot features.
* `gfn.estimators.DiscretePolicyEstimator` — wraps a logits module into a policy.
* `gfn.gflownet.trajectory_balance.TBGFlowNet` — the Trajectory Balance objective.
  Its `loss(..., log_rewards=...)` argument (added with SA-GFN in mind) lets us
  feed custom Sibling / relabeled rewards.
* `gfn.samplers.Sampler` — rolls out complete trajectories.
* `gfn.containers.Trajectories` — the trajectory batch (states, terminal states,
  `log_rewards`).

> Implementation note: Algorithm 1 step 6 combines `tau_BN` with the relabeled
> `tau_SN` into one batch for the BN update. Because both batches are the same
> size, we average the (mean-reduced) TB loss over the two equal-size batches,
> which is identical to computing it over the concatenated batch, and avoids a
> brittle variable-length trajectory-concatenation path in torchgfn.

## Extending to other domains

The SA-GFN machinery — the trainer (`trainers/sagfn_trainer.py`), the reward
shaping (`losses/tb.py`), and the dual-network/optimizer wiring
(`models/gfn.py`) — is **domain-agnostic** and depends only on the torchgfn
`Env` / `Sampler` / `Trajectories` / TB interfaces. Only three things are
HyperGrid-specific and must be swapped per domain:

1. **The environment** (`envs/`): provides the DAG, `reward`/`log_reward`, and
   (optionally) `modes_found` / `true_dist`.
2. **The policy network architecture** (`models/gfn.py`): currently an MLP over
   K-hot features.
3. **The RND state encoding** (`models/rnd.py`): currently a K-hot encoder.

### Bit-sequence task (paper Section 5.2)

- **Env**: use torchgfn's `gfn.gym.bitSequence.BitSequence` (autoregressive
  generation of a length-`n=120` binary string, adding a `k`-bit token per step;
  vocabulary `2^k`, reward `R(x) = exp(-min_{y in M} edit_distance(x, y))`).
- **Policy**: swap the MLP for a **Transformer** sequence model
  (`gfn.utils.modules.TransformerDiscreteSequenceModel` /
  `AutoregressiveDiscreteSequenceModel`) — the paper uses a 3-layer, 64-dim,
  8-head Transformer.
- **RND encoding**: replace the K-hot encoder with a token-sequence encoder
  (embedding + pooling, or reuse the policy's encoder) so RND consumes partial
  sequences.
- **Hyperparameters**: the paper uses `beta_e_BN=1.0, beta_e_SN=1.0,
  beta_SN=3.0, beta_BN=3.0, beta_i=1.0`, 50000 iterations. Set these via config —
  no trainer changes needed.
- **Metrics**: number of modes found, speed of mode discovery, and the Spearman
  correlation between `p(x) = F(x)/Z` and `R(x)` on a held-out test set.

### Small-molecule generation (paper Section 5.3)

- **Env**: the fragment-based sEH-binder generation environment from Bengio et
  al. (2021a) (large state space ~`10^16`, 100–2000 actions per state). This is a
  graph-building env; torchgfn provides graph environments/estimators
  (`gfn.gym.graph_building`, `DiscreteGraphPolicyEstimator`).
- **Objective**: the paper uses the **Flow Matching** objective here instead of
  TB. Swap `TBGFlowNet` for `gfn.gflownet.flow_matching.FMGFlowNet`; the SA-GFN
  reward-shaping in `losses/tb.py` (Eq. 2) and the relabeling logic in the
  trainer are objective-independent and carry over. (FM operates on states/edges,
  so the per-trajectory reward bookkeeping moves to terminal states accordingly.)
- **RND encoding**: encode molecular graphs (e.g. a GNN embedding) instead of
  K-hot vectors.
- **Metrics**: average reward of the top-10 unique molecules and Tanimoto
  similarity (diversity) of the top-`k` generated molecules.

In all three cases the **core SA-GFN loop is unchanged**: sample with the Sibling
Network, shape the intrinsic-augmented reward, update the Sibling Network, sample
with the Behavior Network, relabel the Sibling trajectories with the true reward,
update the Behavior Network on the combined data, and update the RND predictor.
```

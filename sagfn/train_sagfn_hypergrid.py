"""Entry point: train SA-GFN on a HyperGrid environment.

Usage
-----
Minimal run (uses sagfn/configs/hypergrid.yaml):

    python -m sagfn.train_sagfn_hypergrid --config sagfn/configs/hypergrid.yaml

Override any config field on the command line, e.g.:

    python -m sagfn.train_sagfn_hypergrid --setting zero_reward --height 32 \
        --n_iterations 5000 --rnd_coef 1e-3 --lr 0.001 --plot

The script builds the environment, the Behavior + Sibling GFlowNets, the RND
intrinsic-reward network, runs the SA-GFN training loop, prints metrics, and
(optionally) saves metric plots and a JSON dump of the metrics.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

from .envs.hypergrid import make_hypergrid_env
from .trainers.sagfn_trainer import SAGFNConfig, SAGFNTrainer


def load_yaml(path: str) -> dict:
    """Loads a YAML config, falling back to a tiny parser if PyYAML is absent."""
    try:
        import yaml  # type: ignore

        with open(path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        return _minimal_yaml(path)


def _minimal_yaml(path: str) -> dict:
    """Very small YAML subset parser (``key: value`` lines, ``#`` comments).

    Sufficient for the flat config in ``configs/hypergrid.yaml`` when PyYAML is
    not installed.
    """
    out: dict = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip(), val.strip()
            if val == "":
                continue
            low = val.lower()
            if low in ("true", "false"):
                out[key] = low == "true"
            else:
                try:
                    out[key] = int(val)
                except ValueError:
                    try:
                        out[key] = float(val)
                    except ValueError:
                        out[key] = val
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train SA-GFN on HyperGrid.")
    p.add_argument("--config", type=str, default=None, help="Path to a YAML config.")
    # Every SAGFNConfig field is exposed as an optional CLI override. Field types
    # are resolved by name (annotations are strings under
    # ``from __future__ import annotations``).
    bool_fields = {"shared_trunk", "rnd_normalize"}
    str_fields = {"setting", "device"}
    int_fields = {
        "ndim", "height", "batch_size", "n_iterations", "seed", "eval_every",
        "hidden_dim", "n_layers", "rnd_hidden_dim", "rnd_output_dim",
        "rnd_n_layers",
    }
    for f in dataclasses.fields(SAGFNConfig):
        if f.name in bool_fields:
            p.add_argument(f"--{f.name}", type=_str2bool, default=None)
        elif f.name in str_fields:
            p.add_argument(f"--{f.name}", type=str, default=None)
        elif f.name in int_fields:
            p.add_argument(f"--{f.name}", type=int, default=None)
        else:
            p.add_argument(f"--{f.name}", type=float, default=None)
    p.add_argument("--plot", action="store_true", help="Save metric plots.")
    p.add_argument("--outdir", type=str, default="runs/sagfn_hypergrid")
    p.add_argument("--quiet", action="store_true")
    return p


def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y")


def make_config(args: argparse.Namespace) -> SAGFNConfig:
    cfg_dict: dict = {}
    if args.config:
        cfg_dict.update(load_yaml(args.config))
    # CLI overrides (only those explicitly provided).
    for f in dataclasses.fields(SAGFNConfig):
        val = getattr(args, f.name, None)
        if val is not None:
            cfg_dict[f.name] = val
    # Keep only recognized fields.
    valid = {f.name for f in dataclasses.fields(SAGFNConfig)}
    cfg_dict = {k: v for k, v in cfg_dict.items() if k in valid}
    return SAGFNConfig(**cfg_dict)


def maybe_plot(metrics, outdir: str) -> None:
    """Saves metric-vs-step plots if matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plots.")
        return

    os.makedirs(outdir, exist_ok=True)
    panels = [
        ("n_modes_found", "Number of discovered modes", False),
        ("l1_error", "L1 error (empirical vs true)", True),
        ("avg_terminal_reward", "Average terminal reward", False),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (attr, title, logy) in zip(axes, panels):
        ax.plot(metrics.steps, getattr(metrics, attr))
        ax.set_title(title)
        ax.set_xlabel("training step")
        if logy:
            ax.set_yscale("log")
    fig.tight_layout()
    path = os.path.join(outdir, "metrics.png")
    fig.savefig(path, dpi=120)
    print(f"Saved plot to {path}")


def main() -> None:
    args = build_arg_parser().parse_args()
    config = make_config(args)
    print("Config:", dataclasses.asdict(config))

    env = make_hypergrid_env(
        setting=config.setting,
        ndim=config.ndim,
        height=config.height,
        R0=config.R0,
        R1=config.R1,
        R2=config.R2,
        device=config.device,
    )
    trainer = SAGFNTrainer(env, config)
    metrics = trainer.train(verbose=not args.quiet)

    os.makedirs(args.outdir, exist_ok=True)
    metrics_path = os.path.join(args.outdir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(dataclasses.asdict(metrics), f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    if args.plot:
        maybe_plot(metrics, args.outdir)


if __name__ == "__main__":
    main()

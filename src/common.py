"""Shared helpers used by both agents: config loading, seeding and logging."""

import argparse
import csv
import json
import os
import random

import numpy as np
import torch
import yaml


def str2bool(v):
    """Lets flags be written as --flag true / --flag false on the command line."""
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y")


def int_list(v):
    """Parses '100000,250000,500000' into [100000, 250000, 500000]."""
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    return [int(x) for x in str(v).split(",") if x.strip()]


def parse_args_with_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse arguments in three layers: script defaults < YAML config < command line.

    So `--config configs/dqn_baseline.yaml --total_timesteps 5000` uses the YAML
    file but overrides the number of steps (handy for quick tests).
    """
    parser.add_argument("--config", type=str, default=None,
                        help="YAML file whose keys override the defaults")
    pre, _ = parser.parse_known_args()
    if pre.config:
        with open(pre.config) as f:
            cfg = yaml.safe_load(f) or {}
        valid = {a.dest for a in parser._actions}
        unknown = set(cfg) - valid
        if unknown:
            raise ValueError(f"Unknown keys in {pre.config}: {sorted(unknown)}")
        parser.set_defaults(**cfg)
    return parser.parse_args()


def seed_everything(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = deterministic


class RunLogger:
    """Writes metrics to CSV files (easy to plot later) and to TensorBoard (live view).

    Each "stream" (e.g. 'episodes', 'train') becomes its own CSV file inside
    the run folder:  <out_dir>/<exp_name>_seed<seed>/<stream>.csv
    """

    def __init__(self, args):
        self.run_dir = os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}")
        self.ckpt_dir = os.path.join(self.run_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

        self._files, self._writers = {}, {}
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(os.path.join(self.run_dir, "tb"))
        except Exception:  # TensorBoard is optional
            self.tb = None

    def log(self, stream: str, step: int, metrics: dict):
        row = {"global_step": step, **metrics}
        if stream not in self._writers:
            f = open(os.path.join(self.run_dir, f"{stream}.csv"), "w", newline="")
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            self._files[stream], self._writers[stream] = f, w
        self._writers[stream].writerow(row)
        self._files[stream].flush()
        if self.tb is not None:
            for k, v in metrics.items():
                if v is not None and np.isfinite(v):
                    self.tb.add_scalar(f"{stream}/{k}", v, step)

    def close(self):
        for f in self._files.values():
            f.close()
        if self.tb is not None:
            self.tb.close()

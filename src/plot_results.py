"""Turns the CSV logs in runs/ into the figures and summary table used in the README and report.

    python src/plot_results.py                 # reads runs/, writes results/plots/ + results/summary.md
    python src/plot_results.py --runs_dir runs --out_dir results

Works whether a run was unzipped as runs/<name>/ or runs/<name>/<name>/.
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colour-blind-checked categorical palette, used in a fixed order (never cycled).
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "axes.prop_cycle": matplotlib.cycler(color=C),
})


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def find_runs(runs_dir):
    runs = {}
    for cfg in glob.glob(os.path.join(runs_dir, "**", "config.json"), recursive=True):
        d = os.path.dirname(cfg)
        name = json.load(open(cfg))["exp_name"]
        if "smoke" in name or "smoke" in d:  # quick test runs never go into figures or tables
            continue
        runs[name] = {
            "dir": d,
            "episodes": pd.read_csv(os.path.join(d, "episodes.csv")),
            "train": pd.read_csv(os.path.join(d, "train.csv")),
            "config": json.load(open(cfg)),
        }
    return runs


def smooth_episodes(ep, window):
    """Rolling mean (and std) of episode return, indexed by environment step."""
    r = ep["episode_return"].rolling(window, min_periods=max(1, window // 4))
    return ep["global_step"].values, r.mean().values, r.std().values


def ksteps(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k"))
    ax.set_xlabel("environment steps")


def plot_return(ax, runs, names, labels, window, title):
    for i, (n, lbl) in enumerate(zip(names, labels)):
        x, m, s = smooth_episodes(runs[n]["episodes"], window)
        ax.plot(x, m, color=C[i], label=lbl)
    ax.set_title(title, loc="left")
    ax.set_ylabel(f"episode return (rolling mean of {window})")
    ksteps(ax)


def plot_metric(ax, runs, names, labels, col, title, ylabel, log=False, smooth=1):
    for i, (n, lbl) in enumerate(zip(names, labels)):
        tr = runs[n]["train"].dropna(subset=[col])
        y = tr[col].rolling(smooth, min_periods=1).mean() if smooth > 1 else tr[col]
        ax.plot(tr["global_step"], y, color=C[i], label=lbl)
    if log:
        ax.set_yscale("log")
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ksteps(ax)


def legend_top(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), fontsize=10)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_dqn_target(runs, out):
    names = ["dqn_baseline", "dqn_target_fast", "dqn_target_slow"]
    labels = ["baseline (every 1,000 steps)", "fast (every 100)", "slow (every 10,000)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    plot_return(axes[0], runs, names, labels, 50, "Breakout score")
    plot_metric(axes[1], runs, names, labels, "q_heldout_mean", "Q-value on 512 fixed states",
                "mean max-Q")
    plot_metric(axes[2], runs, names, labels, "td_loss", "TD loss (Huber)", "loss (rolling mean of 10 logs)",
                smooth=10)
    legend_top(fig, axes[0])
    fig.suptitle("DQN · target-network update frequency", x=0.01, ha="left", y=1.08,
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dqn_target_update.png"), bbox_inches="tight")
    plt.close(fig)


def fig_dqn_eps(runs, out):
    names = ["dqn_baseline", "dqn_eps_aggressive", "dqn_eps_slow"]
    labels = ["baseline (linear, 10%)", "aggressive (exponential, 5%)", "slow (linear, 50%)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    plot_return(axes[0], runs, names, labels, 50, "Breakout score")
    # exact schedule from each run's config (same formula as dqn_breakout.epsilon_at)
    for i, (n, lbl) in enumerate(zip(names, labels)):
        c = runs[n]["config"]
        t = np.linspace(0, c["total_timesteps"], 2000)
        decay = max(1, c["eps_decay_fraction"] * c["total_timesteps"])
        if c["eps_schedule"] == "linear":
            eps = c["eps_start"] + np.minimum(t / decay, 1) * (c["eps_end"] - c["eps_start"])
        else:
            eps = c["eps_end"] + (c["eps_start"] - c["eps_end"]) * np.exp(-5 * t / decay)
        axes[1].plot(t, eps, color=C[i], label=lbl)
    axes[1].set_title("Exploration rate ε", loc="left")
    axes[1].set_ylabel("ε (chance of a random action)")
    ksteps(axes[1])
    plot_metric(axes[2], runs, names, labels, "q_heldout_mean", "Q-value on 512 fixed states", "mean max-Q")
    legend_top(fig, axes[0])
    fig.suptitle("DQN · exploration schedule", x=0.01, ha="left", y=1.08,
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dqn_exploration.png"), bbox_inches="tight")
    plt.close(fig)


def fig_ppo(runs, out, names, labels, fname, title, row=False):
    """2x2 grid for the README; row=True gives a 1x4 strip that fits a two-column paper."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4)) if row else plt.subplots(2, 2, figsize=(13, 8.4))
    axes = axes.ravel()
    plot_return(axes[0], runs, names, labels, 20, "BipedalWalker return")
    axes[0].axhline(300, color=INK2, lw=1, ls="--")
    axes[0].text(5e3, 300, " solved = 300", color=INK2, va="bottom", fontsize=9)
    plot_metric(axes[1], runs, names, labels, "approx_kl", "Approx. KL per update (log)",
                "KL(old ‖ new)", log=True)
    plot_metric(axes[2], runs, names, labels, "entropy", "Policy entropy", "entropy (nats)")
    plot_metric(axes[3], runs, names, labels, "value_loss", "Value loss (log)", "MSE on scaled returns",
                log=True, smooth=5)
    legend_top(fig, axes[0])
    fig.suptitle(title, x=0.01, ha="left", y=1.1 if row else 1.05, fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname), bbox_inches="tight")
    plt.close(fig)


def fig_dqn_vs_ppo(runs, out):
    """Puts both baselines on a common scale: 0 = untrained agent, 1 = the run's best smoothed level."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, (n, lbl, w) in enumerate([("dqn_baseline", "DQN · Breakout", 50), ("ppo_baseline", "PPO · BipedalWalker", 20)]):
        ep = runs[n]["episodes"]
        x, m, s = smooth_episodes(ep, w)
        start = ep["episode_return"].iloc[:w].mean()
        best = np.nanmax(m)
        norm = (m - start) / (best - start)
        axes[0].plot(x, norm, color=C[i], label=lbl)
        # coefficient of variation: rolling std / |rolling mean|, over the second half of training
        cv = s / np.maximum(np.abs(m), 1e-8)
        mask = x > x.max() * 0.3
        axes[1].plot(x[mask], cv[mask], color=C[i], label=lbl)
    axes[0].set_title("Learning progress (normalised)", loc="left")
    axes[0].set_ylabel("0 = untrained, 1 = best level reached")
    axes[1].set_title("Episode-to-episode noise: std ÷ mean (rolling)", loc="left")
    axes[1].set_ylabel("coefficient of variation")
    for ax in axes:
        ksteps(ax)
    legend_top(fig, axes[0])
    fig.suptitle("DQN vs. PPO · sample efficiency and stability (baselines)", x=0.01, ha="left", y=1.08,
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dqn_vs_ppo.png"), bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Summary table
# ----------------------------------------------------------------------------
def summary(runs, out_dir):
    rows = []
    for n in sorted(runs):
        ep, tr = runs[n]["episodes"], runs[n]["train"]
        r = ep["episode_return"]
        row = {"experiment": n, "episodes": len(ep),
               "final return (last 50 ep, mean ± std)": f"{r.tail(50).mean():.1f} ± {r.tail(50).std():.1f}",
               "best episode": f"{r.max():.0f}"}
        if n.startswith("dqn"):
            row["key diagnostic"] = (f"Q(held-out) end {tr['q_heldout_mean'].iloc[-1]:.2f}, "
                                     f"TD loss end {tr['td_loss'].tail(20).mean():.4f}")
        else:
            row["key diagnostic"] = (f"mean KL {tr['approx_kl'].mean():.4f} (max {tr['approx_kl'].max():.3f}), "
                                     f"entropy end {tr['entropy'].iloc[-1]:.2f}, "
                                     f"falls in last 50: {int(ep['fell'].tail(50).sum())}")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for _, row in df.iterrows():
            f.write("| " + " | ".join(str(v) for v in row.values) + " |\n")
    print(df.to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out_dir", default="results")
    a = p.parse_args()
    plots = os.path.join(a.out_dir, "plots")
    os.makedirs(plots, exist_ok=True)
    runs = find_runs(a.runs_dir)
    print("found runs:", ", ".join(sorted(runs)))

    fig_dqn_target(runs, plots)
    fig_dqn_eps(runs, plots)
    fig_ppo(runs, plots, ["ppo_baseline", "ppo_clip_tight", "ppo_clip_loose", "ppo_clip_none"],
            ["baseline (ε = 0.2)", "tight (ε = 0.1)", "loose (ε = 0.4)", "no clipping"],
            "ppo_clipping.png", "PPO · clipping range ε")
    fig_ppo(runs, plots, ["ppo_baseline", "ppo_gae_099", "ppo_gae_090"],
            ["baseline (λ = 0.95)", "long horizon (λ = 0.99)", "short horizon (λ = 0.90)"],
            "ppo_gae_lambda.png", "PPO · GAE λ (advantage horizon)")
    # one-row versions for the two-column report
    fig_ppo(runs, plots, ["ppo_baseline", "ppo_clip_tight", "ppo_clip_loose", "ppo_clip_none"],
            ["baseline (ε = 0.2)", "tight (ε = 0.1)", "loose (ε = 0.4)", "no clipping"],
            "ppo_clipping_row.png", "PPO · clipping range ε", row=True)
    fig_ppo(runs, plots, ["ppo_baseline", "ppo_gae_099", "ppo_gae_090"],
            ["baseline (λ = 0.95)", "long horizon (λ = 0.99)", "short horizon (λ = 0.90)"],
            "ppo_gae_lambda_row.png", "PPO · GAE λ (advantage horizon)", row=True)
    fig_dqn_vs_ppo(runs, plots)
    summary(runs, a.out_dir)
    print("figures written to", plots)


if __name__ == "__main__":
    main()

# dqn-vs-ppo-arena

**Value-based vs. policy-gradient RL:** a DQN learns to play Atari *Breakout* and a PPO agent learns to walk in *BipedalWalker-v3*, with ablations, diagnostics and gameplay videos.

<!-- TODO: hero GIFs side by side once trained -->
| DQN · Breakout | PPO · BipedalWalker |
|:---:|:---:|
| _coming soon_ | _coming soon_ |

---

## Overview

Two very different reinforcement-learning problems, two very different algorithms:

| | **DQN on Breakout** | **PPO on BipedalWalker** |
|---|---|---|
| Algorithm family | Value-based (Q-learning) | Policy-gradient (actor-critic) |
| Observations | Game frames (grayscale, 84×84, 4 stacked) | 24-dim sensor vector (hull angle, speed, LIDAR) |
| Actions | Discrete: NOOP, FIRE, RIGHT, LEFT | Continuous: 4 joint torques |
| Stabilizer | Replay buffer + target network | Clipped surrogate objective + GAE |
| Behaviour learned | Fast "twitch" reactions | Smooth, coordinated motor control |

## Experiments

### DQN · Breakout (≥ 500k steps each)
| Run | What changes | Question |
|---|---|---|
| `dqn_baseline` | — | Reference run |
| `dqn_target_fast` / `dqn_target_slow` | Target-network update every 100 vs. 10,000 steps | How stable are the Q-values? |
| `dqn_eps_aggressive` / `dqn_eps_slow` | ε-decay: exponential over 5% vs. linear over 50% of training | How does early exploration shape brick-clearing strategy? |

Logged: episodic return, average Q-value (on a batch and on a fixed set of held-out states), TD-loss.

### PPO · BipedalWalker (≥ 500k steps each)
| Run | What changes | Question |
|---|---|---|
| `ppo_baseline` | — | Reference run |
| `ppo_clip_tight` / `ppo_clip_loose` / `ppo_clip_none` | Clip range ε: 0.1 vs. 0.4 vs. no clipping | Policy collapse? Jerky gait? |
| `ppo_gae_099` / `ppo_gae_090` | GAE λ (0.99 vs 0.90) | Long-horizon credit vs. low variance |

Logged: episodic reward, approximate KL, value loss, policy entropy (plus clip fraction, explained variance, action std).

## Results

<!-- TODO: learning curves, ablation plots, "watch it learn" GIFs, Q-value / joint-torque overlays -->
_Coming soon._

## Project structure

```
dqn-vs-ppo-arena/
├── configs/        # one config per experiment
├── src/            # DQN + PPO implementations, video and plotting scripts
├── notebooks/      # kaggle_runner.ipynb: runs one experiment on Kaggle
├── results/
│   ├── plots/      # exported learning curves
│   └── gifs/       # short gameplay clips
└── report/         # write-up comparing both agents
```

## Getting started

```bash
git clone https://github.com/<your-username>/dqn-vs-ppo-arena.git
cd dqn-vs-ppo-arena
pip install -r requirements.txt
```

Both algorithms are implemented **from scratch in PyTorch** (no RL library): see `src/dqn_breakout.py` and `src/ppo_bipedal.py`.

**Train** (each experiment is a small YAML file in `configs/`):
```bash
python src/dqn_breakout.py --config configs/dqn_baseline.yaml
python src/ppo_bipedal.py  --config configs/ppo_baseline.yaml
```
Any setting can be overridden from the command line, e.g. a quick test:
```bash
python src/dqn_breakout.py --config configs/dqn_baseline.yaml --total_timesteps 5000 --learning_starts 1000
```

Each run writes to `runs/<experiment>_seed<seed>/`:
- `episodes.csv`: one row per finished episode (return, length)
- `train.csv`: training diagnostics over time
- `tb/`: TensorBoard logs (`tensorboard --logdir runs`)
- `checkpoints/`: models saved at 0 / 100k / 250k / 500k steps (for "watch it learn" videos)

<!-- TODO: video + plotting commands -->

Experiments were run on Kaggle Notebooks (GPU for DQN, CPU for PPO).

## License

MIT, see [LICENSE](LICENSE).

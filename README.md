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
| `dqn_target_fast` / `dqn_target_slow` | Target-network update frequency | How stable are the Q-values? |
| `dqn_eps_fast` / `dqn_eps_slow` | ε-decay schedule | How does early exploration shape brick-clearing strategy? |

Logged: episodic return, average Q-value, TD-loss.

### PPO · BipedalWalker (≥ 500k steps each)
| Run | What changes | Question |
|---|---|---|
| `ppo_baseline` | — | Reference run |
| `ppo_clip_tight` / `ppo_clip_loose` | Clip range ε (0.1 vs 0.4 / none) | Policy collapse? Jerky gait? |
| `ppo_gae_099` / `ppo_gae_090` | GAE λ (0.99 vs 0.90) | Long-horizon credit vs. low variance |

Logged: episodic reward, approximate KL, value loss, policy entropy.

## Results

<!-- TODO: learning curves, ablation plots, "watch it learn" GIFs, Q-value / joint-torque overlays -->
_Coming soon._

## Project structure

```
dqn-vs-ppo-arena/
├── configs/        # one config per experiment
├── src/            # training, video recording and plotting scripts
├── notebooks/      # Kaggle notebooks used for the runs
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

<!-- TODO: training / video / plotting commands -->

Experiments were run on Kaggle Notebooks (GPU for DQN, CPU for PPO).

## License

MIT, see [LICENSE](LICENSE).

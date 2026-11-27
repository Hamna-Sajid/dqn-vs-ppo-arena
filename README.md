# dqn-vs-ppo-arena

**Value-based vs. policy-gradient reinforcement learning, implemented from scratch in PyTorch.**
A DQN learns to play Atari *Breakout* from pixels, and a PPO agent learns to walk in *BipedalWalker-v3*.
Each algorithm is trained with a baseline and two ablations, and the results are explained with learning curves,
training diagnostics and gameplay videos.

| DQN · Breakout (score 59) | PPO · BipedalWalker (return 286) |
|:---:|:---:|
| <img src="results/gifs/dqn_best.gif" height="340"> | <img src="results/gifs/ppo_best.gif" height="340"> |

<sub>Bars under each game show the agent's decision in real time. **DQN:** how much better each action looks than
the average (Q − mean Q); the chosen action is orange. **PPO:** the torque sent to each of the 4 joints (−1 to +1).</sub>

---

## Contents
1. [Key findings](#1-key-findings)
2. [The two problems](#2-the-two-problems)
3. [Implementation](#3-implementation)
4. [Experiments](#4-experiments)
5. [Results](#5-results)
6. [Discussion: DQN vs. PPO](#6-discussion-dqn-vs-ppo)
7. [Limitations](#7-limitations)
8. [How to reproduce](#8-how-to-reproduce)
9. [Project structure](#9-project-structure)

---

## 1. Key findings

- **PPO's clipping is what keeps it stable.** Without clipping, each policy update was hundreds of times larger
  (mean KL 3.04 vs 0.008). The walker peaked at ~220, then fell apart (back to ~90) and learned "bang-bang"
  control with every joint slammed to ±1.
- **The DQN target network has a sweet spot.** Updating every 100 steps made Q-value estimates wobble ~3.4× more
  than every 1,000 steps; updating every 10,000 steps made learning very slow (score 10 was reached only at ~280k
  steps, vs ~90k for the baseline).
- **More exploration paid off in Breakout.** Slow ε-decay was behind early (score 10 at ~154k steps vs ~90k) but led from ~300k on and finished with the best
  score (56.4 vs 47.7 for the baseline).
- **A shorter GAE horizon worked best for walking.** λ = 0.90 gave the best and steadiest walker (252.9, 3 falls in the
  last 50 episodes); λ = 0.99 was slowest and fell most often.
- **PPO learned faster and more smoothly than DQN** on its task: it reached half of its best level after ≈170k steps
  vs ≈230k for DQN, and its late-training curve had fewer sudden drops.

---

## 2. The two problems

| | **DQN on Breakout** | **PPO on BipedalWalker** |
|---|---|---|
| Algorithm family | Value-based (learns Q(s, a), acts greedily) | Policy-gradient, actor-critic (learns π(a\|s) directly) |
| Observation | 4 stacked grayscale frames, 84 × 84 pixels | 24 numbers: hull angle/speed, joint angles, 10 LIDAR rays |
| Action | Discrete, 4 choices: NOOP, FIRE, RIGHT, LEFT | Continuous, 4 torques in [−1, 1] |
| Reward | +1 per brick (clipped) | Moving forward; −100 for falling; small cost for torque |
| Stabiliser | Replay buffer + target network | Clipped objective + GAE |
| Behaviour to learn | Fast reactions to a moving ball | Smooth, coordinated rhythm of 4 joints |

---

## 3. Implementation

Both agents are written from scratch: no RL library is used, only PyTorch and Gymnasium.

### DQN (`src/dqn_breakout.py`)
- **Network:** the "Nature DQN" CNN, with 3 convolution layers, a 512-unit hidden layer and 4 Q-values.
- **Replay buffer:** 100k transitions. Each frame is stored once and the next state is read from the following slot, which halves RAM use.
- **Target network:** a copy of the Q-network used to compute TD targets, synced every N steps.
- **Loss:** Huber loss on the TD error, Adam optimiser, gradient clipping at 10.
- **Atari preprocessing:** written by hand: frame-skip 4, life loss ends a training episode, automatic FIRE after a reset, reward clipping.

| Hyperparameter | Value | Hyperparameter | Value |
|---|---|---|---|
| learning rate | 1e-4 | batch size | 32 |
| discount γ | 0.99 | train every | 4 steps |
| replay buffer | 100,000 | learning starts | 20,000 steps |
| target update | every 1,000 steps | ε | 1.0 → 0.01 over 10% of training |

### PPO (`src/ppo_bipedal.py`)
- **Networks:** separate actor and critic MLPs, 2 × 64 units with tanh. The actor outputs a Gaussian, with a learned standard deviation, over 4 torques.
- **Clipped surrogate objective**, with an option to turn clipping off entirely (`clip_coef: 0`).
- **GAE** for advantages.
- **Normalisation:** running normalisation of observations and rewards.
- **Time limits:** when an episode ends because of the time limit, the agent bootstraps from the value of the last state instead of treating it as a crash.

| Hyperparameter | Value | Hyperparameter | Value |
|---|---|---|---|
| parallel envs × steps | 8 × 256 = 2,048 per update | epochs per update | 10 |
| minibatches | 32 (64 samples each) | learning rate | 3e-4, linearly annealed |
| discount γ | 0.99 | GAE λ | 0.95 |
| clip ε | 0.2 | value coef / entropy coef | 0.5 / 0 |

---

## 4. Experiments

Every run lasts 500k environment steps and uses one seed. Each row changes one setting from the baseline.

| Algorithm | Run | Setting changed | Question |
|---|---|---|---|
| DQN | `dqn_baseline` | none | Reference |
| DQN | `dqn_target_fast` / `dqn_target_slow` | target update every **100** / **10,000** steps | How stable are the Q-values? |
| DQN | `dqn_eps_aggressive` / `dqn_eps_slow` | ε decays **exponentially over 5%** / **linearly over 50%** of training | How does exploration shape the strategy? |
| PPO | `ppo_baseline` | none | Reference |
| PPO | `ppo_clip_tight` / `ppo_clip_loose` / `ppo_clip_none` | clip ε = **0.1** / **0.4** / **no clipping** | Does the policy collapse or turn jerky? |
| PPO | `ppo_gae_099` / `ppo_gae_090` | GAE λ = **0.99** / **0.90** | Long-horizon credit vs. low variance |

---

## 5. Results

### 5.1 Overview

| Experiment | Final return (last 50 episodes) | Best episode | Key diagnostic |
|---|---|---|---|
| `dqn_baseline` | 47.7 ± 55.3 | 375 | Q (held-out states) ends at 2.40 |
| `dqn_target_fast` | 34.2 ± 11.7 | 74 | Q wobbles 3.4× more than baseline |
| `dqn_target_slow` | 29.5 ± 9.2 | 238 | Q only 0.76; learning starts late |
| `dqn_eps_aggressive` | 47.8 ± 37.4 | 301 | close to baseline |
| `dqn_eps_slow` | **56.4 ± 35.1** | 265 | highest Q (3.08) |
| `ppo_baseline` | 224.8 ± 119.4 | 289 | mean KL 0.008; 11 falls |
| `ppo_clip_tight` | 235.2 ± 70.3 | 265 | mean KL 0.003; 3 falls |
| `ppo_clip_loose` | 248.7 ± 13.1 | 261 | entropy nearly collapsed (0.13); 0 falls |
| `ppo_clip_none` | 118.1 ± 126.5 | 241 | **mean KL 3.04**; entropy −3.5; 22 falls |
| `ppo_gae_099` | 205.7 ± 100.7 | 264 | 10 falls |
| `ppo_gae_090` | **252.9 ± 76.3** | 278 | 3 falls |

<sub>"Falls" are counted over the last 50 episodes. BipedalWalker counts as solved at 300.</sub>

### 5.2 Watch them learn
The same agent, saved after 0 (random), 100k, 250k and 500k steps.

![DQN learning progression](results/gifs/dqn_watch_it_learn.gif)
![PPO learning progression](results/gifs/ppo_watch_it_learn.gif)

The random Breakout agent misses almost every ball. By 500k steps the agent tracks the ball, keeps long rallies going and breaks through the wall.
The walker goes from collapsing immediately, to shuffling forward, to a steady gait that finishes the course.
Each clip is a single episode, so use the curves below for comparisons.

### 5.3 DQN: target-network update frequency
![DQN target update](results/plots/dqn_target_update.png)

**What we see**
- **Every 100 steps:** the held-out Q-value moves about 3.4× more between log points than in the baseline (0.083 vs 0.024), and the final score is lower (34.2).
- **Every 10,000 steps:** Q barely moves (0.26 at 250k vs 1.46 for the baseline). The agent needed ~280k steps to average a score of 10, compared with ~90k for the baseline.

**Why:** the target network is the "answer key" the Q-network learns from.
- If it's refreshed too often, the network chases its own moving predictions, so the estimates wobble.
- If it's refreshed too rarely, the network spends thousands of steps learning towards stale targets. The TD loss looks small, but little real progress is made.
- 1,000 steps balanced the two.

### 5.4 DQN: exploration schedule
![DQN exploration](results/plots/dqn_exploration.png)

**What we see:** slow decay keeps ε above 0.5 for the first 125k steps, so it falls behind early: score 10 at ~154k vs ~90k for the baseline. By ~300k it has overtaken both others (41.0 vs 25.8 baseline and 35.0 aggressive) and it finishes highest (56.4), with the highest Q-values. The aggressive schedule ends level with the baseline.

**Why:** an agent that stops exploring early mostly sees the situations its current habits lead to. Extra random play early on probably gave the replay buffer more varied ball angles and paddle positions to learn from. In Breakout, the reward for that came late, but it was larger.

### 5.5 PPO: clipping range
![PPO clipping](results/plots/ppo_clipping.png)

![PPO clipping comparison](results/gifs/ppo_clip_compare.gif)

**What we see**
- **No clipping:** the KL per update is about 3 (vs 0.008), and the policy's entropy drops below zero, meaning the noise collapses. The return peaks at ~220 around 400k steps, then falls to ~90. In the video, its torque bars sit at ±1: it slams every joint, then falls.
- **Tight (0.1):** smallest updates (KL 0.003). Slower early, but steady.
- **Loose (0.4):** learned fastest (an average of 200 by ~196k steps) and ended with very low spread. But its entropy fell to 0.13, so the policy is almost deterministic and has little room left to explore.

**Why:** PPO's policy update uses data collected by the previous policy, which is only trustworthy for small changes. Clipping limits how far one update can move the policy. Without it, 10 epochs on the same batch push the policy far beyond where that data is valid, so one bad update can undo hundreds of thousands of steps of learning.

### 5.6 PPO: GAE λ
![PPO GAE lambda](results/plots/ppo_gae_lambda.png)

**What we see:** λ = 0.90 gave the best walker (252.9, 3 falls). λ = 0.99 needed ~390k steps to average 200 (vs ~270k) and fell 10 times.

**Why:** λ sets how far into the future each action gets credit for.
- **λ = 0.99** uses long stretches of actual rewards. That makes the advantage estimates less biased but much noisier, since many later steps (and the −100 for a fall) get mixed in.
- **λ = 0.90** relies more on the critic's estimate. That's lower-variance, and it was the better trade-off within 500k steps.

### 5.7 DQN vs. PPO
![DQN vs PPO](results/plots/dqn_vs_ppo.png)

On a common 0-to-1 scale (0 = untrained, 1 = best level reached), PPO gets there faster. The right panel shows the noise in each agent's recent episodes: After 350k steps, DQN's spread is almost twice PPO's (std ÷ mean 0.93 vs 0.51). One missed ball can end a good game early, while a trained walker produces similar returns every episode.

---

## 6. Discussion: DQN vs. PPO

**Discrete vs. continuous control.**
- **DQN** has to learn what is on the screen (from 28,224 pixels) and which of 4 buttons is best. It can only act by comparing Q-values, so it needs a discrete action set.
- **PPO** gets compact, meaningful sensor readings, and the difficulty is coordinating 4 continuous torques. A value-based method would have to find the best action over a continuous space at every step. A policy-gradient method simply outputs the action distribution.

**Stability.** Both algorithms became unstable when their stabiliser was weakened, but in different ways.
- **DQN:** its instability shows in the value estimates: Q-values oscillate with fast target updates, and learning stalls with slow ones.
- **PPO:** its instability shows in the policy itself. Removing clipping caused huge KL jumps, collapsed exploration and a performance crash.
- The target network and the clip range do similar jobs: each limits how quickly the thing being learned can move.

**Behaviour.**
- **DQN's Breakout agent** is reactive: its preference between actions changes from frame to frame as the ball moves (visible in the Q bars).
- **PPO's walker** produces smooth, rhythmic torque patterns. The unclipped walker shows what happens when that smoothness is lost: maximum torque at every joint and a jerky, falling gait.

---

## 7. Limitations
- **One seed per setting.** RL results vary between seeds, so the small gaps (e.g. 47.7 vs 47.8) are not meaningful. The large effects (no clipping, slow target updates) are much bigger than that noise.
- **500k steps is a short budget,** especially for Breakout: the original DQN results used tens of millions of frames. Rankings could change with longer training.
- **The videos show single episodes** and are illustrations only. The numbers come from the training logs.

---

## 8. How to reproduce

```bash
git clone https://github.com/<your-username>/dqn-vs-ppo-arena.git
cd dqn-vs-ppo-arena
pip install -r requirements.txt

# train (each experiment is a small YAML file in configs/)
python src/dqn_breakout.py --config configs/dqn_baseline.yaml
python src/ppo_bipedal.py  --config configs/ppo_baseline.yaml

# figures + summary table, then gameplay videos
python src/plot_results.py                 # -> results/plots/, results/summary.md
python src/record_video.py --preset all    # -> results/gifs/, results/videos/
```

The experiments were run on Kaggle with `notebooks/kaggle_runner.ipynb`: DQN on a T4 GPU, and PPO on CPU (about 5 minutes per run).
Each run writes `episodes.csv`, `train.csv` and checkpoints (at 0 / 100k / 250k / 500k steps) to `runs/<experiment>_seed<seed>/`.

---

## 9. Project structure

```
dqn-vs-ppo-arena/
├── configs/            # one YAML file per experiment (11 total)
├── src/
│   ├── common.py       # config loading, seeding, CSV logging
│   ├── dqn_breakout.py # DQN: wrappers, Q-network, replay buffer, training loop
│   ├── ppo_bipedal.py  # PPO: actor-critic, GAE, clipped update, training loop
│   ├── plot_results.py # figures + summary table from the CSV logs
│   └── record_video.py # gameplay videos with live decision bars
├── notebooks/
│   └── kaggle_runner.ipynb
├── results/
│   ├── plots/          # learning curves and diagnostics
│   ├── gifs/           # short gameplay clips
│   └── summary.md      # final numbers for every experiment
└── report/
```

## License
MIT, see [LICENSE](LICENSE).

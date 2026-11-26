"""Deep Q-Network (DQN) on Atari Breakout, written from scratch in PyTorch.

Main ideas (Mnih et al., 2015):
  * A CNN maps the last 4 game frames to one Q-value per action.
  * Experience replay: transitions are stored in a big buffer and learned from
    in random mini-batches, which breaks the correlation between consecutive frames.
  * Target network: a slowly-updated copy of the Q-network is used to compute
    the TD target, so the network is not chasing its own moving prediction.

Example:
    python src/dqn_breakout.py --config configs/dqn_baseline.yaml
    python src/dqn_breakout.py --config configs/dqn_baseline.yaml --total_timesteps 5000 --learning_starts 1000  # quick test
"""

import argparse
import collections
import math
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import RunLogger, int_list, parse_args_with_config, seed_everything, str2bool

try:  # gymnasium >= 1.0 needs the Atari games registered explicitly
    import ale_py
    gym.register_envs(ale_py)
except Exception:
    pass


# ----------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser(description="DQN on Atari Breakout")
    # experiment
    p.add_argument("--exp_name", type=str, default="dqn_baseline")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out_dir", type=str, default="runs")
    p.add_argument("--env_id", type=str, default="ALE/Breakout-v5")
    p.add_argument("--sticky_actions", type=float, default=0.0,
                   help="ALE repeat-action probability (0.25 makes the game stochastic/harder)")
    p.add_argument("--total_timesteps", type=int, default=500_000,
                   help="agent steps (each = 4 game frames)")
    p.add_argument("--cuda", type=str2bool, default=True)
    # DQN core
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--buffer_size", type=int, default=100_000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--learning_starts", type=int, default=20_000,
                   help="steps of pure data collection before learning begins")
    p.add_argument("--train_freq", type=int, default=4, help="gradient step every N agent steps")
    p.add_argument("--max_grad_norm", type=float, default=10.0)
    # target network  (ablation 1)
    p.add_argument("--target_update_freq", type=int, default=1000,
                   help="update the target network every N agent steps")
    p.add_argument("--tau", type=float, default=1.0,
                   help="1.0 = hard copy; <1.0 = soft (Polyak) update target <- tau*online + (1-tau)*target")
    # exploration  (ablation 2)
    p.add_argument("--eps_schedule", type=str, default="linear", choices=["linear", "exponential"])
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.01)
    p.add_argument("--eps_decay_fraction", type=float, default=0.1,
                   help="fraction of training over which epsilon goes from start to (about) end")
    # logging / saving
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--heldout_states", type=int, default=512,
                   help="fixed states on which the average max-Q is tracked (as in the DQN paper)")
    p.add_argument("--save_at", type=int_list, default="0,100000,250000,500000",
                   help="steps at which to save a checkpoint (for 'watch it learn' videos)")
    return parse_args_with_config(p)


# ----------------------------------------------------------------------------
# Environment wrappers (written by hand so they work across gymnasium versions)
# ----------------------------------------------------------------------------
class EpisodicLifeEnv(gym.Wrapper):
    """Losing a life ends the *training* episode (a clear 'that was bad' signal for
    the value function), but the real game continues until all lives are gone."""

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.game_over = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.game_over = terminated or truncated
        lives = self.env.unwrapped.ale.lives()
        life_lost = 0 < lives < self.lives
        self.lives = lives
        info["game_over"] = self.game_over
        return obs, reward, terminated or life_lost, truncated, info

    def reset(self, **kwargs):
        if self.game_over:
            obs, info = self.env.reset(**kwargs)
        else:  # only a life was lost: keep playing the same game
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives()
        self.game_over = False
        return obs, info


class FireResetEnv(gym.Wrapper):
    """Breakout waits for FIRE before launching the ball, so press it after every reset."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(1)  # 1 = FIRE
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        return obs, info


class ClipRewardEnv(gym.Wrapper):
    """Train on sign(reward) so every brick is worth +1; keep the real score in info."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["raw_reward"] = reward
        return obs, float(np.sign(reward)), terminated, truncated, info


class FrameStack(gym.Wrapper):
    """Stacks the last k frames so the network can see motion (ball direction/speed)."""

    def __init__(self, env, k=4):
        super().__init__(env)
        self.k = k
        self.frames = collections.deque(maxlen=k)
        h, w = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (k, h, w), dtype=np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames), reward, terminated, truncated, info


def make_env(env_id, sticky_actions=0.0, render_mode=None):
    # frameskip=1 here because AtariPreprocessing does the frame skipping (and max-pooling)
    env = gym.make(env_id, frameskip=1, repeat_action_probability=sticky_actions,
                   render_mode=render_mode)
    env = gym.wrappers.AtariPreprocessing(
        env, noop_max=30, frame_skip=4, screen_size=84,
        terminal_on_life_loss=False, grayscale_obs=True, scale_obs=False)
    env = EpisodicLifeEnv(env)
    env = FireResetEnv(env)
    env = ClipRewardEnv(env)
    env = FrameStack(env, 4)
    return env  # observations: uint8 array of shape (4, 84, 84)


# ----------------------------------------------------------------------------
# Q-network ("Nature DQN" architecture)
# ----------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        return self.net(x.float() / 255.0)  # pixels 0..255 -> 0..1


# ----------------------------------------------------------------------------
# Replay buffer
# ----------------------------------------------------------------------------
class ReplayBuffer:
    """Circular buffer of transitions (s, a, r, done).

    Memory trick: each observation is stored once. The "next state" of
    transition i is simply the observation stored at i+1. (When an episode ends,
    slot i+1 holds the reset observation instead, but that's fine: the target
    is multiplied by (1 - done) = 0, so it's never used.)
    100k stacked frames take about 2.8 GB of RAM this way, instead of 5.6 GB.
    """

    def __init__(self, capacity, obs_shape, device):
        self.capacity, self.device = capacity, device
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr, self.size = 0, 0

    def add(self, obs, action, reward, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        # Valid indices: every stored transition except the newest one, whose
        # next observation has not been written yet.
        oldest = (self.ptr - self.size) % self.capacity
        idx = (oldest + np.random.randint(0, self.size - 1, size=batch_size)) % self.capacity
        nxt = (idx + 1) % self.capacity
        t = lambda a: torch.from_numpy(a).to(self.device)
        return t(self.obs[idx]), t(self.actions[idx]), t(self.rewards[idx]), t(self.obs[nxt]), t(self.dones[idx])


# ----------------------------------------------------------------------------
# Exploration schedule
# ----------------------------------------------------------------------------
def epsilon_at(step, args):
    decay_steps = max(1, args.eps_decay_fraction * args.total_timesteps)
    if args.eps_schedule == "linear":
        frac = min(step / decay_steps, 1.0)
        return args.eps_start + frac * (args.eps_end - args.eps_start)
    # exponential: drops fast at first, ~99% of the way to eps_end by decay_steps
    return args.eps_end + (args.eps_start - args.eps_end) * math.exp(-5.0 * step / decay_steps)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def main():
    args = get_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    logger = RunLogger(args)
    print(f"[{args.exp_name}] device={device}  run_dir={logger.run_dir}")

    env = make_env(args.env_id, args.sticky_actions)
    env.action_space.seed(args.seed)
    n_actions = env.action_space.n

    q_net = QNetwork(n_actions).to(device)
    target_net = QNetwork(n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=args.learning_rate)
    rb = ReplayBuffer(args.buffer_size, env.observation_space.shape, device)

    def save_checkpoint(step, name=None):
        path = os.path.join(logger.ckpt_dir, name or f"step_{step}.pt")
        torch.save({"model": q_net.state_dict(), "step": step, "args": vars(args),
                    "n_actions": n_actions}, path)

    save_at = set(args.save_at)
    if 0 in save_at:
        save_checkpoint(0)  # untrained agent, for the "before" video

    heldout = None  # fixed set of states for tracking Q-value estimates
    stats = collections.defaultdict(list)
    ep_return, ep_length, episodes = 0.0, 0, 0
    recent_returns = collections.deque(maxlen=20)
    start = time.time()

    obs, _ = env.reset(seed=args.seed)
    for global_step in range(1, args.total_timesteps + 1):
        # 1) choose an action: epsilon-greedy
        epsilon = epsilon_at(global_step, args)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q = q_net(torch.from_numpy(obs).unsqueeze(0).to(device))
            action = int(q.argmax(dim=1).item())

        # 2) act in the environment and store the transition
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated  # (truncation is rare in Breakout; treated as done)
        rb.add(obs, action, reward, done)
        obs = next_obs
        ep_return += info.get("raw_reward", reward)
        ep_length += 1

        if done:
            if info.get("game_over", True):  # a full game (all 5 lives) finished
                episodes += 1
                recent_returns.append(ep_return)
                logger.log("episodes", global_step, {
                    "episode": episodes, "episode_return": ep_return,
                    "episode_length": ep_length, "epsilon": epsilon})
                ep_return, ep_length = 0.0, 0
            obs, _ = env.reset()

        # 3) learn from a random mini-batch
        if global_step > args.learning_starts and global_step % args.train_freq == 0:
            if heldout is None:  # states seen by the (mostly random) early policy
                n = min(args.heldout_states, rb.size - 1)
                heldout = torch.from_numpy(rb.obs[np.random.choice(rb.size - 1, n, replace=False)]).to(device)

            s, a, r, s_next, d = rb.sample(args.batch_size)
            with torch.no_grad():
                target_max = target_net(s_next).max(dim=1).values
                td_target = r + args.gamma * target_max * (1.0 - d)
            q_all = q_net(s)
            q_taken = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q_taken, td_target)  # Huber loss = robust TD error

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), args.max_grad_norm)
            optimizer.step()

            stats["td_loss"].append(loss.item())
            stats["q_taken_mean"].append(q_taken.mean().item())
            stats["q_max_mean"].append(q_all.max(dim=1).values.mean().item())

        # 4) update the target network
        if global_step % args.target_update_freq == 0:
            with torch.no_grad():
                for p_t, p in zip(target_net.parameters(), q_net.parameters()):
                    p_t.copy_(args.tau * p + (1.0 - args.tau) * p_t)

        # 5) logging and checkpoints
        if global_step % args.log_every == 0:
            # same columns every time (NaN before learning starts) so the CSV stays rectangular
            row = {k: float(np.mean(stats[k])) if stats[k] else float("nan")
                   for k in ("td_loss", "q_taken_mean", "q_max_mean")}
            row["q_heldout_mean"] = float("nan")
            if heldout is not None:
                with torch.no_grad():
                    row["q_heldout_mean"] = q_net(heldout).max(dim=1).values.mean().item()
            row["epsilon"] = epsilon
            row["sps"] = global_step / (time.time() - start)
            row["recent_return_mean"] = float(np.mean(recent_returns)) if recent_returns else float("nan")
            logger.log("train", global_step, row)
            stats.clear()
            if global_step % (args.log_every * 10) == 0:
                print(f"step {global_step:>8} | eps {epsilon:.3f} | return(avg20) "
                      f"{row['recent_return_mean']:.1f} | loss {row.get('td_loss', float('nan')):.4f} "
                      f"| Q {row.get('q_heldout_mean', float('nan')):.3f} | {row['sps']:.0f} sps")

        if global_step in save_at:
            save_checkpoint(global_step)

    save_checkpoint(args.total_timesteps, "final.pt")
    env.close()
    logger.close()
    print(f"Done in {(time.time() - start) / 60:.1f} min. Results in {logger.run_dir}")


if __name__ == "__main__":
    main()

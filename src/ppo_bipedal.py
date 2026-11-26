"""Proximal Policy Optimization (PPO) on BipedalWalker-v3, written from scratch in PyTorch.

Main ideas (Schulman et al., 2017):
  * Actor-critic: the actor outputs a Gaussian over the 4 continuous joint torques,
    the critic estimates how good a state is (V).
  * Collect a batch of experience with the current policy, then do several epochs
    of mini-batch updates on it.
  * Clipped surrogate objective: the probability ratio new/old policy is clipped to
    [1-eps, 1+eps] so one update can't change the policy too much.
  * Generalized Advantage Estimation (GAE): lambda trades bias vs. variance when
    deciding how much credit each action gets for future rewards.

Example:
    python src/ppo_bipedal.py --config configs/ppo_baseline.yaml
    python src/ppo_bipedal.py --config configs/ppo_baseline.yaml --total_timesteps 20000   # quick test
"""

import argparse
import collections
import os
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal

from common import RunLogger, int_list, parse_args_with_config, seed_everything, str2bool


# ----------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser(description="PPO on BipedalWalker-v3")
    # experiment
    p.add_argument("--exp_name", type=str, default="ppo_baseline")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out_dir", type=str, default="runs")
    p.add_argument("--env_id", type=str, default="BipedalWalker-v3")
    p.add_argument("--total_timesteps", type=int, default=500_000)
    p.add_argument("--cuda", type=str2bool, default=False,
                   help="small MLPs usually run as fast or faster on CPU")
    # rollout
    p.add_argument("--num_envs", type=int, default=8, help="parallel walkers collecting data")
    p.add_argument("--num_steps", type=int, default=256, help="steps per env per rollout")
    # optimisation
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--anneal_lr", type=str2bool, default=True)
    p.add_argument("--update_epochs", type=int, default=10)
    p.add_argument("--num_minibatches", type=int, default=32)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95, help="ablation 2: 0.99 vs 0.90")
    p.add_argument("--clip_coef", type=float, default=0.2,
                   help="ablation 1: 0.1 (tight) vs 0.4 (loose); 0 disables clipping")
    p.add_argument("--ent_coef", type=float, default=0.0)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--norm_adv", type=str2bool, default=True)
    p.add_argument("--norm_obs", type=str2bool, default=True)
    p.add_argument("--norm_reward", type=str2bool, default=True)
    p.add_argument("--target_kl", type=float, default=None,
                   help="optional early stop of an update if approx KL exceeds this")
    # logging / saving
    p.add_argument("--save_at", type=int_list, default="0,100000,250000,500000")
    return parse_args_with_config(p)


# ----------------------------------------------------------------------------
# Running normalisation (observations and rewards)
# ----------------------------------------------------------------------------
class RunningMeanStd:
    """Tracks the running mean/variance of a stream of values (parallel Welford update)."""

    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var, self.count = m2 / tot, tot

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


def normalize_obs(obs, rms, enabled=True):
    if not enabled:
        return obs.astype(np.float32)
    return np.clip((obs - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10).astype(np.float32)


# ----------------------------------------------------------------------------
# Actor-critic network
# ----------------------------------------------------------------------------
def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, act_dim), std=0.01),  # small init -> near-zero first actions
        )
        # state-independent log standard deviation, learned
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x):
        return self.critic(x).squeeze(-1)

    def get_action_and_value(self, x, action=None):
        mean = self.actor_mean(x)
        std = self.actor_logstd.expand_as(mean).exp()
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        # joint distribution of 4 independent torques -> sum log-probs / entropies
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.get_value(x)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def main():
    args = get_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    logger = RunLogger(args)
    print(f"[{args.exp_name}] device={device}  run_dir={logger.run_dir}")

    # A plain list of environments, stepped one after another. We reset them
    # ourselves, which keeps the code independent of gymnasium's vector-env API.
    envs = [gym.make(args.env_id) for _ in range(args.num_envs)]
    obs_dim = envs[0].observation_space.shape[0]   # 24
    act_dim = envs[0].action_space.shape[0]        # 4
    act_low, act_high = envs[0].action_space.low, envs[0].action_space.high

    agent = Agent(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    obs_rms = RunningMeanStd((obs_dim,))
    ret_rms = RunningMeanStd(())                    # for reward scaling
    disc_return = np.zeros(args.num_envs)           # running discounted return per env

    batch_size = args.num_envs * args.num_steps
    minibatch_size = batch_size // args.num_minibatches
    num_updates = args.total_timesteps // batch_size

    # rollout storage
    obs_buf = torch.zeros((args.num_steps, args.num_envs, obs_dim), device=device)
    act_buf = torch.zeros((args.num_steps, args.num_envs, act_dim), device=device)
    logp_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    rew_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    done_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    val_buf = torch.zeros((args.num_steps, args.num_envs), device=device)

    def save_checkpoint(step, name=None):
        path = os.path.join(logger.ckpt_dir, name or f"step_{step}.pt")
        torch.save({"model": agent.state_dict(), "obs_rms": obs_rms.state_dict(),
                    "step": step, "args": vars(args), "obs_dim": obs_dim, "act_dim": act_dim}, path)

    save_points = sorted(args.save_at)
    if save_points and save_points[0] == 0:
        save_checkpoint(0)
        save_points.pop(0)

    raw_obs = np.stack([e.reset(seed=args.seed + i)[0] for i, e in enumerate(envs)])
    for i, e in enumerate(envs):
        e.action_space.seed(args.seed + i)
    if args.norm_obs:
        obs_rms.update(raw_obs)
    next_obs = torch.tensor(normalize_obs(raw_obs, obs_rms, args.norm_obs), device=device)
    next_done = torch.zeros(args.num_envs, device=device)

    ep_ret = np.zeros(args.num_envs)
    ep_len = np.zeros(args.num_envs, dtype=int)
    recent_returns = collections.deque(maxlen=20)
    episodes, global_step, start = 0, 0, time.time()

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            optimizer.param_groups[0]["lr"] = args.learning_rate * (1.0 - (update - 1.0) / num_updates)

        # ---------------- 1) collect a rollout with the current policy ----------------
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done  # 1 if this obs is the first of a new episode

            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(next_obs)
            act_buf[step], logp_buf[step], val_buf[step] = action, logp, value

            env_actions = np.clip(action.cpu().numpy(), act_low, act_high)
            rewards = np.zeros(args.num_envs)
            dones = np.zeros(args.num_envs)
            truncated_final_obs = {}
            new_raw = []
            for i, env in enumerate(envs):
                o, r, term, trunc, _ = env.step(env_actions[i])
                rewards[i] = r
                ep_ret[i] += r
                ep_len[i] += 1
                if term or trunc:
                    episodes += 1
                    recent_returns.append(ep_ret[i])
                    logger.log("episodes", global_step, {
                        "episode": episodes, "episode_return": ep_ret[i],
                        "episode_length": int(ep_len[i]), "fell": int(term and r <= -100)})  # falling gives -100
                    ep_ret[i], ep_len[i] = 0.0, 0
                    dones[i] = 1.0
                    if trunc and not term:   # ran out of time: the walker was still alive
                        truncated_final_obs[i] = o
                    o, _ = env.reset()
                new_raw.append(o)

            # reward scaling: divide by the std of the discounted return
            if args.norm_reward:
                disc_return = disc_return * args.gamma + rewards
                ret_rms.update(disc_return)
                rewards = np.clip(rewards / np.sqrt(ret_rms.var + 1e-8), -10, 10)
                disc_return[dones == 1] = 0.0

            # time-limit truncation is not a real ending -> bootstrap with V(final state)
            for i, o in truncated_final_obs.items():
                with torch.no_grad():
                    v = agent.get_value(torch.tensor(normalize_obs(o[None], obs_rms, args.norm_obs), device=device))
                rewards[i] += args.gamma * v.item()

            rew_buf[step] = torch.tensor(rewards, device=device, dtype=torch.float32)
            raw_obs = np.stack(new_raw)
            if args.norm_obs:
                obs_rms.update(raw_obs)
            next_obs = torch.tensor(normalize_obs(raw_obs, obs_rms, args.norm_obs), device=device)
            next_done = torch.tensor(dones, device=device, dtype=torch.float32)

        # ---------------- 2) Generalized Advantage Estimation ----------------
        with torch.no_grad():
            next_value = agent.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf)
            last_gae = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    next_nonterminal, next_values = 1.0 - next_done, next_value
                else:
                    next_nonterminal, next_values = 1.0 - done_buf[t + 1], val_buf[t + 1]
                delta = rew_buf[t] + args.gamma * next_values * next_nonterminal - val_buf[t]
                last_gae = delta + args.gamma * args.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

        # flatten (steps, envs) -> batch
        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1, act_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)

        # ---------------- 3) PPO update: several epochs of mini-batch SGD ----------------
        kls, clipfracs, pg_losses, v_losses, entropies = [], [], [], [], []
        stop_early = False
        for epoch in range(args.update_epochs):
            perm = torch.randperm(batch_size, device=device)
            for s in range(0, batch_size, minibatch_size):
                mb = perm[s:s + minibatch_size]
                _, new_logp, entropy, new_value = agent.get_action_and_value(b_obs[mb], b_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()  # low-variance KL estimator
                    kls.append(approx_kl.item())
                    if args.clip_coef > 0:
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = b_adv[mb]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                # policy loss: clipped surrogate objective (negated, since we minimise)
                pg_loss1 = -mb_adv * ratio
                if args.clip_coef > 0:
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                else:  # no clipping: plain policy-gradient surrogate
                    pg_loss = pg_loss1.mean()

                v_loss = 0.5 * ((new_value - b_ret[mb]) ** 2).mean()
                ent = entropy.mean()
                loss = pg_loss - args.ent_coef * ent + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropies.append(ent.item())

            if args.target_kl is not None and np.mean(kls[-args.num_minibatches:]) > args.target_kl:
                stop_early = True
                break

        # ---------------- 4) logging ----------------
        y_pred, y_true = b_val.cpu().numpy(), b_ret.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = float("nan") if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        row = {
            "recent_return_mean": float(np.mean(recent_returns)) if recent_returns else float("nan"),
            "approx_kl": float(np.mean(kls)),
            "value_loss": float(np.mean(v_losses)),
            "policy_loss": float(np.mean(pg_losses)),
            "entropy": float(np.mean(entropies)),
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else float("nan"),
            "explained_variance": float(explained_var),
            "action_std": float(agent.actor_logstd.exp().mean().item()),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "early_stop": int(stop_early),
            "sps": global_step / (time.time() - start),
        }
        logger.log("train", global_step, row)
        if update % 10 == 0 or update == num_updates:
            print(f"step {global_step:>8} | return(avg20) {row['recent_return_mean']:8.1f} | "
                  f"KL {row['approx_kl']:.4f} | vloss {row['value_loss']:.3f} | "
                  f"entropy {row['entropy']:.3f} | {row['sps']:.0f} sps")

        while save_points and global_step >= save_points[0]:
            save_checkpoint(save_points.pop(0))

    save_checkpoint(global_step, "final.pt")
    for e in envs:
        e.close()
    logger.close()
    print(f"Done in {(time.time() - start) / 60:.1f} min. Results in {logger.run_dir}")


if __name__ == "__main__":
    main()

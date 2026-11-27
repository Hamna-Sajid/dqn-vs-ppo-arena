"""Gameplay videos of the trained agents, with a live "brain view" under each game.

  * DQN / Breakout: the Q-value of each of the 4 actions, the chosen one highlighted.
  * PPO / BipedalWalker: the 4 joint torques the policy outputs at every step.

Several checkpoints can be shown side by side, e.g. a "watch it learn" video or an
ablation comparison. Each video is saved as MP4 (full length, for slides/report)
and as a short, small GIF (for the README).

    # one agent
    python src/record_video.py --ckpts runs/dqn_eps_slow_seed1/checkpoints/final.pt --titles "DQN" --name dqn_best

    # side by side
    python src/record_video.py --ckpts a.pt b.pt c.pt --titles "0 steps" "100k" "500k" --name dqn_watch_it_learn

    # all the videos used in the README (reads runs/, writes results/)
    python src/record_video.py --preset all
"""

import argparse
import glob
import os
import sys

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dqn_breakout import QNetwork, make_env as make_breakout  # noqa: E402
from ppo_bipedal import Agent, RunningMeanStd, normalize_obs  # noqa: E402

DQN_ACTIONS = ["NOOP", "FIRE", "RIGHT", "LEFT"]
PPO_JOINTS = ["hip 1", "knee 1", "hip 2", "knee 2"]
BLUE, ORANGE, INK, INK2, BG, TRACK = (224, 125, 37), (48, 114, 244), (25, 25, 25), (102, 102, 102), (255, 255, 255), (235, 235, 235)  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def text(img, s, xy, scale=0.5, color=INK, bold=False):
    cv2.putText(img, s, xy, FONT, scale, color, 2 if bold else 1, cv2.LINE_AA)


def info_panel(width, title, status, labels, values, vmin, vmax, highlight=None, centered=False, shown=None):
    """A white strip with a title, a status line and one horizontal bar per label.
    `shown` (optional) are the numbers printed next to the bars, if different from the bar values."""
    shown = values if shown is None else shown
    h = 52 + 22 * len(labels)
    img = np.full((h, width, 3), BG, np.uint8)
    text(img, title, (10, 20), 0.55, INK, bold=True)
    text(img, status, (10, 40), 0.45, INK2)
    bar_x, bar_w = 78, width - 78 - 60
    for i, (lbl, v, num) in enumerate(zip(labels, values, shown)):
        y = 52 + 22 * i
        text(img, lbl, (10, y + 13), 0.42, INK)
        cv2.rectangle(img, (bar_x, y + 3), (bar_x + bar_w, y + 16), TRACK, -1)
        color = ORANGE if (highlight is not None and i == highlight) else BLUE
        if centered:  # torque in [-1, 1]: bar grows left or right from the middle
            mid = bar_x + bar_w // 2
            end = mid + int(np.clip(v / vmax, -1, 1) * bar_w / 2)
            cv2.rectangle(img, (min(mid, end), y + 3), (max(mid, end), y + 16), color, -1)
            cv2.line(img, (mid, y + 1), (mid, y + 18), INK2, 1)
        else:
            frac = np.clip((v - vmin) / max(vmax - vmin, 1e-6), 0, 1)
            cv2.rectangle(img, (bar_x, y + 3), (bar_x + int(frac * bar_w), y + 16), color, -1)
        text(img, f"{num:+.3f}", (bar_x + bar_w + 6, y + 14), 0.42, INK)
    return img


def stack_panel(frame_rgb, panel_bgr, width, ended_label=None):
    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    frame = cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_NEAREST)
    if ended_label:  # dim the frozen last frame and stamp the result on it
        frame = (frame * 0.45 + 255 * 0.55).astype(np.uint8)
        (tw, th), _ = cv2.getTextSize(ended_label, FONT, 0.8, 2)
        text(frame, ended_label, ((width - tw) // 2, frame.shape[0] // 2), 0.8, INK, bold=True)
    return np.vstack([frame, panel_bgr])


# ----------------------------------------------------------------------------
# Rollouts: play one episode and return the annotated frames
# ----------------------------------------------------------------------------
def rollout_dqn(ckpt_path, title, width, max_steps, seed, eps=0.01):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = QNetwork(ck["n_actions"])
    net.load_state_dict(ck["model"])
    net.eval()
    env = make_breakout(ck["args"]["env_id"], ck["args"].get("sticky_actions", 0.0), render_mode="rgb_array")
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    # Q-values of the 4 actions are usually close (the action changes the value only a little),
    # so bars show Q - mean(Q) (the "advantage" of each action); the printed number is the raw Q.
    frames, score, adv_scale = [], 0.0, 1e-3
    for t in range(max_steps):
        with torch.no_grad():
            q = net(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
        # tiny epsilon (standard for Atari evaluation) so the agent can't get stuck forever
        a = int(rng.integers(4)) if rng.random() < eps else int(q.argmax())
        adv = q - q.mean()
        adv_scale = max(adv_scale * 0.97, float(np.abs(adv).max()))  # slowly adapting scale
        panel = info_panel(width, title, f"score {score:.0f}   step {t}   bars: Q - mean Q", DQN_ACTIONS, adv,
                           -adv_scale, adv_scale, highlight=a, centered=True, shown=q)
        frames.append(stack_panel(env.render(), panel, width))
        obs, r, term, trunc, info = env.step(a)
        score += info.get("raw_reward", r)
        if (term or trunc) and info.get("game_over", True):
            break
        if term or trunc:  # lost a life: continue the same game
            obs, _ = env.reset()
    last = env.render()
    env.close()
    end = stack_panel(last, info_panel(width, title, f"score {score:.0f}   step {len(frames)}", DQN_ACTIONS, q - q.mean(),
                                         -adv_scale, adv_scale, centered=True, shown=q),
                      width, ended_label=f"GAME OVER - {score:.0f}")
    return frames, end, score


def rollout_ppo(ckpt_path, title, width, max_steps, seed):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    agent = Agent(ck["obs_dim"], ck["act_dim"])
    agent.load_state_dict(ck["model"])
    agent.eval()
    rms = RunningMeanStd((ck["obs_dim"],))
    rms.load_state_dict(ck["obs_rms"])
    norm = ck["args"].get("norm_obs", True)
    env = gym.make(ck["args"]["env_id"], render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames, ret, fell = [], 0.0, False
    for t in range(max_steps):
        with torch.no_grad():  # deterministic: use the mean of the Gaussian policy
            a = agent.actor_mean(torch.tensor(normalize_obs(obs[None], rms, norm)))[0].numpy()
        a = np.clip(a, -1, 1)
        panel = info_panel(width, title, f"return {ret:7.1f}   step {t}", PPO_JOINTS, a, -1, 1, centered=True)
        frames.append(stack_panel(env.render(), panel, width))
        obs, r, term, trunc, _ = env.step(a)
        ret += r
        if term or trunc:
            fell = term and r <= -100
            break
    last = env.render()
    env.close()
    label = f"FELL - {ret:.0f}" if fell else f"FINISHED - {ret:.0f}"
    end = stack_panel(last, info_panel(width, title, f"return {ret:7.1f}   step {len(frames)}", PPO_JOINTS, a, -1, 1,
                                       centered=True), width, ended_label=label)
    return frames, end, ret


# ----------------------------------------------------------------------------
# Composing and saving
# ----------------------------------------------------------------------------
def compose(panels, header=None):
    """Yields side-by-side frames one at a time (keeps memory low).
    panels: list of (frames, end_frame); shorter episodes freeze on their end frame."""
    n = max(len(f) for f, _ in panels)
    gap = np.full((panels[0][1].shape[0], 8, 3), BG, np.uint8)
    for i in range(n + 20):  # +20: hold the final state for a moment
        row = []
        for frames, end in panels:
            row += [frames[i] if i < len(frames) else end, gap]
        img = np.hstack(row[:-1])
        if header:
            bar = np.full((34, img.shape[1], 3), BG, np.uint8)
            text(bar, header, (10, 23), 0.6, INK, bold=True)
            img = np.vstack([bar, img])
        yield img


def save(frames_bgr, name, out_dir, fps, gif_seconds, gif_scale, gif_every):
    """Streams frames into an MP4 (full length) and keeps a short, small subset for the GIF."""
    os.makedirs(os.path.join(out_dir, "videos"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "gifs"), exist_ok=True)
    mp4 = os.path.join(out_dir, "videos", f"{name}.mp4")
    writer = imageio.get_writer(mp4, fps=fps, macro_block_size=1)
    gif_frames, n_gif, count, last = [], int(gif_seconds * fps), 0, None
    for f in frames_bgr:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        writer.append_data(rgb[: h - h % 2, : w - w % 2])  # MP4 needs even dimensions
        small = None
        if count < n_gif and count % gif_every == 0:
            small = cv2.resize(rgb, (int(w * gif_scale), int(h * gif_scale)), interpolation=cv2.INTER_AREA)
            gif_frames.append(small)
        last, count = rgb, count + 1
    writer.close()
    if count > n_gif:  # GIF was cut short: end it on the final result
        small_last = cv2.resize(last, (int(last.shape[1] * gif_scale), int(last.shape[0] * gif_scale)),
                                interpolation=cv2.INTER_AREA)
        gif_frames += [small_last] * 10
    gif = os.path.join(out_dir, "gifs", f"{name}.gif")
    imageio.mimsave(gif, gif_frames, duration=1000 * gif_every / fps, loop=0)
    print(f"  {mp4}  ({count} frames)\n  {gif}  ({os.path.getsize(gif) / 1e6:.1f} MB)")


def make_video(algo, ckpts, titles, name, out_dir, header=None, width=None, max_steps=None, seed=0,
               gif_seconds=None, gif_scale=None):
    is_dqn = algo == "dqn"
    width = width or (330 if is_dqn else 420)
    max_steps = max_steps or (4000 if is_dqn else 1600)
    panels = []
    for ck, title in zip(ckpts, titles):
        if is_dqn:
            frames, end, score = rollout_dqn(ck, title, width, max_steps, seed)
        else:
            frames, end, score = rollout_ppo(ck, title, width, max_steps, seed)
        print(f"  {title:28s} {len(frames):5d} steps, score {score:.1f}")
        panels.append((frames, end))
    gif_scale = gif_scale or (0.6 if len(ckpts) == 1 else 0.5)
    fps = 15 if is_dqn else 50  # Breakout: 60 Hz / frame-skip 4;  BipedalWalker: 50 Hz
    save(compose(panels, header), name, out_dir, fps,
         gif_seconds or (40 if is_dqn else 20), gif_scale, 1 if is_dqn else 2)


# ----------------------------------------------------------------------------
# Presets: the videos used in the README
# ----------------------------------------------------------------------------
def ckpt(runs_dir, run, name):
    hits = glob.glob(os.path.join(runs_dir, "**", run, "checkpoints", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{run}/checkpoints/{name} not found under {runs_dir}")
    return hits[0]


def presets(runs_dir, out_dir, which):
    jobs = {
        "dqn_watch_it_learn": dict(
            algo="dqn", header="DQN on Breakout: the same agent after 0, 100k, 250k and 500k training steps",
            ckpts=[ckpt(runs_dir, "dqn_baseline_seed1", f) for f in
                   ["step_0.pt", "step_100000.pt", "step_250000.pt", "step_500000.pt"]],
            titles=["0 steps (random)", "100k steps", "250k steps", "500k steps"], width=260),
        "dqn_best": dict(
            algo="dqn", ckpts=[ckpt(runs_dir, "dqn_eps_slow_seed1", "final.pt")],
            titles=["DQN - slow exploration, 500k"], width=420),
        "dqn_target_compare": dict(
            algo="dqn", header="DQN target-network update: every 100 vs 1,000 vs 10,000 steps (all after 500k)",
            ckpts=[ckpt(runs_dir, r, "final.pt") for r in
                   ["dqn_target_fast_seed1", "dqn_baseline_seed1", "dqn_target_slow_seed1"]],
            titles=["fast (100)", "baseline (1,000)", "slow (10,000)"], width=300),
        "ppo_watch_it_learn": dict(
            algo="ppo", header="PPO on BipedalWalker: the same agent after 0, 100k, 250k and 500k training steps",
            ckpts=[ckpt(runs_dir, "ppo_baseline_seed1", f) for f in
                   ["step_0.pt", "step_100000.pt", "step_250000.pt", "final.pt"]],
            titles=["0 steps (random)", "100k steps", "250k steps", "500k steps"], width=360),
        "ppo_best": dict(
            algo="ppo", ckpts=[ckpt(runs_dir, "ppo_gae_090_seed1", "final.pt")],
            titles=["PPO - GAE lambda 0.90, 500k"], width=600),
        "ppo_clip_compare": dict(
            algo="ppo", header="PPO clipping range after 500k steps: tight 0.1 vs 0.2 vs loose 0.4 vs no clipping",
            ckpts=[ckpt(runs_dir, r, "final.pt") for r in
                   ["ppo_clip_tight_seed1", "ppo_baseline_seed1", "ppo_clip_loose_seed1", "ppo_clip_none_seed1"]],
            titles=["tight (0.1)", "baseline (0.2)", "loose (0.4)", "no clipping"], width=360),
    }
    for name, job in jobs.items():
        if which in ("all", name):
            print(name)
            make_video(name=name, out_dir=out_dir, **job)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default=None, help="'all' or one preset name (see presets())")
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--algo", choices=["dqn", "ppo"], default=None, help="inferred from the checkpoint path if omitted")
    p.add_argument("--ckpts", nargs="+")
    p.add_argument("--titles", nargs="+")
    p.add_argument("--name", default="video")
    p.add_argument("--header", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=None)
    a = p.parse_args()
    if a.preset:
        presets(a.runs_dir, a.out_dir, a.preset)
        return
    algo = a.algo or ("dqn" if "dqn" in a.ckpts[0] else "ppo")
    make_video(algo, a.ckpts, a.titles or [os.path.basename(c) for c in a.ckpts], a.name, a.out_dir,
               header=a.header, seed=a.seed, max_steps=a.max_steps)


if __name__ == "__main__":
    main()

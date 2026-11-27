| experiment | episodes | final return (last 50 ep, mean ± std) | best episode | key diagnostic |
|---|---|---|---|---|
| dqn_baseline | 1117 | 47.7 ± 55.3 | 375 | Q(held-out) end 2.40, TD loss end 0.0253 |
| dqn_eps_aggressive | 1067 | 47.8 ± 37.4 | 301 | Q(held-out) end 2.75, TD loss end 0.0231 |
| dqn_eps_slow | 1073 | 56.4 ± 35.1 | 265 | Q(held-out) end 3.08, TD loss end 0.0190 |
| dqn_target_fast | 1016 | 34.2 ± 11.7 | 74 | Q(held-out) end 2.22, TD loss end 0.0170 |
| dqn_target_slow | 1935 | 29.5 ± 9.2 | 238 | Q(held-out) end 0.76, TD loss end 0.0037 |
| ppo_baseline | 508 | 224.8 ± 119.4 | 289 | mean KL 0.0082 (max 0.013), entropy end 2.84, falls in last 50: 11 |
| ppo_clip_loose | 361 | 248.7 ± 13.1 | 261 | mean KL 0.0337 (max 0.218), entropy end 0.13, falls in last 50: 0 |
| ppo_clip_none | 542 | 118.1 ± 126.5 | 241 | mean KL 3.0424 (max 13.319), entropy end -3.51, falls in last 50: 22 |
| ppo_clip_tight | 375 | 235.2 ± 70.3 | 265 | mean KL 0.0026 (max 0.004), entropy end 2.42, falls in last 50: 3 |
| ppo_gae_090 | 455 | 252.9 ± 76.3 | 278 | mean KL 0.0082 (max 0.013), entropy end 3.03, falls in last 50: 3 |
| ppo_gae_099 | 397 | 205.7 ± 100.7 | 264 | mean KL 0.0074 (max 0.012), entropy end 3.26, falls in last 50: 10 |

[![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Josh012006/badge.svg)](https://hub.xerj.org/contributors/Josh012006)

# The agent's behavior over different difficulty levels

### Behavior of the model trained for easy mode

<table align="center">
  <tr>
    <td align="center">
      <img src="public/easy/demo_easy_easy.gif" alt="Demo">
      <br>
      <em>Behavior on an easy level world using the model trained for the easy mode.</em>
    </td>
    <td align="center">
      <img src="public/easy/demo_easy_medium.gif" alt="Demo">
      <br>
      <em>Behavior on a medium level world using the model trained for the easy mode.</em>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="public/easy/demo_easy_hard.gif" alt="Demo">
      <br>
      <em>Behavior on a hard level world using the model trained for the easy mode.</em>
    </td>
  </tr>
</table>

<br>

### Behavior of the model trained for medium mode

<table align="center">
  <tr>
    <td align="center">
      <img src="public/medium/demo_medium_easy.gif" alt="Demo">
      <br>
      <em>Behavior on an easy level world using the model trained for the medium mode.</em>
    </td>
    <td align="center">
      <img src="public/medium/demo_medium_medium.gif" alt="Demo">
      <br>
      <em>Behavior on a medium level world using the model trained for the medium mode.</em>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="public/medium/demo_medium_hard.gif" alt="Demo">
      <br>
      <em>Behavior on a hard level world using the model trained for the medium mode.</em>
    </td>
  </tr>
</table>

<br>

### Behavior of the model trained for hard mode

<table align="center">
  <tr>
    <td align="center">
      <img src="public/hard/demo_hard_easy.gif" alt="Demo">
      <br>
      <em>Behavior on an easy level world using the model trained for the hard mode.</em>
    </td>
    <td align="center">
      <img src="public/hard/demo_hard_medium.gif" alt="Demo">
      <br>
      <em>Behavior on a medium level world using the model trained for the hard mode.</em>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="public/hard/demo_hard_hard.gif" alt="Demo">
      <br>
      <em>Behavior on a hard level world using the model trained for the hard mode.</em>
    </td>
  </tr>
</table>


# NanoGoal-RL

NanoGoal-RL is a goal-conditioned reinforcement learning project where a simulated 2D nanorobot that I named **Billy** learns to autonomously reach multiple target positions in a continuous environment while avoiding obstacles. The project focuses on decision-making, trajectory optimization, and control using modern reinforcement learning methods.

> **Where things stand.** `main` shows the best results obtained so far, those of **v3**: the models in `models/`, the plots and GIFs in `plots/`, `public/`, `results/` and `videos/`, and the TensorBoard logs in `logs/v3/`. **v4** (a wall-touch penalty) did not improve on them: its models and artifacts are kept next to the v3 ones, in `models/v4/`, `plots/v4/`, `public/v4/`, `results/v4/`, `videos/v4/` and `logs/v4/`, and discussed in "v4: the wall-touch penalty".
>
> The *code* on this branch is v4's (wall-touch penalty `-0.4`, per-pool expansion rates, resumable checkpoints, fast LSTM update). The v3 models were trained without the penalty, so evaluating them here gives the same success rates but returns that include it; retraining v3 exactly means checking out the `v3` branch.

## Motivation

Controlling robots at very small scales is challenging due to limited sensing, noisy dynamics, and constrained actuation. NanoGoal-RL explores how goal-conditioned reinforcement learning can be used to learn flexible control policies that generalize across many objectives, which is a key requirement for future nano-robotic systems.

## Project Overview

The project simulates a nanorobot moving in a 2D continuous space. At each episode, a target position is randomly generated. The agent receives both its current state and the goal as input and must learn a policy capable of reaching any target efficiently.

Key ideas explored:
- Goal-conditioned reinforcement learning
- Curriculum based learning
- Continuous control
- Autonomous decision-making
- Simulation-based robotics
- Partially observable Markov decision processes (POMDPs) — the agent never sees the full world, only a local lidar reading and its position relative to the goal
- Memory-augmented policies — giving the agent a recurrent hidden state so it can remember what it was doing (e.g. mid-detour around a wall) instead of reacting only to the current observation

## Environment

- Observation space: they are mostly normalized to make learning more easy
  - Robot position `(x, y)`
  - Distance to goal `(x_delta_goal, y_delta_goal)`
  - Velocity and orientation relative to the $x$-axis `(v, theta)`
  - Distance to walls in 16 directions from agent
- Action space:
  - Changes to the orientation `dtheta`
  - Variation to the velocity `dv`
- Reward:
  - Negative changes in the velocity and orientation to prevent the agent from spining too much and encourage it to keep a more direct trajectory
  - Touching the white or red cells generated at random places and moving in the blood like liquid gives a penalty (greater penalty for white cells)
  - (v4 and later, not in v3) Touching a wall (any step where the agent's move is blocked by a wall or forced to slide along it) gives a small penalty, so that hugging walls never pays, even when it still makes progress toward the goal
  - Positive reward when the agent reduces the distance between it and the goal
  - Extra bonus (proportional to the gain) each time the agent gets closer to the goal than it has ever been during the episode
  - Small penalty at every step to push the agent to keep moving, larger when it didn't get closer to the goal during that step
  - Positive reward when the goal is reached
  - Negative reward when truncated or the agent goes out of the blood vessel's boundaries (out of the window)
- Episode termination:
  - Goal reached
  - Nanorobot out of the bounds of the environment
  - Maximum number of steps exceeded

## Methods and References

As of v3, the agent is trained using Recurrent Proximal Policy Optimization (RecurrentPPO), via the `sb3-contrib` library. This is standard PPO with an LSTM (Long Short-Term Memory) layer added inside the policy and value networks, giving the agent a hidden state that persists across timesteps within an episode. Instead of reacting only to the current observation, the agent can now carry information forward — such as "I am currently escaping a wall" — which earlier versions of the project (plain PPO, purely feedforward) had no way to represent.

The implementation relies on standard RL libraries to ensure reproducibility and clarity.


Key papers this project builds on — read before implementing the
corresponding phase.

- [x] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).
  *Proximal Policy Optimization Algorithms*. arXiv.
  [PDF](https://arxiv.org/pdf/1707.06347.pdf)
  Core policy optimization method — introduces PPO, a stable and sample-efficient
  policy gradient algorithm using a clipped surrogate objective to limit destructive
  policy updates.

- [x] Hausknecht, M., & Stone, P. (2015).
  *Deep Recurrent Q-Learning for Partially Observable MDPs*. arXiv.
  [PDF](https://arxiv.org/pdf/1507.06527.pdf)
  Core memory architecture — introduces the integration of LSTM networks into deep reinforcement learning to handle partial observability (POMDPs), proving that recurrence allows agents to maintain state history over time when sensors are limited.

- [x] Kapturowski, S., Ostrovski, G., Quan, J., Munos, R., & Dabney, W. (2019).
  *Recurrent Experience Replay in Distributed Reinforcement Learning*. ICLR 2019.
  [OpenReview](https://openreview.net/forum?id=r1lyTjAqYX)
  Explains the hidden-state staleness problem in recurrent RL — the LSTM's hidden
  state, captured once during rollout collection, becomes increasingly inconsistent
  with the network's weights as those weights keep updating across training. R2D2
  addresses this with a "burn-in" period that recomputes a fresh hidden state before
  learning from a sequence, rather than reusing the stale one.

## Technologies Used

- Python
- NumPy
- Gymnasium
- Stable-Baselines3
- SB3-Contrib
- TensorBoard
- Matplotlib
- Pandas
- Pygame

## Training Infrastructure

- **Provider**: DigitalOcean (initial — discontinued after the GitHub Student Developer Pack partnership ended)
- **CPU**: 2 vCPUs
- **RAM**: 4 GiB
- **Storage**: 80 GiB (DigitalOcean droplet)
- **OS**: Ubuntu Server 24.04 LTS

Despite the move to RecurrentPPO (which adds an LSTM to the policy and value networks), the infrastructure above hasn't changed — training still runs entirely on CPU, not GPU. This is deliberate rather than an oversight, for two reasons. First, reliable GPU availability isn't really within reach on a student budget/Azure for Students credits. Second, and more fundamentally, it likely wouldn't help much here even if it were: this project's bottleneck has consistently been CPU-bound environment simulation (Perlin noise topology generation, collision checks, lidar raycasting) and rollout collection across parallel workers, not the size of the neural network doing backprop. Pairing a GPU with fewer than 4 CPUs would mostly leave it idle waiting on single-threaded `SubprocVecEnv` workers to step the environment, rather than meaningfully speeding up training.

## More on the training process

NanoGoal-RL started, on the `v0` branch (https://github.com/Josh012006/NanoGoal-RL/tree/v0), as a first proof of concept: the agent was trained directly on randomly generated and highly varying worlds — easy, medium and hard all mixed together — for only 800,000 timesteps (~1,300 episodes), nowhere near enough to learn so much at once. The agent could reduce its distance to the target and sometimes hold a continuous trajectory, but rarely actually reached it, often spending a whole episode spinning in circles before making any progress. Two things were driving that behavior: the training conditions (the world itself) varied too much from one episode to the next for anything to stabilize, and there was no curriculum — easy, medium and hard were all being learned at the same time instead of progressively.

`v1` addressed both problems. Using the environment's built-in seed-based reproducibility, I hand-picked 20 seeds per difficulty category and introduced an actual curriculum: 100% easy seeds for the easy stage, a 20%/80% easy/medium mix for medium, and a 10%/20%/70% easy/medium/hard mix for hard. I also introduced a growing pool of seeds per stage — starting at 2 and doubling roughly every 2,000 episodes (~1.2M timesteps) — so the set of worlds the agent trained on didn't change too abruptly episode to episode.

`v2` then replaced the hand-picked seeds with an automated, principled classification. `classify_seeds.py` scores 10,000 seeds by running A* on the discrete grid and summing the total angular deviation (turns ≥ 45°) of the optimal path, which captures how many real wall detours a seed requires rather than just its raw distance. Seeds are split into **easy** (< 46° total deviation), **medium** (46°–270°) and **hard** (> 270°) — yielding roughly 5,549 easy, 1,202 medium and 824 hard reachable seeds out of ~7,575 total. The growing-pool idea from v1 was kept but retuned (pools now start at 4, doubling every 700/1,500/3,000 episodes for easy/medium/hard), with an asymmetric 40%/60% training split so easy (larger pool) needs less coverage than medium/hard. The remaining seeds in each category form a held-out test set used exclusively for evaluation in `eval.py`. v2 also brought a wave of infrastructure work: a precomputed topology cache (near-instant resets instead of recomputing Perlin noise every episode), `SubprocVecEnv` parallel environments, a larger rollout buffer, difficulty-scaled `n_epochs`, a fully automated CI/CD training pipeline (GitHub Actions plus a self-hosted systemd runner, with automatic evaluation, plotting and commits), a switch to a deterministic pure-numpy Perlin noise implementation after the third-party `noise` package was found to be non-deterministic across process launches, a critical cache bug fix (available space was being filtered against an empty topology instead of the real one), and trajectory visualization during rendering.

Even with all of this, v2's final model showed a real limitation on hard difficulty: across training, the success rate oscillated between roughly 0.5 and 0.6 with no clear upward trend, and the mean reward actually declined over the course of the run — training for longer didn't help, unlike what was observed for easy and medium. Looking at the agent's behavior, the pattern was consistent: hard seeds often require the agent to make a large turn that momentarily points it away from the target, and because the policy was purely feedforward (PPO with an MLP), it only ever reacts to the CURRENT observation — it has no way to remember that it is mid-detour. A few steps into turning away from a wall, the agent effectively "forgets" why it turned and drifts back toward the same wall it was trying to get around. **That's the problem this version of the project (v3) is trying to solve.**

`v3` attacked that problem by giving the agent a memory. The training algorithm moved from `PPO` to `RecurrentPPO` (`sb3-contrib`, `MultiInputLstmPolicy`), which adds an LSTM to the policy and value networks so that a hidden state persists across the timesteps of an episode, and the lidar was widened (8 → 16 rays, range 20 → 60 grid cells) so walls are detected earlier. Training a recurrent policy stably took more than swapping the class, though: a first easy run saw its success rate peak around 9–10M timesteps and then decline. I attribute it to two things — the LSTM's hidden state being captured once per rollout and then reused, stale, across every PPO epoch (a problem for episodes of up to 800 steps cut into small minibatches), and the policy's entropy collapsing unopposed since `ent_coef` was 0 — and retuned accordingly: `batch_size` 2,000 (larger than an episode), fewer `n_epochs` (8/8/10), `ent_coef=0.01`, `clip_range=0.1` and a linearly decaying learning rate (the final values are in "Training Hyperparameters"). Re-running easy with them fixed the decline. v3 also slowed the seed pools' expansion (1,500/4,000/10,000 episodes for easy/medium/hard), kept a checkpoint every 100,000 timesteps (the last 10), and cut the environment's cost with numba JIT compilation of the lidar, the reset-time navigability check and the wall collisions. On the engineering side, the library code moved into an installable `nanogoal_rl` package.

The results were a clear step forward. On medium, the agent already had a high success rate after only ~29M timesteps (out of a 200M budget) with the seed pool fully covered, so I stopped there. On hard, where `PPO` had plateaued around 0.5–0.6, the recurrent agent now makes large turns around walls, turning its back on the target for a long stretch before being pulled back in: memory (plus the longer lidar) was enough to escape the local reward trap. I stopped the hard run at 151.3M timesteps (out of 400M, ~26 days on the VM) once the success rate stopped rising. The best checkpoint reached about 69 % success on hard seeds, with no more out-of-bounds episodes, and the hard model also secures 95 %+ on easy and medium seeds.

What is left is a different kind of failure. Every remaining failure on hard is a timeout: the agent finds a good route around the walls but stays too close to them and ends up stuck against one a short distance from the target (seed 1296 is a clear example). A quick measurement on 120 hard episodes with the final v3 hard model shows how lopsided it is: successful episodes spend about 5 steps in contact with a wall on average (~1 % of their steps), failed ones about 470 of ~790. And nothing in the reward discourages it — only collisions with blood cells were penalized, never walls. **That's the problem v4 tried to solve.**

`v4` adds the missing signal: a penalty (`-0.4`) on every step where the agent's move is blocked by a wall or forces it to slide along one. The value comes from that same measurement: the best progress reward on a free step is about `+0.1`, so hugging a wall never pays; a successful episode loses only about 2 points to it (against `+100` for reaching the goal), while an episode stuck against a wall loses about 180; and an untrained agent, which touches walls 13–17 % of the time, pays about 0.05–0.07 per step on average, which does not drown early learning. (A first version of v4 used `-0.2`; the evaluation of that run showed timeouts spent largely against walls on medium and hard seeds, and the penalty was raised to `-0.4`. `-1.0` was ruled out: it would cost ten times what a free step can earn and would dominate the signal at the start of training.) Since a new reward changes what every stage learns, the whole curriculum is retrained, starting back from the easy level so that wall avoidance is ingrained in the prior behavior that medium and hard build on. I also made the seed pools grow faster so they reach their full size sooner (v3's hard run alone lasted ~26 days); this change was later reverted and replaced by per-pool rates (see "What changed in v4" and "v4: the wall-touch penalty"). If the diagnosis is right, the stuck-near-the-target failures should largely disappear and the success rate on hard should move well above v3's ~68 %. It didn't (see "v4: the wall-touch penalty").

### What changed in v3 (the models in `models/`)

- **Switched the training algorithm from PPO to RecurrentPPO**: `"MultiInputPolicy"` → `"MultiInputLstmPolicy"` (via `sb3-contrib`), adding an LSTM to the policy and value networks so the agent can carry a hidden state across timesteps within an episode. This is the direct attempt at fixing the memorylessness problem described above (see Hausknecht & Stone, 2015, DRQN, in Methods and References).
- **Widened the agent's perception**: the lidar now casts 16 rays instead of 8, with its range extended from 20 to 60 grid cells, so walls can be detected earlier and from more directions.
- **Slowed the curriculum's seed-pool expansion** (700/1,500/3,000 → 1,500/4,000/10,000 episodes for easy/medium/hard) to keep each pool size stable for longer given the added recurrent state.
- **Increased the medium-difficulty training budget** from 150M to 200M timesteps.
- **Training still runs entirely on CPU** (see Training Infrastructure above) — the switch to RecurrentPPO didn't come with a move to GPU.
- **Renamed saved model files** from `ppo_nanogoal_*` to `ppo_lstm_*` to make the architecture explicit and avoid ever loading a v2-era (non-recurrent) checkpoint into RecurrentPPO by mistake — the two architectures are not compatible, so `easy` had to be retrained from scratch under v3 before `medium`/`hard` can chain off it again.
- **`eval.py`/`visual_eval.py` now manage the LSTM's hidden state explicitly**: reset at the start of every episode, carried across steps within it — required by `RecurrentPPO`, meaningless for plain `PPO`.
- **Refactored `saving_plots.py`'s CLI**: replaced positional numeric arguments (`0`/`1`/`2` for difficulty, a raw `0`/`1` flag) with named `--model`/`--seed` options mirroring `eval.py`/`visual_eval.py`'s own convention, removing an entire class of hard-to-read, easy-to-mis-order invocations.
- **Reworked the seed-coverage metrics**: `SeedCoverageCallback` no longer logs the raw `unique_seen` seed count (kept only the normalized `pct_unique_seen`), and now also logs a live per-category `success_rate` — the fraction of episodes on already-seen easy/medium/hard seeds that ended in success — giving more direct visibility into curriculum progress than seed coverage alone.
- **Pinned `numpy` to `2.4.1` instead of `2.4.0`**: `2.4.0` was yanked from PyPI shortly after release over a backward-compatibility bug (a typo in `SeedlessSequence` breaking wheels built against `numpy < 2.4.0` via the `random` Cython API), which pip surfaces as an install-time warning. `2.4.1` is the immediate patch release that fixes exactly that bug and nothing else.
- **Retuned `n_steps`/`batch_size`/`n_epochs` per curriculum stage** to address an LSTM hidden-state staleness issue found by inspecting `sb3-contrib`'s source (see "Final analysis of v3" below for the full mechanism): `batch_size` raised from 200 to 2,000 — roughly 2.5x the 800-step maximum episode length — so a whole episode fits inside a single minibatch far more often instead of getting sliced mid-sequence, and `n_epochs` brought down (10/15/20 → 8/8/10) to further limit how many gradient steps reuse a captured, increasingly-outdated hidden state before the next rollout refreshes it.
- **Added an entropy bonus and tightened the trust region**: `ent_coef` raised from its 0.0 default to `0.01`, and `clip_range` lowered from 0.2 to `0.1`, after a longer easy training run showed entropy collapsing continuously from step 0 (nothing was opposing it) alongside a late-training blow-up in `policy_gradient_loss` and `value_loss` — a well-documented general PPO instability mode, independent of the LSTM-specific staleness issue above.
- **Switched `learning_rate` from a flat per-stage value to a `LinearSchedule`** that decays over each stage's own training budget instead of staying constant for the full training steps of a stage — chosen over an unconditionally lower flat rate since the first several million steps of training were working fine at the original rate.
- **Increased checkpoint retention**: `KeepLastTwoCheckpoints` renamed to `KeepLastNCheckpoints` with a configurable `keep_last_n` (now 10, up from a hardcoded 2), giving much more room to go back and recover a pre-regression checkpoint if a run degrades late, instead of being stuck with only the most recent two.
- **Restructured the library code into a `nanogoal_rl` package**: `env.py`, `utils.py`, `perlin_noise.py`, `checkpoint_callback.py` and `seed_coverage_callback.py` moved into `nanogoal_rl/`, whose `__init__.py` exposes `NanoEnv` and registers the `Nano-v0` Gymnasium id under the new `nanogoal_rl.env:NanoEnv` entry point (the old `env:NanoEnv` string would have broken silently, since nothing calls `gym.make` day to day). The scripts at the repository root import from the package; all training, evaluation and plotting commands are unchanged. The package is also installable with `pip install -e .` (new `pyproject.toml`).

### What changed in v4 (the code on this branch, the models in `models/v4/`)

- **Added a wall-touch penalty**: the agent now receives `-0.4` on every step where its move overlaps a wall (blocked, or forced to slide along it). The value is the new `__penalty_wall_touch` attribute defined in `NanoEnv.__init__` next to the blood-cell penalties, and it is applied in `step()`; contact is reported by the JIT-compiled collision routine, whose resolved positions are unchanged.
- **Seed pools now expand at their own rate**: each pool doubles every `NanoEnv.EXPAND_EVERY[category]` episodes of a worker: **easy 1,500, medium 4,000, hard 10,000**, whatever the stage being trained. Before, the rate depended on the *stage* and was shared by all the pools of that stage (in the hard stage, the easy and medium pools also doubled every 10,000 episodes in v3, and every 4,000 in the first v4 run, which was not meaningful: an easy pool has no reason to grow at the pace of the hard one). A first v4 run had sped everything up (1,000 / 2,000 / 4,000 by stage); the rates of the v3 pools are now back, applied per pool. Expansion rates are saved in the checkpoints, and `--resume` refuses a checkpoint whose pool sizes don't match the current rates (otherwise the pools would silently jump, possibly shrink). Note that the easy stage also goes back to 1,500 (it used 1,000 in the first v4 run) if it is trained again.
- **Hard stage budget and learning rate matched to the pools' growth**: with a 10,000-episode rate, the hard pool only reaches its full size after ~75M timesteps (9 doublings; ~1,230 episodes per worker per million steps), against ~30M in the first v4 run. The hard budget goes from 100M to **150M** timesteps, leaving about as many steps on the full pool as the v3 run had (~75M). The learning rate goes `1e-5 → 7e-6` over these 150M instead of `1e-5 → 2e-6` over 100M: this is exactly the learning rate the v3 run saw over its first 150M steps (it was scheduled over 400M and stopped at 151M), so the rate no longer falls while the curriculum is still growing. Medium keeps its 60M budget and its `5e-5 → 1e-5` schedule: with the per-pool rates its pool is full after ~20M steps (medium stage).
- **Each stage now counts its timesteps from 0**: medium and hard call `learn(..., reset_num_timesteps=True)` instead of continuing the counter of the checkpoint they load (12M for medium). TensorBoard curves, checkpoint names (`ppo_medium_<steps>_steps`) and the callbacks' 100k milestones are therefore relative to each stage's own budget, and the runs are written to `logs/easy_1`, `logs/medium_1` and `logs/hard_1`. The learning-rate schedules also run over their full range from the first update (before, medium's started at ~4e-5 instead of 5e-5, because SB3 computes the schedule's progress from the counter).
- **Faster PPO updates (`nanogoal_rl/fast_lstm.py`)**: sb3-contrib runs the LSTM one timestep at a time in a Python loop whenever a minibatch contains an episode start, which was nearly always the case here, so the update took ~89% of a training cycle while the CPUs were mostly idle. The three training scripts now call `fast_lstm.apply()`, which replaces that loop by a single `nn.LSTM` call per sequence (the state reset is applied once at the start of the sequence, which is the only place a reset can occur in sb3-contrib's buffers). It computes the same function (outputs identical, gradients equal up to ~1e-6 float rounding), is not stored in the saved models (checkpoints load with or without it), and switches itself off with a warning if the installed sb3-contrib is not 2.7.x or its equivalence self-test fails. On a 2-vCPU machine this multiplies the training throughput by roughly 6. Runs are still bit-reproducible with respect to each other, but not bit-identical to runs made before this change.
- **Resumable checkpoints**: a checkpoint is no longer just the policy but a folder holding `policy.zip` (a regular SB3 model) next to `resume_state.json` (curriculum, learning rate, target, ...) and `runtime_state.pkl` (episodes in progress, LSTM states, random generators), so a resumed run is bit-for-bit identical to an uninterrupted one. Every checkpoint is kept (`keep_all=True` in the training scripts), and a stopped or crashed training can be resumed from any of them with `--resume`, the learning rate simply carrying on along its schedule. `models/` still only holds policies. Details in "Checkpoints and resuming a training" below.

### Checkpoints and resuming a training

**Layout.** Every 100,000 timesteps (and once more when training ends) the training scripts write a checkpoint folder:

```
checkpoints/<stage>/<RUN_ID>/ppo_<stage>_<timesteps>_steps/
    policy.zip           # the policy, exactly what model.save() produces (weights + optimizer)
    resume_state.json    # everything else needed to resume the run
    runtime_state.pkl    # the episodes in progress, LSTM states and random generators (exact resume)
```

All of them are kept (`keep_all=True` in the three training scripts; `ResumableCheckpointCallback(..., keep_all=False, keep_last_n=N)` goes back to keeping only the last N). Each checkpoint weighs about 7.5 MB, so a 60M-timestep medium stage takes roughly 4.5 GB and a 150M-timestep hard run would take roughly 11 GB (the folder is git-ignored); the callback prints a warning when less than 5 GB of disk is left. A checkpoint is written at the start of a rollout, right after a PPO update, so the policy, the optimizer and the timestep counter are consistent, and it is written to a hidden temporary folder then renamed, so a process killed in the middle of a save never leaves a half-written checkpoint. A checkpoint that cannot be written (disk full) is reported in the log but does not stop the training.

**Policy versus state.** `policy.zip` is a plain model: copy it to `models/ppo_lstm_<stage>.zip` and it is *the* model of that stage, or point `eval.py` / `visual_eval.py` at it with `--policy` (below). `models/` only ever holds policies, as before. `resume_state.json` and `runtime_state.pkl` are only read when resuming. `resume_state.json` stores:

- the **curriculum**, for every worker: the episode counter (which fixes the current size of the easy / medium / hard seed pools), the position of its seed-drawing stream, the per-seed visit counts and the per-category success statistics (so `SeedCoverageCallback`'s curves and histograms stay continuous). The top of the file gives the pool sizes at that point and the sizes they grow to;
- the **learning rate** in use and the **schedule** it follows (start, end, budget);
- the run's **target** (the timestep it aims for), its number of timesteps and PPO updates, the TensorBoard folder it writes to, the hyper-parameters in force, the commit, the run ID and the library versions.

`runtime_state.pkl` holds what is in flight at the moment of the checkpoint: for each worker the **episode in progress** (world seed, positions of the agent, target and cells, velocity, orientation, clock, trail, and the monitor's running reward), the last observation, the **LSTM states** of the policy, the episode-start flags, and the global random generators (action sampling, minibatch shuffling).

**Resuming.** Add `--resume <checkpoint folder>` to the training script of the stage:

```bash
python train_medium.py --resume checkpoints/medium/<RUN_ID>/ppo_medium_<timesteps>_steps
```

The run goes on from that checkpoint: same policy and optimizer, same timestep counter (the new checkpoints are named by absolute timesteps), same seed pools, and the learning rate keeps following its schedule as if nothing had happened. It stops at the checkpoint's own target, unless `--total-timesteps N` gives another one: raising it extends a run past its original budget, and the learning rate then stays at the schedule's final value (e.g. resuming a finished medium run, whose schedule ended at 1e-5, keeps 1e-5 until the end). TensorBoard keeps appending to the run's own folder, so the curves continue. A summary of where the run picks up is printed first, together with consistency checks; a checkpoint of another stage, without state, or built on different seed pools is refused with an explicit message. The resumed run may use a different number of workers (the pools stay where they were; a warning is printed).

**Exact resume.** Thanks to `runtime_state.pkl`, a resumed run goes on from the very same point: every worker is put back in the middle of the episode it was running, the LSTM states and random generators are restored, and the run is **bit-for-bit identical** to the same run left uninterrupted (policy weights, optimizer, curves; checked by comparing an uninterrupted run with one stopped and resumed halfway, on the three stages). Before going on, each restored environment must reproduce exactly the observation the policy had seen; if anything does not match (no `runtime_state.pkl`, a different number of workers, a changed world, an unreadable file...), the resume falls back to starting a new episode in each worker with the LSTM states reset to zero, and says why in the "Episodes" line of the summary it prints. Same learning dynamics in both cases, only the exact trajectory differs in the fallback.

**Starting a stage from another policy.** `--init-from <policy .zip or checkpoint folder>` starts a *fresh* run of medium or hard (counters, curriculum and learning rate from scratch) from that policy instead of the previous stage's `models/ppo_lstm_<stage>.zip`. `--resume` and `--init-from` are mutually exclusive.

**With the CI.** `train.flag` has three optional keys, `resume_easy=`, `resume_medium=` and `resume_hard=`; give one a checkpoint folder (together with the usual `train=true` and `train_<stage>=true`) and `train.sh` passes it to the stage's script. The keys are reset to empty with the other flags once the run is over.

## Training Hyperparameters

Both curricula use the same `RecurrentPPO` configuration, set in `train_easy.py`, `train_medium.py` and `train_hard.py`. Medium and hard each `.load()` the previous stage's checkpoint (`ppo_lstm_easy` → `ppo_lstm_medium` → `ppo_lstm_hard`), so the LSTM-related settings are only actually chosen once, at the easy stage, and simply carried forward through both later stages via the loaded checkpoint. They differ in the budgets and the learning-rate schedules, given below.

### v3 (the models in `models/`)

| Hyperparameter | Easy | Medium | Hard |
|---|---|---|---|
| Policy | `MultiInputLstmPolicy` | `MultiInputLstmPolicy` (loaded from `ppo_lstm_easy`) | `MultiInputLstmPolicy` (loaded from `ppo_lstm_medium`) |
| `n_steps` | `8_000 // n_envs` | `12_000 // n_envs` | `16_000 // n_envs` |
| `batch_size` | 2,000 | 2,000 | 2,000 |
| `n_epochs` | 8 | 8 | 10 |
| `learning_rate` | `LinearSchedule(3e-4 → 5e-5)` | `LinearSchedule(5e-5 → 1e-5)` | `LinearSchedule(1e-5 → 2e-6)` |
| `ent_coef` | 0.01 | 0.01 (inherited) | 0.01 (inherited) |
| `clip_range` | 0.1 | 0.1 (inherited) | 0.1 (inherited) |
| `total_timesteps` | 12,000,000 | 200,000,000 planned, stopped at ~29,000,000 | 400,000,000 planned, stopped at ~151,300,000 |
| `device` | `cpu` | `cpu` | `cpu` |
| `lstm_hidden_size` | 256 (default) | 256 (inherited) | 256 (inherited) |
| `n_lstm_layers` | 1 (default) | 1 (inherited) | 1 (inherited) |
| `shared_lstm` | `False` (default) | `False` (inherited) | `False` (inherited) |
| `enable_critic_lstm` | `True` (default) | `True` (inherited) | `True` (inherited) |
| `gamma` | 0.99 (default) | 0.99 (inherited) | 0.99 (inherited) |
| `gae_lambda` | 0.95 (default) | 0.95 (inherited) | 0.95 (inherited) |
| `vf_coef` | 0.5 (default) | 0.5 (inherited) | 0.5 (inherited) |
| `max_grad_norm` | 0.5 (default) | 0.5 (inherited) | 0.5 (inherited) |

The medium and hard runs were stopped before their planned budget (see their sections below), so their learning rates only went part of the way down their schedules: the hard one ended at about `7e-6`. The seed pools of v3 grew at a rate that depended on the stage (every 1,500 / 4,000 / 10,000 episodes of a worker for the easy / medium / hard stages, shared by all the pools of the stage).

### v4 (the models in `models/v4/`)

| Hyperparameter | Easy | Medium | Hard |
|---|---|---|---|
| Policy | `MultiInputLstmPolicy` | `MultiInputLstmPolicy` (loaded from `ppo_lstm_easy`) | `MultiInputLstmPolicy` (loaded from `ppo_lstm_medium`) |
| `n_steps` | `8_000 // n_envs` | `12_000 // n_envs` | `16_000 // n_envs` |
| `batch_size` | 2,000 | 2,000 | 2,000 |
| `n_epochs` | 8 | 8 | 10 |
| `learning_rate` | `LinearSchedule(3e-4 → 5e-5)` | `LinearSchedule(5e-5 → 1e-5)` | `LinearSchedule(1e-5 → 7e-6)` |
| `ent_coef` | 0.01 | 0.01 (inherited) | 0.01 (inherited) |
| `clip_range` | 0.1 | 0.1 (inherited) | 0.1 (inherited) |
| `total_timesteps` | 12,000,000 | 60,000,000 | 150,000,000 |
| `device` | `cpu` | `cpu` | `cpu` |
| `lstm_hidden_size` | 256 (default) | 256 (inherited) | 256 (inherited) |
| `n_lstm_layers` | 1 (default) | 1 (inherited) | 1 (inherited) |
| `shared_lstm` | `False` (default) | `False` (inherited) | `False` (inherited) |
| `enable_critic_lstm` | `True` (default) | `True` (inherited) | `True` (inherited) |
| `gamma` | 0.99 (default) | 0.99 (inherited) | 0.99 (inherited) |
| `gae_lambda` | 0.95 (default) | 0.95 (inherited) | 0.95 (inherited) |
| `vf_coef` | 0.5 (default) | 0.5 (inherited) | 0.5 (inherited) |
| `max_grad_norm` | 0.5 (default) | 0.5 (inherited) | 0.5 (inherited) |

A first v4 hard run used other ones (100,000,000 timesteps, `1e-5 → 2e-6`; pools expanding every 1,000 / 2,000 / 4,000 episodes by stage); its results are compared with the second run in "v4: the wall-touch penalty".

## The results of the training (see `eval.py` for the evaluation code)

These are the results of **v3**, the models in `models/`. Each model is evaluated on 500 held-out seeds of each difficulty (deterministic policy, same seeds for every model); the plots below are produced by `saving_plots.py` from the CSV files in `results/`. The v4 models, tested the same way, are summarized next to them and discussed in "v4: the wall-touch penalty".

**Success rate on 500 held-out test seeds** (rows: the model, columns: the difficulty of the test seeds)

| Model | Easy seeds | Medium seeds | Hard seeds |
|---|---|---|---|
| Easy, **v3** | **99.2 %** | 62.4 % | 18.8 % |
| Medium, **v3** | 99.0 % | 85.6 % | 50.0 % |
| Hard, **v3** | **99.8 %** | **96.2 %** | **67.8 %** |
| *Easy, v4* | *98.0 %* | *62.2 %* | *16.0 %* |
| *Medium, v4* | *99.2 %* | *91.8 %* | *58.6 %* |
| *Hard, v4 (final run)* | *99.6 %* | *95.8 %* | *67.6 %* |

The hard model of v3 is the best model on the medium and hard seeds, and ties with the others on the easy ones. Differences of a couple of points between v3 and v4 are within the noise of a single run evaluated on 500 seeds (about ±4 points on the hard seeds).

### Easy mode training (v3)
For the easy mode, the model was trained for **~12,000,000 timesteps** (~2.2 days). I preempted the training because all the seeds were covered and the performance was already satisfying. As expected, the training time increased due to the hidden states also being updated. The reassuring part is that the performance of the model is as good it was previously with PPO. Visually, its behavior is also consistent. 

What we can also notice that with the presence of the entropy bonus, the entropy_loss (= -entropy) decreases progressively and finally stabilizes showing that the model has stopped its random exploration by the end of the training.

<table align="center">
  <tr>
    <td align="center">
      <img src="public/easy/success_rate.png" width="800" alt="success rate during learning"><br>
      <u><em>Evolution of success rate during learning episodes</em></u>
    </td>
  </tr>
  <tr><td></td></tr>
  <tr>
    <td align="center">
      <img src="public/easy/pool_increase.png" width="800" alt="pool increase"><br>
      <u><em>The easy level seeds pool's size evolution during training (displayed in %)</em></u>
    </td>
  </tr>
  <tr><td></td></tr>
  <tr>
    <td align="center">
      <img src="public/easy/explained_variance.png" width="800" alt="explained variance during learning"><br>
      <u><em>Evolution of explained variance during learning</em></u>
    </td>
  </tr>
  <tr><td></td></tr>
  <tr>
    <td align="center">
      <img src="public/easy/entropy_loss.png" width="800" alt="entropy loss during learning"><br>
      <u><em>Evolution of entropy</em></u>
    </td>
  </tr>
</table>

<br />

I also evaluate this model on 500 easy level seeds for a more rigorous view on its real deterministic performance :

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/easy/return-episode-easy.png" width="600"
           alt="Return distribution on easy test seeds">
      <br>
      <u><em>Return distribution on easy test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/easy/success-episode-easy.png" width="600"
           alt="Success rate on easy test seeds">
      <br>
      <u><em>Success rate on easy test seeds</em></u>
    </td>
  </tr>
</table>

<br />

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/easy/distances-easy.png" width="600"
           alt="Initial distance vs best reached distance">
      <br>
      <u><em>Initial distance vs best reached distance per episode</em></u>
    </td>
    <td align="center">
      <img src="plots/easy/regret-episode.png" width="600"
           alt="Regret distribution">
      <br>
      <u><em>Regret distribution — how much progress is lost by the end of each episode</em></u>
    </td>
  </tr>
</table>

<br />

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/easy/terminated-truncated.png" width="600"
           alt="Termination to truncation ratio">
      <br>
      <u><em>Termination to truncation ratio per episode</em></u>
    </td>
  </tr>
</table>


I also tested on medium and hard level seeds to make sure the presence of memory doesn't remove the challenge that those constitute. The challenge remains:

**Test of the model trained for easy mode on medium mode worlds**

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/easy/return-episode-medium.png" width="600"
           alt="Return distribution on medium test seeds">
      <br>
      <u><em>Return distribution on medium test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/easy/distances-medium.png" width="600"
           alt="Initial distance vs best reached distance on medium seeds">
      <br>
      <u><em>Initial distance vs best reached distance on medium seeds</em></u>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="plots/easy/success-episode-medium.png" width="450"
           alt="Success rate on medium test seeds">
      <br>
      <u><em>Success rate on medium test seeds</em></u>
    </td>
  </tr>
</table>

<br />

**Test of the model trained for easy mode on hard mode worlds**

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/easy/return-episode-hard.png" width="600"
           alt="Return distribution on hard test seeds">
      <br>
      <u><em>Return distribution on hard test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/easy/distances-hard.png" width="600"
           alt="Initial distance vs best reached distance on hard seeds">
      <br>
      <u><em>Initial distance vs best reached distance on hard seeds</em></u>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="plots/easy/success-episode-hard.png" width="450"
           alt="Success rate on hard test seeds">
      <br>
      <u><em>Success rate on hard test seeds</em></u>
    </td>
  </tr>
</table>

<br />
<br />

### Medium mode training (v3)

Next, I trained the model on medium level seeds, starting from the easy level model as a baseline. Medium worlds require the agent to navigate around 1 to 2 significant obstacles — it must learn when to turn and how to recover its heading after a detour. I originally planned to train it for another **200,000,000 timesteps**, but after **29,000,000 timesteps** (~3.8 days) the agent had already achieved a hight success rate and had seen all the seeds in the pool. So I stopped the training. Here are the training metrics.

<table align="center">
  <tr>
    <td align="center" colspan="2">
      <img src="public/medium/success_rate.png" width="800" alt="success rate during learning"><br>
      <u><em>Evolution of success rate during learning episodes</em></u>
    </td>
  </tr>
  <tr><td></td><td></td></tr>
  <tr>
    <td align="center">
      <img src="public/medium/pool_increase_easy.png" width="800" alt="pool increase"><br>
      <u><em>The easy level seeds pool's size evolution during training (displayed in %)</em></u>
    </td>
    <td align="center">
      <img src="public/medium/pool_increase_medium.png" width="800" alt="pool increase"><br>
      <u><em>The medium level seeds pool's size evolution during training (displayed in %)</em></u>
    </td>
  </tr>
  <tr><td></td><td></td></tr>
  <tr>
    <td align="center" colspan="2">
      <img src="public/medium/explained_variance.png" width="800" alt="explained variance during learning"><br>
      <u><em>Evolution of explained variance during learning</em></u>
    </td>
  </tr>
  <tr><td></td><td></td></tr>
  <tr>
    <td align="center" colspan="2">
      <img src="public/medium/entropy_loss.png" width="800" alt="entropy loss during learning"><br>
      <u><em>Evolution of entropy</em></u>
    </td>
  </tr>
</table>

<br />

And here are the evaluation results :

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/medium/return-episode-medium.png" width="600"
           alt="Return distribution on medium test seeds">
      <br>
      <u><em>Return distribution on medium test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/medium/success-episode-medium.png" width="600"
           alt="Success rate on medium test seeds">
      <br>
      <u><em>Success rate on medium test seeds</em></u>
    </td>
  </tr>
</table>

<br />

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/medium/distances-medium.png" width="600"
           alt="Initial distance vs best reached distance on medium seeds">
      <br>
      <u><em>Initial distance vs best reached distance on medium seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/medium/regret-episode.png" width="600"
           alt="Regret distribution">
      <br>
      <u><em>Regret distribution</em></u>
    </td>
  </tr>
</table>

<br />

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/medium/terminated-truncated.png" width="600"
           alt="Termination to truncation ratio">
      <br>
      <u><em>Termination to truncation ratio per episode</em></u>
    </td>
  </tr>
</table>


I also tested **Middle schooler Billy :)** on easy and hard tests sets too. We can clearly see more precision on the easy mode and even a somewhat satisfying performance on hard levels. But it still needs some improvements for the hard level. And that's what we are doing next.

**Test of the model trained for medium mode on easy mode worlds**

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/medium/return-episode-easy.png" width="600"
           alt="Return distribution on easy test seeds">
      <br>
      <u><em>Return distribution on easy test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/medium/distances-easy.png" width="600"
           alt="Initial distance vs best reached distance on easy seeds">
      <br>
      <u><em>Initial distance vs best reached distance on easy seeds</em></u>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="plots/medium/success-episode-easy.png" width="450"
           alt="Success rate on easy test seeds">
      <br>
      <u><em>Success rate on easy test seeds</em></u>
    </td>
  </tr>
</table>

<br />

**Test of the model trained for medium mode on hard mode worlds**

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/medium/return-episode-hard.png" width="600"
           alt="Return distribution on hard test seeds">
      <br>
      <u><em>Return distribution on hard test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/medium/distances-hard.png" width="600"
           alt="Initial distance vs best reached distance on hard seeds">
      <br>
      <u><em>Initial distance vs best reached distance on hard seeds</em></u>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="plots/medium/success-episode-hard.png" width="450"
           alt="Success rate on hard test seeds">
      <br>
      <u><em>Success rate on hard test seeds</em></u>
    </td>
  </tr>
</table>

<br />
<br />

### Hard mode training (v3)

At last, I launched the hard level training. Like already said in previous versions, the difficulty of hard level seeds is that they require the agent to be able to "give up" on the reward signal momentarily and go around large walls to finally be able to attain its goal. `PPO` wasn't able to do that. And we are now trying to see if `RecurrentPPO` can help. I planned to add **400,000,000 timesteps**. But I had to stop after **151,300,000 timesteps** (lasted ~26 days on my virtual machine). I stopped because even though there was clear learning happening, there wasn't any significant increase on the success rate for hard level seeds at some point. But I discuss below in the "Final analysis of v3" section things that I noticed we can improve to have an even better performance. For now here are the training results : 

<table align="center">
  <tr>
    <td align="center" colspan="3">
      <img src="public/hard/success_rate.png" width="800" alt="success rate during learning"><br>
      <u><em>Evolution of success rate during learning episodes</em></u>
    </td>
  </tr>
  <tr><td></td><td></td><td></td></tr>
  <tr>
    <td align="center">
      <img src="public/hard/pool_increase_easy.png" width="800" alt="pool increase"><br>
      <u><em>The easy level seeds pool's size evolution during training (displayed in %)</em></u>
    </td>
    <td align="center">
      <img src="public/hard/pool_increase_medium.png" width="800" alt="pool increase"><br>
      <u><em>The medium level seeds pool's size evolution during training (displayed in %)</em></u>
    </td>
    <td align="center">
      <img src="public/hard/pool_increase_hard.png" width="800" alt="pool increase"><br>
      <u><em>The hard level seeds pool's size evolution during training (displayed in %)</em></u>
    </td>
  </tr>
  <tr><td></td><td></td><td></td></tr>
  <tr>
    <td align="center" colspan="3">
      <img src="public/hard/explained_variance.png" width="800" alt="explained variance during learning"><br>
      <u><em>Evolution of explained variance during learning</em></u>
    </td>
  </tr>
  <tr><td></td><td></td><td></td></tr>
  <tr>
    <td align="center" colspan="3">
      <img src="public/hard/entropy_loss.png" width="800" alt="entropy loss during learning"><br>
      <u><em>Evolution of entropy</em></u>
    </td>
  </tr>
</table>

<br />

And here are the evaluation results :

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/hard/return-episode-hard.png" width="600"
           alt="Return distribution on hard test seeds">
      <br>
      <u><em>Return distribution on hard test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/hard/success-episode-hard.png" width="600"
           alt="Success rate on hard test seeds">
      <br>
      <u><em>Success rate on hard test seeds</em></u>
    </td>
  </tr>
</table>

<br />

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/hard/distances-hard.png" width="600"
           alt="Initial distance vs best reached distance on hard seeds">
      <br>
      <u><em>Initial distance vs best reached distance on hard seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/hard/regret-episode.png" width="600"
           alt="Regret distribution">
      <br>
      <u><em>Regret distribution</em></u>
    </td>
  </tr>
</table>

<br />

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/hard/terminated-truncated.png" width="600"
           alt="Termination to truncation ratio">
      <br>
      <u><em>Termination to truncation ratio per episode</em></u>
    </td>
  </tr>
</table>


We can see a clear imporvement in the performance over hard level seeds. No more out of bounds and mostly timeouts. I also tested **High schooler Billy** on easy and medium level seeds. And not only did he keep his good behaviors, he also improved significantly over the two, securing 95+ % success rate on the two levels :

**Test of the model trained for hard mode on easy mode worlds**

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/hard/return-episode-easy.png" width="600"
           alt="Return distribution on easy test seeds">
      <br>
      <u><em>Return distribution on easy test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/hard/distances-easy.png" width="600"
           alt="Initial distance vs best reached distance on easy seeds">
      <br>
      <u><em>Initial distance vs best reached distance on easy seeds</em></u>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="plots/hard/success-episode-easy.png" width="450"
           alt="Success rate on easy test seeds">
      <br>
      <u><em>Success rate on easy test seeds</em></u>
    </td>
  </tr>
</table>

<br />

**Test of the model trained for hard mode on medium mode worlds**

<table align="center">
  <tr>
    <td align="center">
      <img src="plots/hard/return-episode-medium.png" width="600"
           alt="Return distribution on medium test seeds">
      <br>
      <u><em>Return distribution on medium test seeds</em></u>
    </td>
    <td align="center">
      <img src="plots/hard/distances-medium.png" width="600"
           alt="Initial distance vs best reached distance on medium seeds">
      <br>
      <u><em>Initial distance vs best reached distance on medium seeds</em></u>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="plots/hard/success-episode-medium.png" width="450"
           alt="Success rate on medium test seeds">
      <br>
      <u><em>Success rate on medium test seeds</em></u>
    </td>
  </tr>
</table>

<br />
<br />

## Final analysis of v3

The results above look solid on paper, but letting the easy run continue past the checkpoint reported in "Easy mode training" surfaced a pattern worth documenting in detail, since it directly shaped the retuned hyperparameters listed in "Training Hyperparameters" and in "What changed in v3" above.

On that longer run, `rollout/success_rate` climbs steadily to ~0.95-0.97 by around step 9-10M, then **declines** over the following steps, ending noticeably lower. That decline isn't just noise: `train/policy_gradient_loss` grows roughly 20x over the same window, and `train/value_loss` bottoms out around the same point before rising again. If the very last checkpoint of a long run is promoted as the final model without checking for this, it can end up meaningfully worse than an earlier one — the same lesson v2 already learned the hard way on hard difficulty (see "More on the training process" above), now showing up on easy too, at a much shorter timescale. This is why checkpoint retention was increased from 2 to 10 (see "What changed in v3").

Two distinct, compounding mechanisms might explain the decline:

**1. LSTM hidden-state staleness.** `RecurrentPPO` captures the LSTM's hidden state once per minibatch, at rollout-collection time, with the weights as they were at that moment — then reuses that exact captured state as the BPTT starting point across every PPO epoch on that minibatch, even as the weights keep changing epoch to epoch. Episodes here run up to 800 steps (`min(3 + 2*distance, 40s) / 0.05s`), and the batch size used to be only 200 — far smaller than that — so a long episode would almost always get sliced across multiple minibatches. At every one of those artificial cuts, a stale hidden state (produced by older weights) gets forced back in as the "starting point" mid-episode, computed onward with already-updated weights. `n_steps`, `batch_size` and `n_epochs` were retuned specifically to address this: `batch_size` was raised to 2,000 — roughly 2.5x the 800-step maximum episode length — so a whole episode now fits inside a single minibatch far more often, and `n_epochs` was brought down (10/15/20 → 8/8/10) to further reduce how many gradient steps get taken on a rollout before its hidden states are refreshed by the next collection pass.

**2. Entropy collapse.** With `ent_coef=0.0` (the untouched default before this fix), nothing opposed the policy's action distribution becoming steadily more deterministic (lower standard deviation) as training progressed. `train/entropy_loss` — which SB3 logs as *negative* entropy, not entropy itself — rose steadily from about -2.8 to +3.7 over the run, meaning the actual entropy fell continuously from the very first step and never plateaued. A near-deterministic Gaussian policy makes PPO's probability ratios hypersensitive to small weight updates: a small shift in the mean action can swing the log-probability sharply when the standard deviation is already tiny. Combined to the now added LSTM architecture than not only updates the actions but also the hidden states, it could be a problem. `ent_coef=0.01` and a tighter `clip_range` (0.2 → 0.1) were added to counter this, along with switching `learning_rate` from a flat value to a `LinearSchedule` that decays over each stage's own training budget — the first several million steps of the run were working fine at the original flat rate, so the fix only tapers the rate down over time rather than starting low and slowing down learning that wasn't broken.

After re-running the easy level training with these hyperparameters changes, the issue was fixed. 

I then went on to train on medium level seeds. Like mentionned earlier, I had planned a **200,000,000 timesteps** budget (what `PPO` needed to perform well). But to my surprise, after only **29,000,000 timesteps** (merely 10 % of the initially assigned budget), I noticed the agent already had a high success rate on the episodes. As the medium seeds pool was already completely covered, I decided to stop the training. I find it amazing ! "Just" adding the capacity to memorize past episodes and also extending the lidar's reach allowed the model to learn useful behavior in a really short time (compared to what could have been). 

Things became even more interesting when I visualized its performance on hard level seeds. Those seeds need it to make turns around large walls, often **requiring it to turn its back on the learning signal for a non-negligeable amount of time**. And, where `PPO` agents and the `RecurrentPPO` easy level agent could only **charge headfirst into the crevice and stay stucked**, the new trained model **is able to turns its back on the signal for a good amount of time before being pulled back in**. And even after it starts being pulled back toward the signal, we can notice some kind of **"hesitation"** in its way of acting. 

That's really encouraging. And so my hope was that given more time to experiment with hard level worlds, the model will be able to break its limitations. So I lauched the hard level training to see if the `RecurrentPPO` configuration really helps the agent overcome what `PPO` alone couldn't.

And it really made an improvement. The agent is now able to realize huge turns around walls without getting stuck because of the local reward signal.

<table align="center">
  <tr>
    <td align="center">
      <img src="public/hard/real_improv_hard_1.gif" alt="Demo">
      <br>
      <em>Seed 333</em>
    </td>
    <td align="center">
      <img src="public/hard/real_improv_hard_2.gif" alt="Demo">
      <br>
      <em>Seed 777</em>
    </td>
  </tr>
</table>

This shows that adding a memory dimension to the observation is enough to allow the agent to escape the loacl raward trap. That's fascinating in itself. 

But then why doesn't he succeed everytime ? Is there still something more to improve regarding the algorithm itself ? I don't think so. What I notice while visually looking at the way the agent acts is that it stays too close to walls. While it isn't fatal in itself it can be dangerous because some walls' shape can cause the agent to get stuck. It's probably the cause of the agent's failures. And it is observable in the fact that all the evaluation failures are timeouts. We can also see that visually on the seed 1296, where our agent displays a great performance to go around a really long wall but still gets stucks uselessly not far from the target : 

<table align="center">
  <tr>
    <td align="center">
      <img src="public/hard/demo_hard_hard.gif" alt="Demo">
      <br>
      <em>Seed 1296</em>
    </td>
  </tr>
</table>

This problem seems like a small one that can be easily solved by adding a penalty each time a wall is touched. That's what v4 tested, starting back from the easy level training to ingrain it properly in the agent's prior behavior (see "v4: the wall-touch penalty").

## v4: the wall-touch penalty

v4 retrained the whole curriculum with one new reward term, a penalty of `-0.4` on every step where the agent touches a wall (see "More on the training process" and "What changed in v4"). It did not improve on v3, so `main` keeps the v3 results; the v4 runs are documented here and their artifacts kept in the `v4/` subfolders.

| Stage (v4) | Budget | Duration | Success on its own test seeds |
|---|---|---|---|
| Easy | 12,000,000 timesteps | ~17 hours | 98.0 % (v3: 99.2 %) |
| Medium | 60,000,000 timesteps | ~4.3 days | 91.8 % (v3: 85.6 %) |
| Hard | 150,000,000 timesteps | | 67.6 % (v3: 67.8 %) |

(Those are the figures of the second v4 run, the one kept in `models/v4/`; the first run is discussed in the analysis.)

Where to find them: models in `models/v4/`, evaluation CSV files in `results/v4/<model>/`, plots in `plots/v4/<model>/` (return distributions, success, distance and regret plots, on every test set), training curves and GIFs in `public/v4/<model>/`, episode GIFs in `videos/v4/` and TensorBoard logs in `logs/v4/`.

<table align="center">
  <tr>
    <td align="center">
      <img src="public/v4/hard/success_rate.png" width="600" alt="success rate during v4 hard learning"><br>
      <u><em>v4, hard stage: evolution of success rate during learning episodes</em></u>
    </td>
    <td align="center">
      <img src="plots/v4/hard/success-episode-hard.png" width="600" alt="v4 hard model on hard test seeds"><br>
      <u><em>v4, hard model: success rate on the hard test seeds</em></u>
    </td>
  </tr>
</table>

### Analysis

v4 tests one idea: a penalty (`-0.4`) on every step where the agent touches a wall should remove the failures where it ends up stuck against one, and so raise the success rate on hard seeds. I ran the full curriculum twice with it. The two runs only differ by the pool expansion rates, the hard budget and the learning rate schedule (first run: 1,000 / 2,000 / 4,000 episodes between two expansions by stage, 100M hard timesteps, `1e-5 → 2e-6`; second run: per-pool rates, 150M hard timesteps, `1e-5 → 7e-6`, see "What changed in v4"). Both are compared with the v3 run (no penalty) on the same 500 held-out seeds of each level :

| Hard model tested on | v3 (no penalty) | v4, run 1 | v4, run 2 |
|---|---|---|---|
| hard seeds | 67.8 % | 72.4 % | 67.6 % |
| medium seeds | 96.2 % | 96.8 % | 95.8 % |
| easy seeds | 99.8 % | 99.6 % | 99.6 % |

**The penalty doesn't improve the success rate.**
- The final run (run 2) is at 67.6 % against 67.8 % for v3. Seed by seed, 37 seeds are fixed and 38 regress (McNemar p = 1.0). Nothing changes on medium (p = 0.82) or easy seeds either.
- Run 1 had suggested a gain (72.4 %, 41 seeds fixed against 18 regressed compared to v3, p ≈ 0.004). But run 2, which uses the same penalty, is 4.8 points lower than run 1 (26 fixed against 50 regressed, p ≈ 0.008). Those p-values only account for the choice of the 500 test seeds, not for the variation from one training run to another, which is here as large as the effect I was looking for. About 15 % of the hard test seeds change outcome between any two runs (75 between v3 and run 2, 76 between run 1 and run 2), while 289 seeds are solved by all three runs and 106 are failed by all three. With a 95 % confidence interval of about ±4 points on 500 seeds and a single run per version, a gain of the size of run 1 cannot be told apart from run-to-run variation.

**What the penalty did change.** It does what it was designed for : the failures stuck against a wall mostly disappear. In v3, a failed episode typically ended against a wall (median of 481 steps in contact with a wall, and 90 % of the last 400 steps spent less than 3 cells away from one; measured by replaying the test episodes). With the penalty, the median is 2 contact steps per failed episode (162 failures in run 2, only 28 of them with more than 50 contact steps). But removing the contact didn't make the agent succeed : in run 1, the agent that fails now dithers at full speed in a small area (about 8 cells wide, around 5 cells away from the walls, with a net displacement of about 2 cells) instead of pushing against the wall. More time doesn't help either : with a 120 s limit instead of 40 s, only 4 of the 140 failed episodes of run 1 (2 of the 161 of v3) end up succeeding. So being stuck against a wall was a symptom of the agent not finding its way, not the cause of its failures. The failures are in fact concentrated on seeds whose shortest path is much longer than the straight distance to the goal (Spearman correlation of 0.60 to 0.65 between failure and the ratio *path length / straight distance*, in both v3 and v4).

**Does the penalty prevent the agent from taking narrow passages ?** The aggregated data of run 1 doesn't say so : the regressions are not concentrated on narrow corridors, and the narrowest fifth of the hard seeds even improved (54 % → 59 %). But some individual episodes do show hesitation in front of an obstacle, as in the videos below.

**Visual behavior.** On the hard seed 1296, v3 follows the large wall up to the top of the map and stalls there. The v4 agent climbs partway, then oscillates in a narrow vertical band and never commits to the detour :

<table align="center">
  <tr>
    <td align="center">
      <img src="public/hard/demo_hard_hard.gif" alt="Demo">
      <br>
      <em>v3, hard seed 1296</em>
    </td>
    <td align="center">
      <img src="public/v4/hard/demo_hard_hard.gif" alt="Demo">
      <br>
      <em>v4, hard seed 1296</em>
    </td>
  </tr>
</table>

On the medium seed 6568, v3 goes straight through the narrow neck to the goal (226 steps). The v4 agent hesitates in front of it, goes into a side pocket, comes back, and finally makes it (395 steps) :

<table align="center">
  <tr>
    <td align="center">
      <img src="public/hard/demo_hard_medium.gif" alt="Demo">
      <br>
      <em>v3, medium seed 6568</em>
    </td>
    <td align="center">
      <img src="public/v4/hard/demo_hard_medium.gif" alt="Demo">
      <br>
      <em>v4, medium seed 6568</em>
    </td>
  </tr>
</table>

These are two single episodes, they illustrate a behavior but are not statistics : over the 500 test episodes, the successful episodes of v4 (run 2) are about as long as the ones of v3 (median ratio of 1.02 on both medium and hard seeds, and only 1.3 % of the medium episodes more than 1.5× longer).

**Conclusion.** The wall penalty removes the wall-hugging, but not the failures : there is no measurable gain over v3 in two full runs, and the agent looks more hesitant in some individual episodes. I consider this direction closed. The wall penalty is not what limits the agent on hard seeds, and the 106 seeds that every run fails are the ones requiring a long detour.

## After v4: where v3 fails and what was tried next

These are exploratory experiments run outside the repository (their scripts and results are not committed here), with a single run each: read them as indications, not conclusions.

**Where the v3 hard model fails.** I replayed the 161 failed hard test episodes of v3. Most of them (84 %) head straight to the goal and stop at the first wall, with a median progress of 3 % along the shortest path; only 26 got at least halfway. The agent ends in one of two fixed points, both at full speed (about 6): pushing at full throttle against a wall, or turning in tight circles. So seed 1296 (a long detour done well, then a stall near the target), used as the example above, is not the typical failure: the typical one happens early, at the first wall between the agent and the goal.

**A better difficulty measure.** The *detour ratio* of a seed (the length of its shortest path over the navigable cells divided by the straight distance to the goal) predicts whether v3 fails much better than the angular-deviation classes used since v2 (AUC 0.95 against 0.84). A curriculum ordered by it is planned for the next full training run.

**Short fine-tunings from v3.** To find a fix for the hardest seeds before launching a new full run, v3's hard model was fine-tuned for 1M steps with one change at a time, and evaluated on the same 500 hard test seeds as above. The control is the same fine-tuning without any change.

| Change | Success on hard test seeds |
|---|---|
| none (v3 model) | 67.8 % |
| control: same 1M-step fine-tuning, no change | 68.8 % |
| episodic novelty bonus (+β per new 4×4 block of the map) | no measurable effect |
| bounded reverse (speed in [-1.5, 6], small cost; the agent never uses it: 0 % of the steps) | 70.2 % |
| speed set to 0 on any wall contact | 67.8 % |
| longer discount horizon (γ 0.99 → 0.997, λ 0.95 → 0.97) | 70.4 % |
| 70 % of the episodes on high-detour seeds, 30 % on the other hard seeds | 70.6 % |
| 100 % of the episodes on high-detour seeds | 69.0 % |

None clearly beats the control: the differences are within the run-to-run variation. Training on high-detour seeds for 10M steps did not either (68.2 % on the hard test seeds against 70.4 % for a control of the same length; 32.7 % against 34.7 % on the 248 high-detour seeds of the test set). Continuing to train v3 does help a little on those seeds (26.6 % for v3, 32.7 % after 6M more steps, 34.7 % after 10M), with diminishing returns. What these tests rule out is a limit coming from the dynamics (reverse, speed on contact), from the discount horizon, or from the seeds seen during a short fine-tuning; they don't say what would change the agent's behavior on those seeds, which is the question of the next version.

## Project structure

```
nanogoal_rl/                         # library code (importable package)
├── __init__.py                      # exposes NanoEnv, registers the "Nano-v0" Gymnasium id
├── env.py                           # NanoEnv: the Gymnasium environment
├── utils.py                         # grid / graph helpers (connectivity, clearance, navigability)
├── perlin_noise.py                  # deterministic Perlin-noise topology generation
├── checkpoint_callback.py           # ResumableCheckpointCallback (SB3 callback)
├── checkpoints.py                   # checkpoint folders: saving, reading, resuming, locating a policy
├── monitor.py                       # ResumableMonitor: SB3's Monitor that can save/restore the episode in progress
├── schedules.py                     # StageLinearSchedule: learning rate that survives a resume
├── fast_lstm.py                     # single-call LSTM forward pass for RecurrentPPO (speed patch, see v4 notes)
└── seed_coverage_callback.py        # SeedCoverageCallback (SB3 callback)

train_easy.py, train_medium.py, train_hard.py       # curriculum training
eval.py, visual_eval.py, plots.py, saving_plots.py  # evaluation and plotting
classify_seeds.py, precompute_cache.py, sanity_check_seeds.py  # seed classification and topology cache

seeds.json, assets/                  # data files, read from the working directory

models/                              # v3 policies (the best so far); models/v4/ holds the v4 ones
results/ plots/ public/ videos/      # v3 evaluation CSVs, plots, README images/GIFs, episode GIFs; the v4 ones are in v4/ subfolders
logs/v3/, logs/v4/                   # TensorBoard logs of the two curricula
```

The scripts at the root import the library with e.g. `from nanogoal_rl import env` or `from nanogoal_rl.utils import main_related_component`. `import nanogoal_rl` is deliberately light (it does not pull in `torch`/Stable-Baselines3); the two callbacks are imported explicitly from their own modules.

Everything is meant to be run **from the repository root**: `seeds.json`, `topology_cache`, `assets/` and the output folders (`models/`, `checkpoints/`, `logs/`, `results/`, `plots/`, `videos/`) are resolved relative to the working directory.

## Installation

```bash
git clone https://github.com/Josh012006/NanoGoal-RL.git
cd NanoGoal-RL
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` installs the `nanogoal_rl` package in editable mode (see `pyproject.toml`), so `import nanogoal_rl` works from any folder and code changes are picked up without reinstalling. Exact, reproducible versions stay pinned in `requirements.txt`; `pyproject.toml` only declares lower bounds (`pip install -e ".[train]"` also pulls Stable-Baselines3, SB3-Contrib and Matplotlib). Note that data files (`seeds.json`, `topology_cache`, `assets/`) are still read from the working directory: outside the repository root, `NanoEnv` builds without error but with an empty seed pool, so keep running the scripts from the repository root.

## Usage

All commands below are run from the repository root.

Train the model for easy mode:
```bash
python train_easy.py
```

Train the model for medium mode:
```bash
python train_medium.py
```

Train the model for hard mode:
```bash
python train_hard.py
```

Every training script also accepts (all optional, see "Checkpoints and resuming a training"):
```bash
python train_<stage>.py --resume <checkpoint folder>        # continue a run from one of its checkpoints
python train_<stage>.py --total-timesteps <N>               # another target (extends a resumed run, or stretches a fresh one)
python train_medium.py  --init-from <policy .zip | checkpoint folder>   # medium and hard only: start a fresh run from that policy
```

<br />

The TensorBoard logs of the v3 runs are in `logs/v3/` (`easy_1`, `medium_0`, `hard_0`) and those of the v4 runs in `logs/v4/` (`easy_1`, `medium_1`, `hard_1`); a new training writes to `logs/<stage>_<n>`.

Vizualize the learning statistics for easy mode:

```bash
tensorboard --logdir logs/<easy_logs_folder>
```

Vizualize the learning statistics for medium mode:

```bash
tensorboard --logdir logs/<medium_logs_folder>
```

Vizualize the learning statistics for hard mode:

```bash
tensorboard --logdir logs/<hard_logs_folder>
```

<br />

Test a trained model over 500 episodes:
```bash
python eval.py --model {easy,medium,hard} --seed {easy,medium,hard,mix}
```
where : 
- `--model` : difficulty the model was trained for
- `--seed` : difficulty of the world seeds to test on (`mix` combines all three categories)
- `--policy` (optional) : evaluate another policy than `models/ppo_lstm_<model>.zip`: a policy `.zip` or a checkpoint folder. Its results then go to `results/<model>__<policy name>/`, so the model's own results are never overwritten (plot them with `saving_plots.py --csv ... --output-folder ...`).

The results will appear as CSV files in the results folder. Re-running `eval.py` for a model overwrites the v3 files of `results/<model>/`: to evaluate another policy (for example `models/v4/ppo_lstm_hard.zip`), use `--policy`. Besides the usual per-episode columns (return, length, success, distances...), the CSV has a `wall_touch_steps` column: the number of steps of the episode where the agent's move was blocked by or slid along a wall. A short summary (mean wall-contact steps for successful vs failed episodes) is also printed at the end of the run.

Vizualize trajectories concerning the performances for the 500 test episodes:
```bash
python plots.py <csv_file_path>
```

<br />

Save the same plots to disk instead of popping up an interactive window (used automatically by the CI training pipeline after each `eval.py` run):
```bash
python saving_plots.py --model {easy,medium,hard} --seed {easy,medium,hard,mix}
```
where :
- `--model` : difficulty the model was trained for
- `--seed` : difficulty of the world seeds the model was evaluated on (`mix` combines all three)

By default this reads `results/<model>/ppo_eval_<seed>.csv` (matching `eval.py`'s own output path) and saves plots to `plots/<model>/`. Both can be overridden with `--csv <path>` and `--output-folder <path>` if needed. When `--model` and `--seed` match (the model's "native" evaluation), a few extra diagnostic plots are also generated (termination breakdown, episode length, regret) in addition to the return/success/distance plots shared by every evaluation.

<br />

Launch an episode with visual rendering with the trained agent:
```bash
python visual_eval.py --model {easy,medium,hard} --seed {easy,medium,hard}
```
where : 
- `--model` : difficulty the model was trained for
- `--seed` : difficulty of the world seed to use for the episode
- `--policy` (optional) : use another policy than `models/ppo_lstm_<model>.zip` (a policy `.zip` or a checkpoint folder); its name is then part of the default GIF name

To inspect one exact seed instead (e.g. a seed pulled from a results CSV):
```bash
python visual_eval.py --model easy --seed_value 3271
```

Every episode is also saved as an animated GIF in `videos/`, whether or not a real display is attached — on a headless server, set `SDL_VIDEODRIVER=dummy` first so pygame doesn't try to open a real window:
```bash
SDL_VIDEODRIVER=dummy python visual_eval.py --model easy --seed_value 3271
```

## Future work

- **Next version (v5)**: Brownian noise on the agent (translational and rotational diffusion, with the heading either observed or only dead-reckoned from the agent's own turn commands), to study how the policy degrades and whether physical noise helps it leave the stuck states; classical control baselines (go straight to the goal, potential field, Bug2, run-and-tumble, an A*-based planner) evaluated on the same test seeds; the curriculum ordered by detour ratio.
- Add more real-world constraints on the agent. For example represnting the time limit not as a number of steps but as fuel being burned depending on the velocity and orientation variations
- More realistic and complex environments: cell-cell collision management, real CFD(computational fluids dynamics), etc.
- Be more strict on the goal achievement. For example, instead of just trying to attain the target, try to have a low velocity at arrival and a certain orientation
- Extend to 3D control
- Compare with other RL algorithms
- Multi-agent goal conditioned control

## Author

Josué Mongan

## License

MIT License
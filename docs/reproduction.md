# Ant training and evaluation

Run the [setup and smoke test](../README.md#quick-start) first. The following commands use the native Dojo Ant, one physics step per action, 20 Hz control, an eight-action gradient horizon and eight environments. Use a fresh output directory on a filesystem that supports hard links. Set the seed to 1101, 1102, 3101 or 3102 for the four reference runs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DOJO_WORKER_THREADS=1
seed=1101
out="results/ant_${seed}"
julia --startup-file=no --threads=1 --project=examples scripts/train_ant.jl "$seed" "$out" 2000
julia --startup-file=no --threads=4 --project=examples scripts/replay_ant.jl \
    "$out/final.jld2" "$out/replay.csv"
```

## Training

The trainer samples randomized resets with the `dflex` initialization profile, uses the `ars_velocity` reward and caps episodes at 1,000 control steps. Each of the eight worker processes collects up to eight steps per update. The full budget is 2,000 updates. Set the last argument of the training command to 1 for a short test of distributed collection. The single-process smoke test is lighter.

- `resolved_config.toml` records training settings. `updates.csv` records completed updates, accepted steps and reward statistics.
- `attempts.csv` counts valid steps and failed forward solves. Skipped batches count toward interaction cost. To find the attempted interactions at update *u*, read `cumulative_attempts` on the *u*th row with `skipped=false`. The `agent_steps` column in `updates.csv` counts only accepted steps.
- The trainer saves a numbered checkpoint every 50 updates and keeps `final.jld2`. The native `best.jld2` uses the highest 50-update mean of `rollout_reward_mean` among saved checkpoints.
- For the train-selected comparison, use updates 200, 300, …, 2,000. Select the highest finite `episode_reward_mean` in `updates.csv`, with ties going to the earlier checkpoint. This averages up to 100 recently completed episodes. Evaluate that numbered checkpoint separately from the final policy.

## Replay and confirmation

The deterministic evaluator reads the frequency and substeps from the checkpoint. It writes one CSV row for each [fixed initial state](../configs/ant_starts.csv), including displacement, duration and termination reason. Start 0 is nominal. A perturbed start passes if the policy finishes the 20-second rollout (400 actions at 20 Hz) without early termination and advances at least 10 m. At least 8 of starts 1–10 must pass to qualify.

For a confirmation curve, replay `checkpoint_update_000100.jld2`, `checkpoint_update_000200.jld2` and so on at 100-update intervals. Use the same replay command with a distinct output filename each time. Confirmation occurs at the second checkpoint of the first consecutive qualifying pair. Record its cumulative attempts, or report that confirmation was not reached. Evaluate the final policy independently of earlier confirmation.

The short reward check in `examples/learning/evaluate_ant_shac_sapo.jl` uses sampled starts. Use `scripts/replay_ant.jl` for fixed-start scores. Numerical differences across systems can affect the trajectories.

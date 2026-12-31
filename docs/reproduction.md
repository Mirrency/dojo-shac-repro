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

## Verification against the paper runs

The release entry points were replayed against the frozen 2,000-update policies outside this repository. The fixed-start tables and checkpoint formats were compared with the corresponding frozen evaluation JSON files.

| Task and seed | Checkpoint | Perturbed starts passed | Agreement |
|---|---:|---:|---|
| Ant 1101 | update 2,000 | 10/10 | all 11 starts matched in steps, displacement, reward, termination and pass flag |
| Hopper 1101 | update 2,000 | 8/10 | all 11 starts matched in steps, displacement, termination and pass flag |
| Walker2D 1101 | update 2,000 | 10/10 | all 11 starts matched in steps, displacement, termination and pass flag |

For these checks, use the release checkout and the corresponding trusted checkpoint from the experiment archive.

    # Ant
    julia --startup-file=no --threads=4 --project=examples scripts/replay_ant.jl \\
        /path/to/ant/final.jld2 /tmp/ant_replay.csv

    # Hopper
    julia --startup-file=no --threads=1 --project=examples examples/learning/hopper_shac.jl eval \\
        --checkpoint /path/to/hopper/policy_final.jls \\
        --starts configs/hopper_starts.csv --output /tmp/hopper_eval.json

    # Walker2D
    julia --startup-file=no --threads=1 --project=examples examples/learning/walker_shac.jl eval \\
        --checkpoint /path/to/walker/policy_final.jls \\
        --starts configs/walker_starts.csv --output /tmp/walker_eval.json

The released repository does not contain the paper checkpoints or private experiment logs. Consequently, this verifies the released simulator, trainers, serialization and replay paths against archived policies, while a new 2,000-update training run remains a separate stochastic reproduction. A one-update training, save, reload and short replay test is available through scripts/smoke_test.jl.

## End-to-end public-checkout run

On 2026-12-31, one fresh-clone run for each task was trained from update 0 using the commands above. The machine used Julia 1.9.4 on Linux with one main Julia thread. The Walker2D training process used eight Julia threads for physics collection, as recommended by its entry point. The fixed-start evaluation used the same eleven rows in this repository.

| Task | Updates | Attempted interactions | Valid interactions | Numerical failures | Training time | Perturbed starts passed |
|---|---:|---:|---:|---:|---:|---:|
| Ant, seed 1101 | 2,000 | 127,898 | 127,878 | 20 | 6,950 s | 10/10 |
| Hopper, seed 1101 | 2,000 | 127,998 | 127,997 | 1 | 6,337 s | 8/10 |
| Walker2D, seed 1101 | 2,000 | 124,028 | 122,927 | 1,101 | 13,024 s | 10/10 |

The Ant and Hopper outcomes matched the archived paper evaluations for all eleven starts in pass flag, step count, displacement and termination reason. The Walker2D outcome matched the archived evaluation on the same core fields. The new runs used the public repository and did not use archived weights.

These are single-seed end-to-end checks, so they verify the public training path and the reported success criterion without estimating seed-to-seed variance. The numerical-failure counts are reported because a forward solve can be rejected while the training loop continues. They should not be conflated with accepted agent steps.

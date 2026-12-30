# Hopper and Walker2D in Dojo

Both tasks use 20 Hz control and one 50 ms physics step per action. Run the commands from the repository root after `julia --startup-file=no scripts/setup.jl`. The example environment supplies the Hopper and Walker models through DojoEnvironments. Use a filesystem that supports hard links for the checkpoint directory. Only load trusted Julia checkpoints.

## Train and replay

Choose `task=hopper` or `task=walker` and one of the seeds 1101, 1102, 1 and 7. Hopper collects serially. Walker2D uses eight Julia threads for physics collection. The training loop samples new initial states on reset. The fixed CSV files are used only for evaluation.

For a smoke test, change `updates` to `1`. This exercises training, checkpoint writing and replay with a budget of 64 attempted steps. A one-update run has no full 50-update window for the native best policy. Use a fresh output directory for each run.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
task=hopper
seed=1101
updates=2000
threads=1
if [ "$task" = "walker" ]; then threads=8; fi
entry="examples/learning/${task}_shac.jl"
starts="configs/${task}_starts.csv"
out="results/${task}_seed${seed}_u${updates}"

julia --startup-file=no --project=examples --threads="$threads" "$entry" train \
    --output "$out" --seed "$seed" --hz 20 --substeps 1 --updates "$updates" \
    --horizon 8 --envs 8 --episode-length 1000 --checkpoint-interval 100

julia --startup-file=no --project=examples --threads=1 "$entry" eval \
    --checkpoint "$out/policy_final.jls" --starts "$starts" \
    --output "$out/final.json" --trajectory "$out/final.csv"

julia --startup-file=no --project=examples --threads=1 "$entry" screen \
    --run-dir "$out" --starts "$starts"
```

Training stops at 2,000 updates or 128,000 attempted environment steps for a full run. Check `training_status.json` for the actual counts. The `eval` command produces one record per start in `final.json` and a trajectory in `final.csv`. The `screen` command writes one JSON file to `evaluations/` for every numbered checkpoint on the 100-update grid, plus the final and native best policies when available.

## Score checkpoints

- The nominal start (row 0) is reported separately. A perturbed start (rows 1–10) passes if the deterministic policy completes 400 actions without falling or failing numerically and advances at least 10 m in 20 s.
- Hopper falls when its torso drops below 0.8 m. Walker2D must maintain torso height strictly between 0.8 and 2.0 m and absolute pitch below 1 rad. Both CSV files express height as an offset from 1.25 m.
- A checkpoint qualifies with at least eight passes out of ten. Confirmation requires two consecutive qualifying checkpoints, 100 updates apart. Record `attempted_env_steps` at the second checkpoint of the first such pair. A run can qualify at its final checkpoint without reaching confirmation.
- The trainer links `policy_best.jls` to the saved policy with the highest mean rollout reward over the last 50 updates. For the paper's **train-selected** Hopper column, rank the checkpoints from update 200 to 2,000 in increments of 100 by `episode_return_100` in `metrics.csv`. This metric averages the most recent 100 completed episodes or all completed episodes if fewer. Break ties in favor of the earlier checkpoint. Replay scores play no role in this choice.

After screening a full run, use Python 3 to read the saved results.

```bash
python3 - "$out" "$task" <<'PY'
import csv, json, sys
from pathlib import Path

run = Path(sys.argv[1])
evaluations = run / "evaluations"
def passes(record):
    return sum(s["passed"] for s in record["starts"] if 1 <= s["start"] <= 10)

grid = {}
for u in range(100, 2001, 100):
    grid[u] = json.loads((evaluations / f"checkpoint_update_{u:06d}.json").read_text())
confirmed = next((grid[u]["attempted_env_steps"] for u in range(200, 2001, 100)
                  if min(passes(grid[u-100]), passes(grid[u])) >= 8), None)
print("Confirmation attempts", confirmed)
print("Final passes", passes(json.loads((evaluations / "policy_final.json").read_text())))
if sys.argv[2] == "hopper":
    with (run / "metrics.csv").open() as f:
        scores = {int(r["update"]): float(r["episode_return_100"])
                  for r in csv.DictReader(f) if r["episode_return_100"]}
    selected = max((u for u in range(200, 2001, 100) if u in scores), key=scores.get)
    print("Train-selected update and passes", selected, passes(grid[selected]))
PY
```

## Reference results

These are the original full-run results. All pass counts exclude the nominal start. A dash indicates no qualifying pair within the training budget. Numerical differences across machines can affect later checkpoints.

| Seed | Hopper confirmation attempts | Hopper train-selected update | Hopper selected passes | Hopper final passes | Walker2D confirmation attempts | Walker2D final passes |
|---|---:|---:|---:|---:|---:|---:|
| 1101 | 89,598 | 2,000 | 8 | 8 | — | 10 |
| 1102 | — | 1,700 | 5 | 10 | — | 0 |
| 1 | — | 1,400 | 9 | 0 | — | 0 |
| 7 | 32,000 | 2,000 | 9 | 9 | — | 0 |

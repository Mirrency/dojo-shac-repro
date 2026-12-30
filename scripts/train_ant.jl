#!/usr/bin/env julia
# Fresh Ant runs on the paper grid. Count attempted interactions even when
# a forward solve fails or the optimizer skips an entire batch.
include(joinpath(@__DIR__, "..", "examples", "learning", "ant_shac_sapo.jl"))

const ant_batches = Ref(0)
const ant_attempts = Ref(0)

function collect_batch!(pids, counts, actor, cfg::TrainConfig, mu, std; horizon=cfg.horizon)
    batch = invoke(collect_batch!, Tuple{Any,Any,Any,Any,Any,Any},
                   pids, counts, actor, cfg, mu, std; horizon)
    failed = count(r -> r.failed, batch)
    valid = sum(r -> count(r.valids), batch)
    skipped = batch_failure_policy(failed, length(batch), cfg.failure_batch_threshold).skip
    ant_batches[] += 1
    ant_attempts[] += valid + failed
    open(joinpath(cfg.output_dir, "attempts.csv"), "a") do io
        println(io, join((ant_batches[], valid, failed, skipped, ant_attempts[]), ','))
    end
    batch
end

function train_ant(cfg::TrainConfig)
    validate_config(cfg)
    cfg.resume && error("This entry point expects a fresh run")
    mkpath(cfg.output_dir)
    isempty(readdir(cfg.output_dir)) || error("Choose an empty output directory")
    ant_batches[] = ant_attempts[] = 0
    write(joinpath(cfg.output_dir, "attempts.csv"),
          "batch,valid_steps,failed_steps,skipped,cumulative_attempts\n")
    main(cfg)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (2, 3) || error("usage: train_ant.jl SEED OUTPUT_DIR [UPDATES=2000]")
    updates = length(ARGS) == 3 ? parse(Int, ARGS[3]) : 2000
    1 <= updates <= 2000 || error("Choose 1 to 2000 updates")
    cfg = TrainConfig(seed=parse(Int, ARGS[1]), output_dir=ARGS[2],
        stochastic_init=true, stochastic_init_profile="dflex", workers=8, num_envs=8,
        horizon=8, agent_steps=64 * updates, stop_after_updates=updates,
        checkpoint_interval=min(50, updates), physics_substeps=1, control_dt=0.05,
        episode_length=1000, wandb_mode="disabled")
    train_ant(cfg)
end

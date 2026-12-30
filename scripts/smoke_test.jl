#!/usr/bin/env julia

ENV["SHAC_ENABLE_WANDB"] = "0"
root = normpath(joinpath(@__DIR__, ".."))
include(joinpath(@__DIR__, "train_ant.jl"))
include(joinpath(root, "examples", "learning", "evaluate_ant_shac_sapo.jl"))
@assert realpath(pathof(Dojo)) == realpath(joinpath(root, "src", "Dojo.jl"))
@assert !WANDB_AVAILABLE

mktempdir() do dir
    cfg = TrainConfig(seed=1101, output_dir=dir, workers=0, parallel_envs=false,
        num_envs=1, horizon=8, agent_steps=8, stop_after_updates=1,
        checkpoint_interval=1, stochastic_init=true, wandb_mode="disabled")
    stats = train_ant(cfg)
    @assert ant_attempts[] >= stats["agent_steps"]
    @assert stats["updates"] == 1 && stats["agent_steps"] > 0
    rows = evaluate_ant_checkpoint(joinpath(dir, "final.jld2"),
        joinpath(dir, "eval.csv"); episodes=1, episode_length=8)
    @assert length(rows) == 2 && all(r -> r.steps > 0 && isfinite(r.total), rows)
end
println("Ant training, checkpoint loading and policy replay passed.")

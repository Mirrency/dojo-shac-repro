#!/usr/bin/env julia
# Deterministic, same-frequency Ant replay on the fixed paper starts.
include(joinpath(@__DIR__, "..", "examples", "learning", "ant_shac_sapo.jl"))
using DelimitedFiles

function replay_ant_start(cfg, policy, template, offset)
    start = Int(offset[1])
    ec = worker_environment_config(cfg)
    env = deepcopy(template)
    state = ant_dflex_reset!(env, ec)
    if start > 0
        state[3:6] .+= offset[2:5]
        state[13:2:27] .+= offset[6:13]
        Dojo.set_maximal_state!(env.mechanism, Dojo.minimal_to_maximal(env.mechanism, state))
        actual = Float64.(DojoEnvironments.get_state(env)[1:28])
        isapprox(state, actual; atol=1e-9) || error("Start $start could not be applied")
        state = actual
    end
    x0 = state[1]
    previous = zeros(8)
    opts = worker_solver_options(cfg)
    nsteps = round(Int, 20 / cfg.control_dt)
    steps, reward = 0, 0.0
    termination = "time_limit"
    for i in 1:nsteps
        obs = dojo_worker_policy_observation(state, previous, cfg)
        normalized = reshape(Float32.((obs .- policy.mean) ./ policy.std), :, 1)
        action = reparameterized_action(policy.actor, normalized, zeros(Float32, 8, 1);
                                        action_mode=cfg.action_mode)
        opts.warm_start = i > 1 && cfg.solver_warm_start
        tr = try
            ant_checked_transition!(env, state, Float64.(vec(action)); cfg=ec,
                                    gradients=false, previous_action=previous, opts)
        catch err
            err isa AntSimulationError || rethrow()
            termination = "certificate_rejected"
            break
        end
        if !all(isfinite, tr.state)
            termination = "nonfinite"
            break
        end
        state = tr.state
        previous .= tr.executed_action
        steps = i
        reward += ant_training_reward_terms(state, previous; cfg=ec, env).total
        if ant_dflex_terminal(state)
            termination = "height_terminal"
            break
        end
    end
    displacement_m = state[1] - x0
    pass = steps == nsteps && termination == "time_limit" && displacement_m >= 10
    (; start, steps, seconds=steps * cfg.control_dt, displacement_m, termination, reward, pass)
end

function replay_ant(checkpoint, output)
    cfg, update, policy = JLD2.jldopen(checkpoint, "r") do f
        policy = (; actor=f["actor"], mean=f["obs_mean"], std=sqrt.(f["obs_var"] .+ 1f-5))
        config_payload(f["cfg"]), f["update_count"], policy
    end
    cfg.compatibility_adapter == "ant_dflex_v2" || error("Expected a native Dojo Ant checkpoint")
    offsets = readdlm(joinpath(@__DIR__, "..", "configs", "ant_starts.csv"), ',',
                      Float64; skipstart=1)
    size(offsets) == (11, 13) && offsets[:, 1] == 0:10 || error("Invalid Ant starts")
    template = dojo_worker_make_environment(cfg)
    rows = Vector{NamedTuple}(undef, size(offsets, 1))
    Threads.@threads for j in eachindex(rows)
        result = replay_ant_start(cfg, policy, template, offsets[j, :])
        rows[j] = (; cfg.seed, update, cfg.control_dt, cfg.physics_substeps, result...)
    end
    mkpath(dirname(abspath(output)))
    open(output, "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(values(row), ','))
        end
    end
    # The nominal start (0) is diagnostic only.
    passes = count(r -> r.pass, rows[2:end])
    println("seed=$(cfg.seed) update=$update perturbed_passes=$passes/10 qualified=$(passes >= 8)")
    rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: replay_ant.jl CHECKPOINT.jld2 OUTPUT.csv")
    replay_ant(ARGS...)
end

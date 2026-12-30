#!/usr/bin/env julia
# Evaluate versioned SHAC policies and matched zero-action baselines.
if !isdefined(Main,:TrainConfig)
    include(joinpath(@__DIR__,"ant_shac_sapo.jl"))
end
function evaluate_ant_episode(checkpoint;zero_action=false,episode_length=nothing,seed=0,sample=false)
    cfg=checkpoint["cfg"];limit=episode_length===nothing ? cfg.episode_length : episode_length
    ecfg=worker_environment_config(cfg);env=dojo_worker_make_environment(cfg);rng=MersenneTwister(seed)
    obs=dojo_random_reset!(env,rng,config_payload(cfg));previous=zeros(8)
    labels=Symbol.(replace.(ant_reward_component_labels(ecfg),"_per_step"=>""))
    std=sqrt.(checkpoint["obs_var"].+1f-5);sums=zeros(1+length(labels));max_residual=0.;max_height=obs[3];min_height=obs[3]
    reason="time_limit";steps=0
    for t in 1:limit
        raw=dojo_worker_policy_observation(obs,previous,cfg)
        normalized=Float32.((raw.-checkpoint["obs_mean"])./std)
        noise=sample ? randn(rng,Float32,8,1) : zeros(Float32,8,1)
        action=zero_action ? zeros(8) : Float64.(vec(reparameterized_action(checkpoint["actor"],reshape(normalized,:,1),noise;action_mode=cfg.action_mode)))
        step=ant_checked_transition!(env,obs,action;cfg=worker_environment_config(cfg),gradients=false,opts=worker_solver_options(cfg))
        obs=step.state;max_residual=max(max_residual,step.max_residual)
        terms=ant_training_reward_terms(obs,action;cfg=ecfg,env=env)
        sums .+= [terms.total;ant_training_component_vector(terms,ecfg)]
        previous.=action;steps=t;max_height=max(max_height,obs[3]);min_height=min(min_height,obs[3])
        if ant_dflex_terminal(obs)
            reason="height_below_0.27";break
        end
    end
    (;steps,total=sums[1],NamedTuple{labels}(Tuple(sums[2:end]))...,
        final_height=obs[3],min_height,max_height,max_residual,termination=reason)
end
function evaluate_ant_checkpoint(path,output;episodes=5,episode_length=nothing,seed=42,sample=false)
    checkpoint=load_checkpoint(path);rows=[]
    policy_name=basename(path)=="best.jld2" ? "best_policy" : "final_policy"
    for (policy,zero_action) in (("zero_action",true),(policy_name,false))
        for episode in 1:episodes
            result=evaluate_ant_episode(checkpoint;zero_action,episode_length,seed=seed+1000*episode,sample)
            push!(rows,(;policy,episode,sample,result...))
        end
    end
    mkpath(dirname(abspath(output)))
    open(output,"w") do io
        println(io,join(string.(keys(first(rows))),","))
        for row in rows;println(io,join(values(row),","));end
    end
    for policy in ("zero_action",policy_name)
        selected=filter(r->r.policy==policy,rows)
        println(policy,": mean_total=",mean(r.total for r in selected)," mean_progress=",mean(r.progress for r in selected),
            " mean_length=",mean(r.steps for r in selected)," maximum_height=",maximum(r.max_height for r in selected))
    end
    rows
end
if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 2:5 || error("usage: CHECKPOINT OUTPUT_CSV [EPISODES=5] [EPISODE_LENGTH=1000] [SAMPLE=false]")
    evaluate_ant_checkpoint(ARGS[1],ARGS[2];episodes=length(ARGS)>=3 ? parse(Int,ARGS[3]) : 5,
        episode_length=length(ARGS)>=4 ? parse(Int,ARGS[4]) : nothing,sample=length(ARGS)>=5 ? parse(Bool,ARGS[5]) : false)
end

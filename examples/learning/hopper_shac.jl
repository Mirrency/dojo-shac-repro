#!/usr/bin/env julia
# Run with --project=examples. Loading this file never starts training.
using Flux, LinearAlgebra, Random, Serialization, Statistics, Printf, TOML
isdefined(@__MODULE__,:HopperTask) || include("hopper_env.jl")
using .HopperTask
# Reuse the Ant trainer's dimension-generic Gaussian actor, layer norm and SHAC adjoint.
using .HopperTask: AntDFlexCompatConfig
include("ant_shac_sapo_worker.jl")
include("ant_shac_math.jl")
include("hopper_checkpoint_selection.jl")
# JSON is locked transitively in examples/Manifest.toml via the visualization stack.
const HopperJSON = Base.require(Base.PkgId(Base.UUID("682c06a0-de6a-54ab-a142-c8b1cf79cde6"),"JSON"))

function write_json(path, value)
    mkpath(dirname(abspath(path)))
    temp = path*".tmp"
    open(io->HopperJSON.print(io,value,2),temp,"w")
    mv(temp,path;force=true)
end

Base.@kwdef struct HopperConfig
    hz::Int = 20
    substeps::Int = 1
    envs::Int = 8
    horizon::Int = 8
    episode_length::Int = 1000
    updates::Int = 2000
    seed::Int = 1101
    checkpoint_interval::Int = 100
    actor_lr::Float64 = 5e-4
    critic_lr::Float64 = 5e-4
    gamma::Float64 = 0.99
    lambda::Float64 = 0.95
    critic_iterations::Int = 16
    critic_batches::Int = 4
    target_alpha::Float64 = 0.2
    max_grad_norm::Float64 = 1.
    # Optionally cap attempted environment steps independently of successful updates.
    attempt_step_budget::Int = updates*horizon*envs
end

mutable struct Lane{E}
    env::E
    state::Vector{Float64}
    rng::MersenneTwister
    length::Int
    score::Float64
end

const HOPPER_TASK = (;env=hopper_env,reset=hopper_reset,step=hopper_step!,
    format="dojo_hopper_shac_policy_v1",fields=COMMON_FIELDS)

function new_lane(cfg,seed,task=HOPPER_TASK)
    rng = MersenneTwister(seed)
    Lane(task.env(hz=cfg.hz,substeps=cfg.substeps),task.reset(rng),rng,0,0.)
end

function reset_lane!(lane,task=HOPPER_TASK)
    lane.state = task.reset(lane.rng)
    lane.length = 0
    lane.score = 0.
end

function collect_hopper!(lanes,actor,mu,sigma,cfg,remaining,task=HOPPER_TASK)
    h,n = cfg.horizon,cfg.horizon*length(lanes)
    nx = length(task.fields)
    na = nx÷2 - 3
    obs, next_obs = zeros(Float32,nx-1,n),zeros(Float32,nx-1,n)
    actions,noise = zeros(Float32,na,n),zeros(Float32,na,n)
    A,B = zeros(nx,nx,n),zeros(nx,na,n)
    rstate,raction = zeros(nx,n),zeros(na,n)
    scores,raw,errors = Float64[],Vector{Float32}[],String[]
    rewards,parts = zeros(n),zeros(4,n)
    valid,terminated,truncated = falses(n),falses(n),falses(n)
    attempted = 0
    for (i,lane) in pairs(lanes)
        first = (i-1)*h+1
        for t in first:i*h
            if attempted >= remaining
                t > first && (truncated[t-1]=true)
                break
            end
            xo = Float32.(lane.state[2:end])
            o = (xo.-mu)./sigma
            noise[:,t] = randn(lane.rng,Float32,na)
            a = vec(reparameterized_action(actor,reshape(o,:,1),noise[:,t:t]))
            attempted += 1
            step = try
                task.step(lane.env,lane.state,a;gradients=true)
            catch err
                err isa HopperPhysicsError || rethrow()
                # The failure itself has no reward/gradient. Bootstrap a preceding
                # valid prefix, then give this lane a fresh physical initial state.
                t > first && !terminated[t-1] && (truncated[t-1]=true)
                push!(errors,sprint(showerror,err))
                reset_lane!(lane,task)
                break
            end
            xn = Float32.(step.state[2:end])
            push!(raw,xo)
            obs[:,t],next_obs[:,t] = o,(xn.-mu)./sigma
            A[:,:,t],B[:,:,t] = step.A,step.B
            actions[:,t],rewards[t] = a,step.reward
            parts[:,t] = [step.terms.progress,step.terms.control,step.terms.contact,step.terms.survive]
            rstate[:,t] = step.contact_state
            raction[:,t] = step.contact_action - 0.01 .* a
            valid[t] = true
            lane.state = step.state
            lane.length += 1
            lane.score += step.reward
            terminated[t] = step.terminated
            truncated[t] = !terminated[t] && lane.length>=cfg.episode_length
            if terminated[t] || truncated[t]
                push!(raw,xn)
                push!(scores,lane.score)
                reset_lane!(lane,task)
            elseif t==i*h
                push!(raw,xn)
            end
        end
    end
    (;obs,next_obs,actions,noise,A,B,rstate,raction,rewards,parts,valid,terminated,truncated,
      raw,scores,errors,attempted)
end

function hopper_actor_gradients(actor,target,b,sigma,cfg)
    n = length(b.valid)
    nx,na = size(b.B,1),size(b.B,2)
    P = zeros(na,nx,n)
    bootstrap = zeros(nx,n)
    rnext = zeros(nx,n)
    for t in findall(b.valid)
        o, noise = b.obs[:,t], b.noise[:,t:t]
        get_action(v) = vec(reparameterized_action(actor,reshape(v,:,1),noise))
        P[:,2:nx,t] = Flux.jacobian(get_action,o)[1] ./ sigma'
        if b.truncated[t] || t%cfg.horizon==0
            # Omit world X, exactly as the observation adapter does.
            bo = b.next_obs[:,t]
            bootstrap[2:nx,t] = Flux.gradient(v->sum(target(v)),bo)[1] ./ sigma
        end
        rnext[nx÷2+1,t] = 1.  # d(progress)/d(next vx)
    end
    g = closed_loop_action_gradients(b.A,b.B,rnext,P,bootstrap,b.terminated,b.truncated,
        cfg.gamma,cfg.horizon,cfg.envs; r_current=b.rstate,r_action=b.raction,valid=b.valid)
    action_grad = Float32.(g)
    all(isfinite,action_grad) || throw(DomainError("nonfinite action adjoint"))
    ids = findall(b.valid)
    params = Flux.params(actor)
    grads = Flux.gradient(params) do
        a = reparameterized_action(actor,b.obs[:,ids],b.noise[:,ids])
        -sum(a .* action_grad[:,ids])/length(ids)
    end
    grads
end

function optimize_hopper!(actor,critic,target,actor_opt,critic_opt,b,sigma,cfg)
    ids = findall(b.valid)
    v = Float64.(vec(target(b.next_obs)))
    returns = td_lambda_returns(b.rewards,v,b.terminated,b.truncated,cfg.gamma,cfg.lambda,
        cfg.horizon,cfg.envs;valid=b.valid)
    targets = Float32.(returns)
    actor_loss = segmented_actor_loss(b.rewards,v,b.terminated,b.truncated,cfg.gamma,
        cfg.horizon,cfg.envs;valid=b.valid)
    grads = hopper_actor_gradients(actor,target,b,sigma,cfg)
    ap,cp = Flux.params(actor),Flux.params(critic)
    anorm = clip_gradient_norm!(grads,ap,cfg.max_grad_norm)
    Flux.Optimise.update!(actor_opt,ap,grads)
    loss_sum, batches, cnorm = 0.,0,0.
    batch_size = max(1,length(ids)÷cfg.critic_batches)
    for _ in 1:cfg.critic_iterations, batch in Iterators.partition(ids,batch_size)
        xb,yb = b.obs[:,batch],targets[batch]
        loss = Flux.Losses.mse(vec(critic(xb)),yb)
        isfinite(loss) || throw(DomainError("nonfinite critic loss"))
        gc = Flux.gradient(cp) do
            Flux.Losses.mse(vec(critic(xb)),yb)
        end
        cnorm = max(cnorm,clip_gradient_norm!(gc,cp,cfg.max_grad_norm))
        Flux.Optimise.update!(critic_opt,cp,gc)
        loss_sum += loss
        batches += 1
    end
    update_target!(target,critic,cfg.target_alpha)
    (;actor_loss,actor_grad=anorm,critic_grad=cnorm,critic_loss=loss_sum/batches)
end

function policy_file(path,actor,mu,variance,cfg,update,batch_attempts,attempted_steps,valid_steps,score,task=HOPPER_TASK)
    data = (;format=task.format,actor,mu,variance,cfg,update,attempts=attempted_steps,batch_attempts,
            attempted_steps,valid_steps,score)
    temp = path*".tmp"
    open(io->serialize(io,data),temp,"w")
    mv(temp,path;force=true)
end

function train_hopper(cfg,folder,task=HOPPER_TASK)
    all(>(0),(cfg.envs,cfg.horizon,cfg.hz,cfg.substeps,cfg.episode_length,cfg.updates,
        cfg.checkpoint_interval,cfg.critic_iterations,cfg.critic_batches)) || error("positive training dimensions required")
    cfg.attempt_step_budget >= 0 || error("attempt budget must be nonnegative")
    mkpath(folder)
    existing = readdir(folder)
    any(f -> f in ("config.json","training_status.json","metrics.csv","failures.log",
        "policy_best.jls","policy_final.jls") || startswith(f,"checkpoint_update_"), existing) &&
        error("prior training run found in output directory")
    Random.seed!(cfg.seed)
    nx = length(task.fields)
    actor = GaussianActor(nx-1,nx÷2-3;output_scale=0.01,initial_logstd=-5.)
    critic = Chain(ant_dense(nx-1,64),AntLayerNorm(64),elu,ant_dense(64,64),
                   AntLayerNorm(64),elu,ant_dense(64,1))
    target = deepcopy(critic)
    ao = Flux.Optimise.ADAM(cfg.actor_lr,(0.7,0.95),eps(Float64))
    co = Flux.Optimise.ADAM(cfg.critic_lr,(0.7,0.95),eps(Float64))
    lanes = [new_lane(cfg,cfg.seed+997i,task) for i in 1:cfg.envs]
    mu,variance,cnt = zeros(Float32,nx-1),ones(Float32,nx-1),1e-4
    attempts,update,attempted_steps,valid_steps,nfailure,nskips = 0,0,0,0,0,0
    best,started = nothing,time()
    episode_returns = Float64[]
    rollout_rewards = Float64[]
    function save_candidate()
        path = joinpath(folder,@sprintf("checkpoint_update_%06d.jls",update))
        if !isfile(path)
            score = hopper_window_score(rollout_rewards,update)
            policy_file(path,actor,mu,variance,cfg,update,attempts,attempted_steps,valid_steps,score,task)
            best = rank_hopper_candidate(folder,path,rollout_rewards,update,best)
        end
        path
    end
    config = Dict{String,Any}(string(f)=>getproperty(cfg,f) for f in fieldnames(typeof(cfg)))
    config["policy_format"] = task.format
    config["julia_threads"] = Threads.nthreads()
    collect_batch! = get(task,:collect_batch!,collect_hopper!)
    write_json(joinpath(folder,"config.json"),config)
    function status(state;detail="")
        write_json(joinpath(folder,"training_status.json"),
            (;status=state,updates=update,attempts=attempted_steps,batch_attempts=attempts,attempted_env_steps=attempted_steps,
              valid_env_steps=valid_steps,numerical_failures=nfailure,skipped_batches=nskips,
              best_update=best===nothing ? nothing : best.update,
              best_rollout_reward_mean_50=best===nothing ? nothing : best.score,
              wall_seconds=time()-started,detail))
    end
    metrics = open(joinpath(folder,"metrics.csv"),"w")
    errors = open(joinpath(folder,"failures.log"),"w")
    println(metrics,"update,attempts,batch_attempts,valid_env_steps,numerical_failures,skipped_batches,actor_loss,critic_loss,actor_grad,critic_grad,progress,control,contact,survive,total,rollout_reward_mean,rollout_reward_mean_50,episode_return_100,wall_seconds")
    try
        status("running")
        while update < cfg.updates
            remaining = cfg.attempt_step_budget==0 ? typemax(Int) : cfg.attempt_step_budget-attempted_steps
            remaining <= 0 && break
            attempts += 1
            sigma = sqrt.(variance.+1f-5)
            b = collect_batch!(lanes,actor,mu,sigma,cfg,remaining,task)
            attempted_steps += b.attempted
            valid_steps += count(b.valid)
            nfailure += length(b.errors)
            for message in b.errors
                println(errors,attempts,'\t',message)
            end
            flush(errors)
            if !any(b.valid)
                nskips += 1
                status("running")
                continue
            end
            # Completed episode scores are a separate diagnostic.
            append!(episode_returns,b.scores)
            episode_returns = last(episode_returns,min(100,length(episode_returns)))
            r = optimize_hopper!(actor,critic,target,ao,co,b,sigma,cfg)
            mu,variance,cnt = update_running_stats(mu,variance,cnt,reduce(hcat,b.raw))
            update += 1
            t = vec(mean(b.parts[:,b.valid],dims=2))
            push!(rollout_rewards,hopper_rollout_reward(b.rewards,cfg.envs))
            window_score = hopper_window_score(rollout_rewards,update)
            println(metrics,join((update,attempted_steps,attempts,valid_steps,nfailure,nskips,
                r.actor_loss,r.critic_loss,r.actor_grad,r.critic_grad,t...,sum(t),
                last(rollout_rewards),ismissing(window_score) ? "" : window_score,
                isempty(episode_returns) ? "" : mean(episode_returns),time()-started),','))
            flush(metrics)
            update % cfg.checkpoint_interval == 0 && save_candidate()
            status("running")
        end
        if update > 0
            endpoint = save_candidate()
            publish_checkpoint_link(folder,"policy_final.jls",endpoint)
        else
            policy_file(joinpath(folder,"policy_final.jls"),actor,mu,variance,cfg,
                update,attempts,attempted_steps,valid_steps,missing,task)
        end
        label = update==cfg.updates ? "completed" : "attempt_budget_exhausted"
        status(label;detail=best===nothing ? "no saved checkpoint with a complete finite 50-update window" : "")
    catch err
        status("failed";detail=sprint(showerror,err))
        rethrow()
    finally
        close(metrics)
        close(errors)
    end
end

function replay_hopper(policy,starts_path;trajectory=nothing,task=HOPPER_TASK)
    cfg = policy.cfg
    env = task.env(hz=cfg.hz,substeps=cfg.substeps)
    starts = read_hopper_starts(starts_path,task.fields)
    horizon = 20cfg.hz
    sigma = sqrt.(policy.variance.+1f-5)
    starts_out = []
    trace = trajectory===nothing ? nothing : open(trajectory,"w")
    paired_feet = length(env.foot_contact_ids) == 4
    try
        trace===nothing || println(trace,"start,step,",join(task.fields,','),",reward,foot_J_Ns,foot_clearance_m",
            paired_feet ? ",right_support,left_support" : "")
        for s in starts
            x,steps,score = copy(s.state),0,0.
            air,touchdowns,was_air,support = 0,0,false,0
            foot_air,slip_sum,max_gap = 0,0.,-Inf
            reason,detail = "horizon",""
            if trace!==nothing
                println(trace,join((s.id,0,x...,"","",""),','),paired_feet ? ",," : "")
            end
            for k in 1:horizon
                o = (Float32.(x[2:end]).-policy.mu)./sigma
                action = tanh.(policy.actor(o))
                if !all(isfinite,action)
                    reason,detail = "numerical_failure","nonfinite policy action"
                    break
                end
                step = try
                    task.step(env,x,action)
                catch err
                    err isa HopperPhysicsError || rethrow()
                    reason,detail = "numerical_failure",sprint(showerror,err)
                    break
                end
                x,steps = step.state,k
                score += step.reward
                is_air = !step.any_contact
                foot_air += !step.foot_contact
                support += step.foot_contact
                slip_sum += step.foot_slip
                max_gap = max(max_gap,step.foot_gap)
                air += is_air
                touchdowns += was_air && !is_air
                was_air = is_air
                if trace!==nothing
                    feet = paired_feet ? (Int(any(step.foot_active[1:2])),Int(any(step.foot_active[3:4]))) : ()
                    println(trace,join((s.id,k,x...,step.reward,step.foot_impulse,step.foot_gap,feet...),','))
                end
                if step.terminated
                    reason = "fall"
                    break
                end
            end
            dx = x[1]-s.state[1]
            push!(starts_out,(;start=parse(Int,s.id),steps,reason,dx_m=dx,
                passed=(reason=="horizon" && steps==horizon && dx>=10),foot_airborne_steps=foot_air,
                foot_airborne_fraction=steps==0 ? 0. : foot_air/steps,flight_samples=air,
                foot_support_samples=support,landings_sampled=touchdowns,max_foot_gap_m=steps==0 ? nothing : max_gap,
                mean_foot_slip_during_support_m_s=support==0 ? nothing : slip_sum/support,
                episode_return=score,detail))
        end
    finally
        trace===nothing || close(trace)
    end
    (;update=policy.update,attempts=policy.attempts,attempted_env_steps=policy.attempted_steps,
      valid_env_steps=policy.valid_steps,horizon_steps=horizon,control_hz=cfg.hz,
      physics_substeps=cfg.substeps,starts=starts_out)
end

function hopper_main(args,task=HOPPER_TASK)
    isempty(args) && error("train --output DIR [--seed N --updates N ...] | eval --checkpoint PATH --starts CSV --output JSON [--trajectory CSV]")
    cmd = args[1]
    iseven(length(args)-1) || error("expected option/value pairs")
    kv = Dict(replace(args[i],"--"=>"" )=>args[i+1] for i in 2:2:length(args))
    if cmd == "train"
        out = pop!(kv,"output")
        defaults = HopperConfig()
        fields = Dict(replace(string(f),'_'=>'-')=>f for f in fieldnames(HopperConfig))
        keys_bad = setdiff(keys(kv),keys(fields))
        isempty(keys_bad) || error("unknown train options $keys_bad")
        parsed = [fields[k]=>parse(typeof(getproperty(defaults,fields[k])),v) for (k,v) in kv]
        train_hopper(HopperConfig(;parsed...),out,task)
    elseif cmd == "eval"
        issubset(keys(kv),["checkpoint","starts","output","trajectory"]) || error("unknown eval option")
        policy = open(deserialize,kv["checkpoint"])
        policy.format==task.format || error("checkpoint incompatible with this task")
        out = replay_hopper(policy,kv["starts"];trajectory=get(kv,"trajectory",nothing),task)
        write_json(kv["output"],merge(out,(;checkpoint=abspath(kv["checkpoint"]))))
    elseif cmd == "screen"
        issubset(keys(kv),["run-dir","starts"]) || error("unknown screen option")
        folder = kv["run-dir"]
        starts = read_hopper_starts(kv["starts"],task.fields)
        [s.id for s in starts]==string.(0:10) && all(iszero,starts[1].state) ||
            error("screening requires standard start 0 followed by ten fixed perturbations")
        policies = sort(filter(f -> occursin(r"^checkpoint_update_[0-9]+\.jls$", f),readdir(folder)))
        # Off-schedule terminal checkpoints are evaluated through the endpoint roles.
        filter!(f -> parse(Int,splitext(f)[1][length("checkpoint_update_")+1:end]) % 100 == 0, policies)
        append!(policies,filter(f -> isfile(joinpath(folder,f)),["policy_best.jls","policy_final.jls"]))
        isempty(policies) && error("no policy checkpoints found in $folder")
        for name in policies
            source = joinpath(folder,name)
            dest = joinpath(folder,"evaluations",splitext(name)[1]*".json")
            hopper_main(["eval","--checkpoint",source,"--starts",kv["starts"],"--output",dest],task)
        end
    else
        error("unknown planar SHAC command $cmd")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    hopper_main(ARGS)
end

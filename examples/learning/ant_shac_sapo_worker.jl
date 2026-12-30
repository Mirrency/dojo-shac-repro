#=Worker collection with explicit, checked physics and fixed sampling noise.=#
if !isdefined(Main,:AntDFlexCompatConfig)
    include(joinpath(@__DIR__,"ant_dflex_compat.jl"))
end
if !isdefined(Main,:ant_dflex9_make_environment)
    include(joinpath(@__DIR__,"ant_dflex9_dojo.jl"))
end
using Flux, Random, LinearAlgebra, Statistics

mutable struct GaussianActor
    trunk::Chain
    mean::Dense
    logstd::Vector{Float32}
end
Flux.@functor GaussianActor
(actor::GaussianActor)(obs)=actor.mean(actor.trunk(obs))

"""Mineral SAPO actor: state-dependent log standard deviation and tanh law."""
mutable struct SapoActor
    trunk::Chain
    mean::Dense
    logstd_head::Dense
end
Flux.@functor SapoActor
(actor::SapoActor)(obs)=actor.mean(actor.trunk(obs))
sapo_silu(x)=x.*(one(eltype(x))./(one(eltype(x)).+exp.(-x)))
sapo_logstd(actor::SapoActor,obs)=clamp.(actor.logstd_head(actor.trunk(obs)),-5f0,2f0)
function SapoActor(input_dim,action_dim,hidden=64;output_scale=1.0,initial_logstd=-1.0)
    hidden==64 || throw(ArgumentError("reference architecture uses fixed units 128/64/32; hidden must be 64"))
    trunk=Chain(ant_dense(input_dim,128;gain=1),AntLayerNorm(128),elu,
        ant_dense(128,64;gain=1),AntLayerNorm(64),elu,ant_dense(64,32;gain=1),AntLayerNorm(32),sapo_silu)
    mean=ant_dense(32,action_dim;gain=1);mean.weight .*=Float32(output_scale)
    logstd=ant_dense(32,action_dim;gain=1);logstd.weight .*=0f0;logstd.bias.=Float32(initial_logstd)
    SapoActor(trunk,mean,logstd)
end

mutable struct SapoDoubleCritic
    q1::Chain
    q2::Chain
end
Flux.@functor SapoDoubleCritic
(critic::SapoDoubleCritic)(obs)=min.(vec(critic.q1(obs)),vec(critic.q2(obs)))
sapo_critic_values(c::SapoDoubleCritic,obs)=(vec(c.q1(obs)),vec(c.q2(obs)))
function make_sapo_critic()
    make()=Chain(ant_dense(37,64;gain=1),AntLayerNorm(64),sapo_silu,
        ant_dense(64,64;gain=1),AntLayerNorm(64),sapo_silu,ant_dense(64,1;gain=1))
    SapoDoubleCritic(make(),make())
end
struct AntLayerNorm
    scale::Vector{Float32}
    bias::Vector{Float32}
    epsilon::Float32
end
Flux.@functor AntLayerNorm
AntLayerNorm(n::Int)=AntLayerNorm(ones(Float32,n),zeros(Float32,n),1f-5)
function (layer::AntLayerNorm)(x)
    centered=x.-mean(x;dims=1)
    normalized=centered./sqrt.(mean(centered.^2;dims=1).+layer.epsilon)
    layer.scale.*normalized.+layer.bias
end
function ant_orthogonal(out,in;gain=sqrt(2))
    n=max(out,in);k=min(out,in)
    fac=qr(randn(Float64,n,k));q=Matrix(fac.Q)[:,1:k]
    q=q*Diagonal(sign.(diag(fac.R)))
    Float32.(gain.*(out>=in ? q : q'))
end
function ant_dense(in,out;gain=sqrt(2))
    layer=Dense(in,out;init=(o,i)->ant_orthogonal(o,i;gain));layer.bias.=0;layer
end
function GaussianActor(input_dim,action_dim,hidden=64;output_scale=1.0,initial_logstd=-1.0)
    hidden==64 || throw(ArgumentError("reference architecture uses fixed units 128/64/32; hidden must be 64"))
    mean=ant_dense(32,action_dim)
    mean.weight .*= Float32(output_scale)
    GaussianActor(Chain(ant_dense(input_dim,128),AntLayerNorm(128),elu,
        ant_dense(128,64),AntLayerNorm(64),elu,ant_dense(64,32),AntLayerNorm(32),elu),
        mean,fill(Float32(initial_logstd),action_dim))
end
make_ant_critic()=Chain(ant_dense(37,64),AntLayerNorm(64),elu,
    ant_dense(64,64),AntLayerNorm(64),elu,ant_dense(64,1))
function ant_policy_action(raw,action_mode)
    action_mode=="direct_torque" && return raw
    action_mode=="dflex" && return tanh.(raw)
    throw(ArgumentError("unknown action mode"))
end
reparameterized_action(actor,obs,noise;action_mode="dflex")=
    ant_policy_action(actor(obs).+exp.(reshape(actor.logstd,:,1)).*noise,action_mode)
function reparameterized_action(actor::SapoActor,obs,noise;action_mode="dflex")
    raw=actor(obs).+exp.(sapo_logstd(actor,obs)).*noise
    ant_policy_action(raw,action_mode)
end
# Batch actor evaluation is deliberately a thin wrapper around the same
# matrix path used by the scalar policy.  Keeping it here makes the rollout
# collector independent of the actor type while avoiding one network call per
# environment once the time-major collector is enabled.
actor_forward_batch(actor,observations,noises;action_mode="dflex")=
    reparameterized_action(actor,observations,noises;action_mode)

function batch_policy_outputs(actor,observations,noises;action_mode="dflex",sapo=false,
        entropy_noises=noises)
    if sapo || actor isa SapoActor
        mu=actor(observations);logstd=sapo_logstd(actor,observations)
        raw=mu.+exp.(logstd).*noises;actions=ant_policy_action(raw,action_mode)
        logp,_,_=sapo_sample_logprob(actor,observations,noises;action_mode)
        entropy=-sapo_sample_logprob(actor,observations,entropy_noises;action_mode)[1]
        return actions,raw,vec(logp),vec(entropy),mu
    end
    mu=actor(observations);logstd=reshape(actor.logstd,:,1)
    raw=mu.+exp.(logstd).*noises;actions=ant_policy_action(raw,action_mode)
    logp=vec(sum(-0.5f0.*(noises.^2 .+2f0.*logstd.+log(2f0*pi));dims=1))
    entropy=vec(sum(logstd.+0.5f0*log(2f0*pi*exp(1f0));dims=1))
    actions,raw,logp,entropy,mu
end
function sapo_sample_logprob(actor::SapoActor,obs,noise;action_mode="dflex")
    raw=actor(obs).+exp.(sapo_logstd(actor,obs)).*noise
    action=ant_policy_action(raw,action_mode)
    logstd=sapo_logstd(actor,obs)
    base=-0.5f0.*(noise.^2 .+2f0.*logstd.+log(2f0*pi))
    correction=2f0.*(log(2f0).-raw.-softplus.(-2f0.*raw))
    vec(sum(base.-correction;dims=1)),action,raw
end
function dojo_worker_action_and_logprob(actor,obs,rng,stochastic;action_mode="dflex")
    noise=stochastic ? randn(rng,Float32,size(actor(obs))) : zeros(Float32,size(actor(obs)))
    mu=actor(obs);sigma=exp.(reshape(actor.logstd,:,1));raw=mu.+sigma.*noise
    logprob=vec(sum(-0.5f0.*(noise.^2 .+2f0.*reshape(actor.logstd,:,1).+log(2f0*pi));dims=1))
    entropy=vec(sum(reshape(actor.logstd,:,1).+0.5f0*log(2f0*pi*exp(1f0));dims=1)).+zeros(Float32,size(obs,2))
    ant_policy_action(raw,action_mode),raw,logprob,entropy
end
getcfg(cfg,key,default)=hasproperty(cfg,key) ? getproperty(cfg,key) : default
worker_environment_config(cfg)=AntDFlexCompatConfig(episode_length=cfg.episode_length,
    timestep=getcfg(cfg,:control_dt,1/60),physics_substeps=getcfg(cfg,:physics_substeps,16),
    dampers=getcfg(cfg,:dampers,1.0),springs=getcfg(cfg,:springs,0.0),
    action_scale=getcfg(cfg,:action_scale,200.0),mass_scale=getcfg(cfg,:mass_scale,1.0),
    action_mode=getcfg(cfg,:action_mode,"dflex"),
    reward_mode=getcfg(cfg,:reward_mode,"ars_velocity"),
    height_reward_weight=getcfg(cfg,:height_reward_weight,0.0),
    height_reward_target=getcfg(cfg,:height_reward_target,0.55),
    upright_reward_weight=getcfg(cfg,:upright_reward_weight,0.1),
    heading_reward_weight=getcfg(cfg,:heading_reward_weight,0.05),
    action_reward_weight=getcfg(cfg,:action_reward_weight,0.005),
    contact_reward_weight=getcfg(cfg,:contact_reward_weight,0.0),
    balance_bonus_weight=getcfg(cfg,:balance_bonus_weight,0.02),
    active_set_gradient_policy=Symbol(getcfg(cfg,:active_set_gradient_policy,"strict")),
    active_set_branch_mode=Symbol(getcfg(cfg,:active_set_branch_mode,"average")),
    active_set_branch_epsilon=getcfg(cfg,:active_set_branch_epsilon,0.05),
    active_set_branch_consistency_tol=getcfg(cfg,:active_set_branch_consistency_tol,0.05),
    gradient_fallback=getcfg(cfg,:gradient_fallback,false),
    fallback_factor=getcfg(cfg,:fallback_factor,2.0))
function worker_solver_float(name, default)
    raw=get(ENV,name,"")
    isempty(raw) ? default : parse(Float64,raw)
end
function resolve_gradient_vjp_config(cfg)
    requested=String(getcfg(cfg,:gradient_vjp_source,"auto"))
    schedule=String(getcfg(cfg,:solver_continuation_schedule,"legacy"))
    requested in ("auto","strict","relaxed","independent_relaxed") ||
        throw(ArgumentError("gradient_vjp_source must be auto, strict, relaxed, or independent_relaxed"))
    source=requested=="auto" ? (schedule=="paper" ? "relaxed" : "strict") : requested
    kappa_tol=Float64(getcfg(cfg,:solver_continuation_kappa_tol,1e-5))
    requested=="auto" && source!="strict" && getcfg(cfg,:gradient_vjp_mu,0.0)<=0 &&
        return (source=Symbol(source),mu=kappa_tol/5)
    (source=Symbol(source),mu=Float64(getcfg(cfg,:gradient_vjp_mu,0.0)))
end

function worker_solver_options(cfg)
    vjp=resolve_gradient_vjp_config(cfg)
    Dojo.SolverOptions(rtol=getcfg(cfg,:solver_rtol,1e-6),
    btol=getcfg(cfg,:solver_btol,1e-4),max_iter=getcfg(cfg,:solver_max_iter,1000),
    continuation_schedule=Symbol(getcfg(cfg,:solver_continuation_schedule,"legacy")),
    continuation_kappa_tol=getcfg(cfg,:solver_continuation_kappa_tol,1e-5),
    continuation_tau_min=getcfg(cfg,:solver_continuation_tau_min,0.95),
    continuation_tau_max_soc=getcfg(cfg,:solver_continuation_tau_max_soc,0.99),
    fixed_barrier=getcfg(cfg,:solver_fixed_barrier,0.0),
    fixed_barrier_rtol=getcfg(cfg,:solver_fixed_barrier_rtol,1e-6),
    fixed_barrier_btol=getcfg(cfg,:solver_fixed_barrier_btol,1e-6),
    fixed_barrier_stages=getcfg(cfg,:solver_fixed_barrier_stages,1),
    fixed_barrier_decay=getcfg(cfg,:solver_fixed_barrier_decay,0.2),
    fixed_barrier_kkt_damping=getcfg(cfg,:solver_fixed_barrier_kkt_damping,0.0),
    action_homotopy_stages=getcfg(cfg,:action_homotopy_stages,1),
    action_homotopy_start=getcfg(cfg,:action_homotopy_start,0.1),
    action_trust_region_adaptive=getcfg(cfg,:action_trust_region_adaptive,false),
    action_trust_region_strict=getcfg(cfg,:action_trust_region_strict,false),
    action_trust_region_zero_fallback=getcfg(cfg,:action_trust_region_zero_fallback,false),
    action_trust_region_initial=getcfg(cfg,:action_trust_region_initial,0.1),
    action_trust_region_min=getcfg(cfg,:action_trust_region_min,1e-3),
    action_trust_region_growth=getcfg(cfg,:action_trust_region_growth,1.5),
    action_trust_region_shrink=getcfg(cfg,:action_trust_region_shrink,0.5),
    action_trust_region_max_attempts=getcfg(cfg,:action_trust_region_max_attempts,20),
    action_delta_limit=getcfg(cfg,:action_delta_limit,Inf),
    restoration_btol_factor=getcfg(cfg,:restoration_btol_factor,1.0),
    # The validated production value is part of the resolved training
    # configuration.  The environment variable remains an explicit escape
    # hatch for restoration-only diagnostics and is never needed for the
    # production baseline.
    restoration_mu_decay=worker_solver_float("DOJO_RESTORATION_MU_DECAY",
        getcfg(cfg,:solver_restoration_mu_decay,0.3)),
    restoration_strategy=Symbol(getcfg(cfg,:solver_restoration_strategy,"legacy_then_adaptive")),
    restoration_max_attempts=getcfg(cfg,:solver_restoration_max_attempts,5),
    freeze_active_set=getcfg(cfg,:solver_freeze_active_set,false),
    kkt_regularization=worker_solver_float("DOJO_KKT_REGULARIZATION",
        getcfg(cfg,:solver_kkt_regularization,0.0)),
    kkt_regularization_growth=worker_solver_float("DOJO_KKT_REGULARIZATION_GROWTH",
        getcfg(cfg,:solver_kkt_regularization_growth,10.0)),
    kkt_regularization_max=worker_solver_float("DOJO_KKT_REGULARIZATION_MAX",
        getcfg(cfg,:solver_kkt_regularization_max,1.0e-3)),
    gradient_vjp_source=vjp.source,
    gradient_vjp_mu=vjp.mu,
    gradient_snapshot_refine=vjp.source==:relaxed && getcfg(cfg,:gradient_snapshot_refine,true),
    gradient_snapshot_tolerance=getcfg(cfg,:gradient_snapshot_tolerance,1e-11),
    gradient_snapshot_max_iter=getcfg(cfg,:gradient_snapshot_max_iter,50),
    continuation_snapshots=vjp.source==:relaxed ? Any[] : nothing,
    continuation_snapshot_limit=getcfg(cfg,:solver_continuation_snapshot_limit,32),
    warm_start=getcfg(cfg,:solver_warm_start,false),
    trace=getcfg(cfg,:solver_trace,true) ? Any[] : nothing,
    trace_active_set=getcfg(cfg,:solver_trace,true))
end
dojo_worker_make_environment(cfg)=dojo_worker_make_environment(cfg,worker_environment_config(cfg))
dojo_worker_make_environment(cfg,ecfg)=cfg.compatibility_adapter=="ant_dflex9_dojo" ?
    ant_dflex9_make_environment(ecfg) : ant_dflex_make_environment(ecfg)
dojo_worker_reset!(env)=ant_dflex_reset!(env)
dojo_worker_policy_observation(obs,prev,cfg=nothing)=ant_dflex_observation(obs,prev;
    physics_dt=cfg===nothing ? 1/960 : cfg.control_dt/cfg.physics_substeps)
dojo_worker_reward(env,before,action,after,cfg=AntDFlexCompatConfig())=
    ant_training_reward_terms(after,action;cfg,env).total
dojo_worker_reward_state_gradient(state,timestep,cfg=AntDFlexCompatConfig())=
    ant_training_reward_gradient(state[1:28],cfg)

const DOJO_WORKER_ENVS=Ref{Any}(nothing)
const DOJO_WORKER_ECFG=Ref{Any}(nothing)
const DOJO_WORKER_SOLVER_OPTIONS=Ref{Any}(nothing)
const DOJO_WORKER_RNGS=Ref{Any}(nothing)
const DOJO_WORKER_OBS=Ref{Any}(nothing)
const DOJO_WORKER_PREV_ACTIONS=Ref{Any}(nothing)
const DOJO_WORKER_EPISODE_STEPS=Ref{Any}(nothing)
const DOJO_WORKER_EPISODE_REWARDS=Ref{Any}(nothing)
const DOJO_WORKER_COMPONENTS=Ref{Any}(nothing)
const DOJO_WORKER_ROLLOUT_BUFFERS=Ref{Any}(nothing)
const DOJO_WORKER_POLICY_BATCH=Ref{Any}(nothing)
const DOJO_WORKER_LAST_PRE=Ref{Any}(nothing)
const DOJO_WORKER_COLLECTIONS=Ref(0)
const DOJO_WORKER_GC_INTERVAL=Ref(10)
const DOJO_WORKER_THREAD_IDS=Ref(Int[])

# Stateful acceptance/logging callbacks must belong to an environment, never a
# thread: tasks can run on different threads on subsequent collections.
struct AntEnvironmentAudits
    callbacks::Vector{Any}
end
AntEnvironmentAudits(callbacks::AbstractVector)=AntEnvironmentAudits(Any[callbacks...])
dojo_worker_transition_context()=get(task_local_storage(),:dojo_ant_pre,DOJO_WORKER_LAST_PRE[])

mutable struct AntRolloutBuffer
    horizon::Int
    arrays::Dict{Symbol,Any}
    completed_rewards::Vector{Float64}
    completed_lengths::Vector{Int}
    completed_components::Vector{Vector{Float64}}
end

"""Reusable workspace for one time slice of batched actor inference."""
mutable struct AntPolicyBatchWorkspace
    observations::Matrix{Float32}
    noises::Matrix{Float32}
    entropy_noises::Matrix{Float32}
    actions::Matrix{Float32}
    raw_actions::Matrix{Float32}
    logprobs::Vector{Float32}
    entropies::Vector{Float32}
    means::Matrix{Float32}
end
function AntPolicyBatchWorkspace(n::Int)
    AntPolicyBatchWorkspace(zeros(Float32,37,n),zeros(Float32,8,n),
        zeros(Float32,8,n),zeros(Float32,8,n),zeros(Float32,8,n),
        zeros(Float32,n),zeros(Float32,n),zeros(Float32,8,n))
end

function AntRolloutBuffer(horizon,component_count; gradients=true)
    arrays=Dict{Symbol,Any}(
        :observations=>zeros(Float32,37,horizon),
        :next_observations=>zeros(Float32,37,horizon),
        :raw_observations=>zeros(Float32,37,horizon+1),
        :states=>zeros(Float64,36,horizon),
        :next_states=>zeros(Float64,36,horizon),
        :raw_actions=>zeros(Float32,8,horizon),
        :executed_actions=>zeros(Float64,8,horizon),
        :noises=>zeros(Float32,8,horizon),
        :entropy_noises=>zeros(Float32,8,horizon),
        :valids=>falses(horizon),
        :executed_action_fractions=>ones(Float64,horizon),
        :partial_action_accepts=>falses(horizon),
        :trust_region_attempt_counts=>zeros(Int,horizon),
        :boundary_transitions=>falses(horizon),
        :rewards=>zeros(Float64,horizon),
        :components=>zeros(Float64,component_count,horizon),
        :certificate_ratios=>zeros(Float64,horizon),
        :active_set_switch_counts=>zeros(Int,horizon),
        :active_set_near_switch_counts=>zeros(Int,horizon),
        :gradient_vjp_snapshot_mus=>fill(NaN,horizon),
        :gradient_vjp_snapshot_convergeds=>falses(horizon),
        :gradient_vjp_snapshot_residuals=>fill(NaN,horizon),
        :gradient_vjp_snapshot_barriers=>fill(NaN,horizon),
        :gradient_vjp_same_physical_steps=>falses(horizon),
        :terminateds=>falses(horizon),
        :truncateds=>falses(horizon),
        :contact_state_gradients=>zeros(Float64,28,horizon),
        :contact_action_gradients=>zeros(Float64,8,horizon),
        :contact_vjp_valids=>trues(horizon),
        :gradient_valids=>trues(horizon),
        :gradient_skip_reasons=>fill("",horizon),
        :logprobs=>zeros(Float32,horizon),
        :entropies=>zeros(Float32,horizon))
    if gradients
        arrays[:state_jacobians]=zeros(Float64,28,28,horizon)
        arrays[:control_jacobians]=zeros(Float64,28,8,horizon)
    else
        arrays[:state_jacobians]=nothing
        arrays[:control_jacobians]=nothing
    end
    AntRolloutBuffer(horizon,arrays,Float64[],Int[],Vector{Float64}[])
end

function reset_rollout_buffer!(b::AntRolloutBuffer)
    for (key,a) in b.arrays
        a===nothing && continue
        if key in (:gradient_vjp_snapshot_mus,:gradient_vjp_snapshot_residuals,
                   :gradient_vjp_snapshot_barriers)
            fill!(a,NaN)
        elseif key==:executed_action_fractions
            fill!(a,1.0)
        elseif key in (:contact_vjp_valids,:gradient_valids)
            fill!(a,true)
        elseif key==:gradient_skip_reasons
            fill!(a,"")
        else
            fill!(a,zero(eltype(a)))
        end
    end
    empty!(b.completed_rewards);empty!(b.completed_lengths);empty!(b.completed_components)
    b
end

# Julia 1.9's automatic minor collections can leave large amounts of transient
# solver data in the old generation during long rollouts. Bound that retention
# at batch boundaries, without touching the physical state or learning state.
function dojo_worker_reset_memory!()
    interval=parse(Int,get(ENV,"DOJO_WORKER_GC_INTERVAL","10"))
    interval>=0 || throw(ArgumentError("DOJO_WORKER_GC_INTERVAL must be nonnegative"))
    DOJO_WORKER_GC_INTERVAL[]=interval
    DOJO_WORKER_COLLECTIONS[]=0
    DOJO_WORKER_LAST_PRE[]=nothing
    DOJO_WORKER_THREAD_IDS[]=Int[]
    nothing
end
function dojo_worker_memory_boundary!()
    DOJO_WORKER_COLLECTIONS[]+=1
    interval=DOJO_WORKER_GC_INTERVAL[]
    if interval>0 && DOJO_WORKER_COLLECTIONS[]%interval==0
        GC.gc(true)
        return true
    end
    false
end

function dojo_random_reset!(env,rng,cfg,ecfg)
    s=ant_dflex_reset!(env,ecfg)
    if getcfg(cfg,:stochastic_init,false)
        if getcfg(cfg,:stochastic_init_profile,"dflex")=="evaluation_range"
            s[3]+=0.04*(rand(rng)-0.5)
            s[4:6].+=0.06.*(rand(rng,3).-0.5)
            s[13:2:27].+=0.08.*(rand(rng,8).-0.5)
        else
            s[1:3].+=0.2.*(rand(rng,3).-0.5)
            axis=rand(rng,3).-0.5;axis./=norm(axis)
            s[4:6].=axis.*((rand(rng)-0.5)*pi/12)
            s[13:2:27].+=0.4.*(rand(rng,8).-0.5)
            s[7:12].=0.5.*(rand(rng,6).-0.5)
            s[14:2:28].=0.5.*(rand(rng,8).-0.5)
        end
        Dojo.set_maximal_state!(env.mechanism,Dojo.minimal_to_maximal(env.mechanism,s))
        s=Float64.(DojoEnvironments.get_state(env)[1:28])
    end
    s
end
dojo_random_reset!(env,rng,cfg)=dojo_random_reset!(env,rng,cfg,worker_environment_config(cfg))
function dojo_worker_init!(n,cfg,offset)
    dojo_worker_reset_memory!()
    # Environment-level threading is already parallelized by Julia tasks.  A
    # BLAS thread per task would multiply the worker count and create a second
    # scheduler, which is both slower and a major source of transient memory.
    # Keep this setting explicit so callers can opt into a different BLAS
    # budget for serial diagnostics.
    blas_threads = getcfg(cfg,:parallel_envs,false) ? 1 :
        max(1,parse(Int,get(ENV,"DOJO_BLAS_THREADS","1")))
    LinearAlgebra.BLAS.set_num_threads(blas_threads)
    ecfg=worker_environment_config(cfg)
    DOJO_WORKER_ENVS[]=[dojo_worker_make_environment(cfg,ecfg) for _ in 1:n]
    DOJO_WORKER_ECFG[]=ecfg
    DOJO_WORKER_SOLVER_OPTIONS[]=[worker_solver_options(cfg) for _ in 1:n]
    DOJO_WORKER_RNGS[]=[MersenneTwister(cfg.seed+(offset+i)*1000) for i in 1:n]
    DOJO_WORKER_OBS[]=[dojo_random_reset!(e,r,cfg,ecfg) for (e,r) in zip(DOJO_WORKER_ENVS[],DOJO_WORKER_RNGS[])]
    DOJO_WORKER_PREV_ACTIONS[]=[zeros(8) for _ in 1:n]
    DOJO_WORKER_EPISODE_STEPS[]=zeros(Int,n)
    DOJO_WORKER_EPISODE_REWARDS[]=zeros(n)
    component_count=length(ant_reward_component_labels(ecfg))
    DOJO_WORKER_COMPONENTS[]=zeros(component_count,n)
    DOJO_WORKER_ROLLOUT_BUFFERS[]=[AntRolloutBuffer(cfg.horizon,component_count;
        gradients=cfg.algorithm in ("SHAC","SAPO")) for _ in 1:n]
    DOJO_WORKER_POLICY_BATCH[]=AntPolicyBatchWorkspace(n)
    true
end
function dojo_worker_snapshot()
    deepcopy((envs=DOJO_WORKER_ENVS[],rngs=DOJO_WORKER_RNGS[],obs=DOJO_WORKER_OBS[],
        previous=DOJO_WORKER_PREV_ACTIONS[],steps=DOJO_WORKER_EPISODE_STEPS[],
        rewards=DOJO_WORKER_EPISODE_REWARDS[],components=DOJO_WORKER_COMPONENTS[]))
end
function dojo_worker_restore!(s)
    dojo_worker_reset_memory!()
    DOJO_WORKER_ENVS[]=s.envs;DOJO_WORKER_RNGS[]=s.rngs;DOJO_WORKER_OBS[]=s.obs
    DOJO_WORKER_PREV_ACTIONS[]=s.previous;DOJO_WORKER_EPISODE_STEPS[]=s.steps
    DOJO_WORKER_EPISODE_REWARDS[]=s.rewards;DOJO_WORKER_COMPONENTS[]=s.components
    if DOJO_WORKER_ROLLOUT_BUFFERS[]===nothing || length(DOJO_WORKER_ROLLOUT_BUFFERS[])!=length(DOJO_WORKER_ENVS[])
        component_count=size(DOJO_WORKER_COMPONENTS[],1)
        DOJO_WORKER_ROLLOUT_BUFFERS[]=[AntRolloutBuffer(32,component_count) for _ in DOJO_WORKER_ENVS[]]
    end
    if DOJO_WORKER_POLICY_BATCH[]===nothing ||
            size(DOJO_WORKER_POLICY_BATCH[].observations,2)!=length(DOJO_WORKER_ENVS[])
        DOJO_WORKER_POLICY_BATCH[]=AntPolicyBatchWorkspace(length(DOJO_WORKER_ENVS[]))
    end
    true
end
dojo_worker_last_transition()=deepcopy(DOJO_WORKER_LAST_PRE[])

# Preserve physical and warm-start state without copying geometry, storage, or
# solver matrices every step. Rebuild caches only when materializing a failure.
function dojo_worker_transition_snapshot(env,state,previous,action,raw,normalized,
        rollout_step,episode_step; noise=zeros(eltype(raw),length(raw)),mu=raw,env_index=1)
    m=env.mechanism
    (state=copy(state),previous=copy(previous),action=copy(action),
        raw=copy(raw),normalized=copy(normalized),rollout_step=rollout_step,
        episode_step=episode_step,env_index=env_index,noise=copy(noise),mu=copy(mu),
        numerical_state=Dojo.restoration_point(m),
        joint_inputs=[(j.translational.input,j.rotational.input) for j in m.joints])
end
function dojo_worker_failure_snapshot(env,pre)
    saved=deepcopy(env)
    for (j,(t,r)) in zip(saved.mechanism.joints,pre.joint_inputs)
        j.translational.input=t;j.rotational.input=r
    end
    Dojo.restore_restoration_point!(saved.mechanism,pre.numerical_state)
    merge(pre,(env=saved,))
end

"""Restore a worker environment after a rejected physical transition.

The solver mutates its mechanism while attempting a step.  A truncated
rollout must leave the live environment at the exact pre-transition state;
otherwise the next batch would begin from a failed primal/dual iterate even
though the observation and previous action still describe the pre-step state.
"""
function dojo_worker_restore_failed_environment!(i,env,pre)
    saved=dojo_worker_failure_snapshot(env,pre)
    DOJO_WORKER_ENVS[][i]=saved.env
    saved
end

function rollout_from_buffer(buffer::AntRolloutBuffer;max_residual=0.,max_bilinear=0.,
        max_full_residual=0.,failed=false,failure_reason="",failure_step=0,failure_snapshot=nothing)
    a=buffer.arrays
    (;observations=a[:observations],next_observations=a[:next_observations],
      raw_observations=a[:raw_observations],states=a[:states],next_states=a[:next_states],
      raw_actions=a[:raw_actions],executed_actions=a[:executed_actions],
      executed_action_fractions=a[:executed_action_fractions],partial_action_accepts=a[:partial_action_accepts],
      trust_region_attempt_counts=a[:trust_region_attempt_counts],noises=a[:noises],entropy_noises=a[:entropy_noises],
      rewards=a[:rewards],components=a[:components],terminateds=a[:terminateds],truncateds=a[:truncateds],
      boundary_transitions=a[:boundary_transitions],
      valids=a[:valids],certificate_ratios=a[:certificate_ratios],
      active_set_switch_counts=a[:active_set_switch_counts],active_set_near_switch_counts=a[:active_set_near_switch_counts],
      gradient_vjp_snapshot_mus=a[:gradient_vjp_snapshot_mus],gradient_vjp_snapshot_convergeds=a[:gradient_vjp_snapshot_convergeds],
      gradient_vjp_snapshot_residuals=a[:gradient_vjp_snapshot_residuals],gradient_vjp_snapshot_barriers=a[:gradient_vjp_snapshot_barriers],
      gradient_vjp_same_physical_steps=a[:gradient_vjp_same_physical_steps],
      state_jacobians=a[:state_jacobians],control_jacobians=a[:control_jacobians],
      contact_state_gradients=a[:contact_state_gradients],contact_action_gradients=a[:contact_action_gradients],
      contact_vjp_valids=a[:contact_vjp_valids],gradient_valids=a[:gradient_valids],
      gradient_skip_reasons=a[:gradient_skip_reasons],logprobs=a[:logprobs],entropies=a[:entropies],
      completed_rewards=buffer.completed_rewards,completed_lengths=buffer.completed_lengths,
      completed_components=buffer.completed_components,horizon=buffer.horizon,num_envs=1,
      max_residual,max_bilinear,max_full_residual,failed,failure_reason,failure_step,failure_snapshot)
end

function dojo_worker_collect_one!(actor,cfg,obs_mean,obs_std,i,horizon,ecfg,errors,pres)
    env=DOJO_WORKER_ENVS[][i];rng=DOJO_WORKER_RNGS[][i]
    obs=DOJO_WORKER_OBS[][i];previous=DOJO_WORKER_PREV_ACTIONS[][i]
    buffers=DOJO_WORKER_ROLLOUT_BUFFERS[]
    buffers===nothing && error("rollout buffers are not initialized")
    buffer=buffers[i]
    buffer.horizon==horizon || error("rollout buffer horizon mismatch")
    reset_rollout_buffer!(buffer)
    arrays=buffer.arrays
    observations=arrays[:observations];next_observations=arrays[:next_observations]
    states=arrays[:states];next_states=arrays[:next_states]
    raw_observations=arrays[:raw_observations];raw_actions=arrays[:raw_actions]
    noises=arrays[:noises];entropy_noises=arrays[:entropy_noises]
    executed_actions=arrays[:executed_actions];valids=arrays[:valids]
    executed_action_fractions=arrays[:executed_action_fractions]
    partial_action_accepts=arrays[:partial_action_accepts]
    trust_region_attempt_counts=arrays[:trust_region_attempt_counts]
    rewards=arrays[:rewards];components=arrays[:components]
    certificate_ratios=arrays[:certificate_ratios]
    active_set_switch_counts=arrays[:active_set_switch_counts]
    active_set_near_switch_counts=arrays[:active_set_near_switch_counts]
    gradient_vjp_snapshot_mus=arrays[:gradient_vjp_snapshot_mus]
    gradient_vjp_snapshot_convergeds=arrays[:gradient_vjp_snapshot_convergeds]
    gradient_vjp_snapshot_residuals=arrays[:gradient_vjp_snapshot_residuals]
    gradient_vjp_snapshot_barriers=arrays[:gradient_vjp_snapshot_barriers]
    gradient_vjp_same_physical_steps=arrays[:gradient_vjp_same_physical_steps]
    terminateds=arrays[:terminateds];truncateds=arrays[:truncateds]
    state_jacobians=arrays[:state_jacobians];control_jacobians=arrays[:control_jacobians]
    contact_state_gradients=arrays[:contact_state_gradients]
    contact_action_gradients=arrays[:contact_action_gradients]
    contact_vjp_valids=arrays[:contact_vjp_valids]
    gradient_valids=arrays[:gradient_valids]
    gradient_skip_reasons=arrays[:gradient_skip_reasons]
    logprobs=arrays[:logprobs];entropies=arrays[:entropies]
    completed_rewards=buffer.completed_rewards;completed_lengths=buffer.completed_lengths
    completed_components=buffer.completed_components
    failed=false;failure_reason="";failure_step=0
    t_current=0
    max_residual=0.;max_bilinear=0.;max_full_residual=0.
    noise_work=zeros(Float32,8)
    entropy_noise_work=zeros(Float32,8)
    raw_observations[:,1].=dojo_worker_policy_observation(obs,previous,cfg)
    pre=nothing
    solver_opts=DOJO_WORKER_SOLVER_OPTIONS[][i]
    solver_opts.warm_start=false
    solver_opts.trace!==nothing && empty!(solver_opts.trace)
    solver_opts.continuation_snapshots!==nothing && empty!(solver_opts.continuation_snapshots)
    try
        for t in 1:horizon
            t_current=t
            copyto!(view(states,:,t),obs)
            copyto!(view(states,29:36,t),previous)
            normalized=Float32.((ant_augmented_observation(states[:,t];physics_dt=env.mechanism.timestep).-obs_mean)./obs_std)
            observations[:,t].=normalized
            sample_actions=(cfg.algorithm=="SAPO" ? getcfg(cfg,:sapo_sample_actions,true) : cfg.shac_sample_actions)
            sample_actions ? randn!(rng,noise_work) : fill!(noise_work,0f0)
            copyto!(view(noises,:,t),noise_work)
            if cfg.algorithm=="SAPO" && getcfg(cfg,:sapo_use_distr_ent,true)
                randn!(rng,entropy_noise_work)
            else
                copyto!(entropy_noise_work,noise_work)
            end
            copyto!(view(entropy_noises,:,t),entropy_noise_work)
            noise=noise_work;entropy_noise=entropy_noise_work
            if actor isa SapoActor
                logp,aa,rr=sapo_sample_logprob(actor,reshape(normalized,:,1),reshape(noise,:,1);action_mode=getcfg(cfg,:action_mode,"dflex"))
                mu=vec(actor(reshape(normalized,:,1)));raw=vec(rr);action=Float64.(vec(aa));logprobs[t]=logp[1]
                entropies[t]=getcfg(cfg,:sapo_use_distr_ent,true) ?
                    -sapo_sample_logprob(actor,reshape(normalized,:,1),reshape(entropy_noise,:,1);action_mode=getcfg(cfg,:action_mode,"dflex"))[1][1] : -logp[1]
            else
                mu=vec(actor(reshape(normalized,:,1)))
                raw=mu.+exp.(actor.logstd).*noise;action=Float64.(ant_policy_action(raw,getcfg(cfg,:action_mode,"dflex")))
            end
            raw_actions[:,t].=raw
            all(isfinite,raw) || throw(DomainError(raw,"nonfinite reparameterized policy sample"))
            if !(actor isa SapoActor)
                logprobs[t]=sum(-0.5f0.*(noise.^2 .+2f0.*actor.logstd.+log(2f0*pi)))
                entropies[t]=sum(actor.logstd.+0.5f0*log(2f0*pi*exp(1f0)))
            end
            pre=dojo_worker_transition_snapshot(env,obs,previous,
                action,raw,normalized,t,DOJO_WORKER_EPISODE_STEPS[][i];noise,mu,env_index=i)
            task_local_storage(:dojo_ant_pre,pre)
            # Preserve compatibility with existing serial diagnostic hooks.
            !getcfg(cfg,:parallel_envs,false) && (DOJO_WORKER_LAST_PRE[]=pre)
            solver_opts.warm_start=getcfg(cfg,:solver_warm_start,false) && DOJO_WORKER_EPISODE_STEPS[][i]>0
            local transition_result
            transition_result=ant_checked_transition!(env,obs,action;cfg=ecfg,
                previous_action=previous,gradients=cfg.algorithm in ("SHAC","SAPO"),opts=solver_opts)
            valids[t]=true
            action=transition_result.executed_action
            executed_actions[:,t].=action
            executed_action_fractions[t]=hasproperty(transition_result,:action_trust_region_fraction) ?
                transition_result.action_trust_region_fraction : 1.0
            partial_action_accepts[t]=hasproperty(transition_result,:action_trust_region_partial) &&
                transition_result.action_trust_region_partial
            trust_region_attempt_counts[t]=hasproperty(transition_result,:action_trust_region_records) ?
                length(transition_result.action_trust_region_records) : 0
            obs=transition_result.state;certificate_ratios[t]=transition_result.max_certificate_ratio
            max_residual=max(max_residual,transition_result.max_residual);max_bilinear=max(max_bilinear,transition_result.max_bilinear)
            max_full_residual=max(max_full_residual,transition_result.max_full_residual)
            if cfg.algorithm in ("SHAC","SAPO")
                state_jacobians[:,:,t].=transition_result.A;control_jacobians[:,:,t].=transition_result.B
                contact_state_gradients[:,t].=transition_result.contact_state_gradient
                contact_action_gradients[:,t].=transition_result.contact_action_gradient
                contact_vjp_valids[t]=transition_result.contact_vjp_valid
                gradient_valids[t]=transition_result.active_set_vjp_valid
                gradient_skip_reasons[t]=string(transition_result.vjp_reason)
                active_set_switch_counts[t]=transition_result.active_set_switch_count
                active_set_near_switch_counts[t]=transition_result.active_set_near_switch_count
                gradient_vjp_snapshot_mus[t]=transition_result.gradient_vjp_snapshot_mu
                gradient_vjp_snapshot_convergeds[t]=transition_result.gradient_vjp_snapshot_converged
                gradient_vjp_snapshot_residuals[t]=transition_result.gradient_vjp_snapshot_residual
                gradient_vjp_snapshot_barriers[t]=transition_result.gradient_vjp_snapshot_barrier
                gradient_vjp_same_physical_steps[t]=transition_result.gradient_vjp_same_physical_step
            end
            copyto!(view(next_states,:,t),obs)
            copyto!(view(next_states,29:36,t),action)
            next_observations[:,t].=Float32.((ant_augmented_observation(next_states[:,t];physics_dt=env.mechanism.timestep).-obs_mean)./obs_std)
            terms=ant_training_reward_terms(obs,action;cfg=ecfg,env=env);rewards[t]=terms.total
            components[:,t].=ant_training_component_vector(terms,ecfg)
            DOJO_WORKER_EPISODE_STEPS[][i]+=1;DOJO_WORKER_EPISODE_REWARDS[][i]+=rewards[t]
            DOJO_WORKER_COMPONENTS[][:,i].+=components[:,t]
            terminateds[t]=ant_dflex_terminal(obs)
            truncateds[t]=!terminateds[t] && DOJO_WORKER_EPISODE_STEPS[][i]>=cfg.episode_length
            previous.=action
            if terminateds[t]||truncateds[t]
                push!(completed_rewards,DOJO_WORKER_EPISODE_REWARDS[][i])
                push!(completed_lengths,DOJO_WORKER_EPISODE_STEPS[][i])
                push!(completed_components,copy(DOJO_WORKER_COMPONENTS[][:,i]))
                obs=dojo_random_reset!(env,rng,cfg,ecfg);previous.=0
                DOJO_WORKER_EPISODE_STEPS[][i]=0;DOJO_WORKER_EPISODE_REWARDS[][i]=0
                DOJO_WORKER_COMPONENTS[][:,i].=0
            end
            raw_observations[:,t+1].=dojo_worker_policy_observation(obs,previous,cfg)
        end
    catch err
        if getcfg(cfg,:failure_handling,"abort")=="truncate" && err isa AntSimulationError
            failed=true;failure_reason=string(nameof(typeof(err)));failure_step=t_current
            tvalid=t_current-1
            tvalid>0 && (truncateds[tvalid]=true; arrays[:boundary_transitions][tvalid]=true)
            valids[t_current:end].=false
            if pre!==nothing
                restored=dojo_worker_restore_failed_environment!(i,env,pre)
                pres[i]=merge(restored,
                    (solver_trace=solver_opts.trace===nothing ? Any[] : copy(solver_opts.trace),
                     failure_reason,failure_step=t_current))
            end
            DOJO_WORKER_OBS[][i]=obs
            DOJO_WORKER_PREV_ACTIONS[][i]=previous
        else
            errors[i]=err
            pres[i]=pre===nothing ? nothing : merge(dojo_worker_failure_snapshot(env,pre),
                (solver_trace=solver_opts.trace===nothing ? Any[] : copy(solver_opts.trace),))
            return nothing
        end
    end
    failed || (pres[i]=pre)
    DOJO_WORKER_OBS[][i]=obs
    failure_snapshot=failed ? pres[i] : nothing
    rollout_from_buffer(buffer;max_residual,max_bilinear,max_full_residual,
        failed,failure_reason,failure_step,failure_snapshot)
end

"""Collect local environments in time slices with one batched actor call.

The physics solve remains independent per environment and is still threaded.
The policy, however, is evaluated once for the complete observation matrix at
each physical step.  This avoids 64 small Flux graphs and their temporary
arrays while preserving the per-environment RNG streams and solver state.
"""
function dojo_worker_collect_batched!(actor,cfg,obs_mean,obs_std,horizon,ecfg,errors,pres)
    n=length(DOJO_WORKER_ENVS[])
    buffers=DOJO_WORKER_ROLLOUT_BUFFERS[]
    buffers===nothing && error("rollout buffers are not initialized")
    all(b->b.horizon==horizon,buffers) || error("rollout buffer horizon mismatch")
    for b in buffers
        reset_rollout_buffer!(b)
        b.arrays[:raw_observations][:,1].=0f0
    end
    # These are the persistent worker state arrays.  Mutate each environment's
    # slot in place so a new collection does not clone 64 observations,
    # previous actions, and episode accumulators.
    envs=DOJO_WORKER_ENVS[];rngs=DOJO_WORKER_RNGS[]
    obses=DOJO_WORKER_OBS[];previous=DOJO_WORKER_PREV_ACTIONS[]
    episode_steps=DOJO_WORKER_EPISODE_STEPS[]
    episode_rewards=DOJO_WORKER_EPISODE_REWARDS[]
    episode_components=DOJO_WORKER_COMPONENTS[]
    active=trues(n);failed_flags=falses(n);failure_reasons=fill("",n);failure_steps=zeros(Int,n)
    thread_ids=zeros(Int,n)
    last_pre=Vector{Any}(undef,n);fill!(last_pre,nothing)
    ws=DOJO_WORKER_POLICY_BATCH[]
    ws===nothing && (ws=AntPolicyBatchWorkspace(n);DOJO_WORKER_POLICY_BATCH[]=ws)
    size(ws.observations,2)==n || (ws=AntPolicyBatchWorkspace(n);DOJO_WORKER_POLICY_BATCH[]=ws)
    workspace=ws::AntPolicyBatchWorkspace
    solver_options=DOJO_WORKER_SOLVER_OPTIONS[]
    for opts in solver_options
        opts.warm_start=false
        opts.trace!==nothing && empty!(opts.trace)
        opts.continuation_snapshots!==nothing && empty!(opts.continuation_snapshots)
    end
    for i in 1:n
        arrays=buffers[i].arrays
        arrays[:raw_observations][:,1].=dojo_worker_policy_observation(obses[i],previous[i],cfg)
    end
    audit=ANT_TRANSITION_AUDIT[]
    max_residual=zeros(Float64,n);max_bilinear=zeros(Float64,n);max_full_residual=zeros(Float64,n)
    for t in 1:horizon
        # Build one time-major observation/noise matrix.  Inactive environments
        # stay as zero columns; their policy outputs are ignored.
        for i in 1:n
            if active[i]
                arrays=buffers[i].arrays
                copyto!(view(arrays[:states],:,t),obses[i])
                copyto!(view(arrays[:states],29:36,t),previous[i])
                normalized=Float32.((ant_augmented_observation(view(arrays[:states],:,t);
                    physics_dt=envs[i].mechanism.timestep).-obs_mean)./obs_std)
                copyto!(view(workspace.observations,:,i),normalized)
                copyto!(view(arrays[:observations],:,t),normalized)
                sample=(cfg.algorithm=="SAPO" ? getcfg(cfg,:sapo_sample_actions,true) : cfg.shac_sample_actions)
                sample ? randn!(rngs[i],view(workspace.noises,:,i)) : fill!(view(workspace.noises,:,i),0f0)
                if cfg.algorithm=="SAPO" && getcfg(cfg,:sapo_use_distr_ent,true)
                    randn!(rngs[i],view(workspace.entropy_noises,:,i))
                else
                    copyto!(view(workspace.entropy_noises,:,i),view(workspace.noises,:,i))
                end
                copyto!(view(arrays[:noises],:,t),view(workspace.noises,:,i))
                copyto!(view(arrays[:entropy_noises],:,t),view(workspace.entropy_noises,:,i))
            else
                fill!(view(workspace.observations,:,i),0f0)
                fill!(view(workspace.noises,:,i),0f0)
                fill!(view(workspace.entropy_noises,:,i),0f0)
            end
        end
        actions,raw_actions,logprobs,entropies,means=batch_policy_outputs(actor,
            workspace.observations,workspace.noises;
            action_mode=getcfg(cfg,:action_mode,"dflex"),sapo=actor isa SapoActor,
            entropy_noises=workspace.entropy_noises)
        copyto!(workspace.actions,actions);copyto!(workspace.raw_actions,raw_actions)
        copyto!(workspace.logprobs,logprobs);copyto!(workspace.entropies,entropies)
        copyto!(workspace.means,means)
        function step_one(i)
            active[i] || return
            thread_ids[i]=Threads.threadid()
            arrays=buffers[i].arrays;env=envs[i];opts=solver_options[i]
            raw=copy(view(workspace.raw_actions,:,i));action=Float64.(vec(view(workspace.actions,:,i)))
            normalized=copy(view(workspace.observations,:,i));noise=copy(view(workspace.noises,:,i))
            entropy_noise=copy(view(workspace.entropy_noises,:,i));mu=copy(view(workspace.means,:,i))
            arrays[:raw_actions][:,t].=raw;arrays[:logprobs][t]=workspace.logprobs[i]
            arrays[:entropies][t]=workspace.entropies[i]
            pre=dojo_worker_transition_snapshot(env,obses[i],previous[i],action,raw,normalized,t,
                episode_steps[i];noise,mu,env_index=i)
            last_pre[i]=pre
            selected=audit isa AntEnvironmentAudits ? audit.callbacks[i] : audit
            try
                local transition_result
                task_local_storage(:dojo_ant_audit,selected) do
                    task_local_storage(:dojo_ant_pre,pre) do
                        opts.warm_start=getcfg(cfg,:solver_warm_start,false) && episode_steps[i]>0
                        transition_result=ant_checked_transition!(env,obses[i],action;cfg=ecfg,
                            previous_action=previous[i],gradients=cfg.algorithm in ("SHAC","SAPO"),opts=opts)
                    end
                end
                arrays[:valids][t]=true
                action=transition_result.executed_action
                arrays[:executed_actions][:,t].=action
                arrays[:executed_action_fractions][t]=hasproperty(transition_result,:action_trust_region_fraction) ? transition_result.action_trust_region_fraction : 1.0
                arrays[:partial_action_accepts][t]=hasproperty(transition_result,:action_trust_region_partial) && transition_result.action_trust_region_partial
                arrays[:trust_region_attempt_counts][t]=hasproperty(transition_result,:action_trust_region_records) ? length(transition_result.action_trust_region_records) : 0
                obses[i]=transition_result.state
                arrays[:certificate_ratios][t]=transition_result.max_certificate_ratio
                max_residual[i]=max(max_residual[i],transition_result.max_residual)
                max_bilinear[i]=max(max_bilinear[i],transition_result.max_bilinear)
                max_full_residual[i]=max(max_full_residual[i],transition_result.max_full_residual)
                if cfg.algorithm in ("SHAC","SAPO")
                    arrays[:state_jacobians][:,:,t].=transition_result.A;arrays[:control_jacobians][:,:,t].=transition_result.B
                    arrays[:contact_state_gradients][:,t].=transition_result.contact_state_gradient
                    arrays[:contact_action_gradients][:,t].=transition_result.contact_action_gradient
                    arrays[:contact_vjp_valids][t]=transition_result.contact_vjp_valid
                    arrays[:gradient_valids][t]=transition_result.active_set_vjp_valid
                    arrays[:gradient_skip_reasons][t]=string(transition_result.vjp_reason)
                    arrays[:active_set_switch_counts][t]=transition_result.active_set_switch_count
                    arrays[:active_set_near_switch_counts][t]=transition_result.active_set_near_switch_count
                    arrays[:gradient_vjp_snapshot_mus][t]=transition_result.gradient_vjp_snapshot_mu
                    arrays[:gradient_vjp_snapshot_convergeds][t]=transition_result.gradient_vjp_snapshot_converged
                    arrays[:gradient_vjp_snapshot_residuals][t]=transition_result.gradient_vjp_snapshot_residual
                    arrays[:gradient_vjp_snapshot_barriers][t]=transition_result.gradient_vjp_snapshot_barrier
                    arrays[:gradient_vjp_same_physical_steps][t]=transition_result.gradient_vjp_same_physical_step
                end
                copyto!(view(arrays[:next_states],:,t),obses[i]);copyto!(view(arrays[:next_states],29:36,t),action)
                arrays[:next_observations][:,t].=Float32.((ant_augmented_observation(view(arrays[:next_states],:,t);
                    physics_dt=env.mechanism.timestep).-obs_mean)./obs_std)
                terms=ant_training_reward_terms(obses[i],action;cfg=ecfg,env=env)
                arrays[:rewards][t]=terms.total;arrays[:components][:,t].=ant_training_component_vector(terms,ecfg)
                episode_steps[i]+=1;episode_rewards[i]+=arrays[:rewards][t];episode_components[:,i].+=arrays[:components][:,t]
                arrays[:terminateds][t]=ant_dflex_terminal(obses[i])
                arrays[:truncateds][t]=!arrays[:terminateds][t] && episode_steps[i]>=cfg.episode_length
                previous[i].=action
                if arrays[:terminateds][t]||arrays[:truncateds][t]
                    push!(buffers[i].completed_rewards,episode_rewards[i]);push!(buffers[i].completed_lengths,episode_steps[i]);push!(buffers[i].completed_components,copy(episode_components[:,i]))
                    obses[i]=dojo_random_reset!(env,rngs[i],cfg,ecfg);previous[i].=0
                    episode_steps[i]=0;episode_rewards[i]=0;episode_components[:,i].=0
                end
                arrays[:raw_observations][:,t+1].=dojo_worker_policy_observation(obses[i],previous[i],cfg)
            catch err
                if getcfg(cfg,:failure_handling,"abort")=="truncate" && err isa AntSimulationError
                    failed_flags[i]=true;failure_reasons[i]=string(nameof(typeof(err)));failure_steps[i]=t
                    tvalid=t-1;tvalid>0 && (arrays[:truncateds][tvalid]=true)
                    tvalid>0 && (arrays[:boundary_transitions][tvalid]=true)
                    arrays[:valids][t:end].=false
                    restored=dojo_worker_restore_failed_environment!(i,env,pre)
                    envs[i]=restored.env;last_pre[i]=merge(restored,(solver_trace=opts.trace===nothing ? Any[] : copy(opts.trace),failure_reason=failure_reasons[i],failure_step=t))
                    active[i]=false
                else
                    errors[i]=err;pres[i]=merge(dojo_worker_failure_snapshot(env,pre),(solver_trace=opts.trace===nothing ? Any[] : copy(opts.trace),));active[i]=false
                end
            end
        end
        if getcfg(cfg,:parallel_envs,false)
            Threads.@threads :static for i in 1:n
                step_one(i)
            end
        else
            for i in 1:n;step_one(i);end
        end
    end
    DOJO_WORKER_THREAD_IDS[]=thread_ids
    for i in 1:n
        pres[i]=failed_flags[i] ? last_pre[i] : (pres[i]===nothing ? last_pre[i] : pres[i])
    end
    result=Vector{Any}(undef,n)
    for i in 1:n
        b=buffers[i]
        result[i]=rollout_from_buffer(b;max_residual=max_residual[i],max_bilinear=max_bilinear[i],max_full_residual=max_full_residual[i],
            failed=failed_flags[i],failure_reason=failure_reasons[i],failure_step=failure_steps[i],failure_snapshot=failed_flags[i] ? pres[i] : nothing)
    end
    result
end

function dojo_worker_collect!(actor,cfg,obs_mean,obs_std;horizon=cfg.horizon)
    ecfg=DOJO_WORKER_ECFG[]===nothing ? worker_environment_config(cfg) : DOJO_WORKER_ECFG[]
    n=length(DOJO_WORKER_ENVS[])
    # Fill both vectors so an early serial failure cannot leave an undefined
    # result slot that masks the original solver exception during diagnostics.
    results=Vector{Any}(undef,n);fill!(results,nothing)
    errors=Vector{Any}(undef,n);fill!(errors,nothing)
    pres=Vector{Any}(undef,n);fill!(pres,nothing)
    thread_ids=zeros(Int,n);parallel=getcfg(cfg,:parallel_envs,false)
    parallel && Threads.nthreads()<2 && error("parallel_envs requires JULIA_NUM_THREADS>=2")
    audit=ANT_TRANSITION_AUDIT[]
    parallel && audit!==nothing && !(audit isa AntEnvironmentAudits) &&
        error("parallel collection requires independent AntEnvironmentAudits callbacks")
    if audit isa AntEnvironmentAudits
        length(audit.callbacks)==n || error("one audit callback is required per environment")
        all(i==j || audit.callbacks[i]===nothing || audit.callbacks[i]!==audit.callbacks[j]
            for i in 1:n, j in 1:n) || error("audit callbacks must not share mutable state")
    end
    function collect_one(i)
        thread_ids[i]=Threads.threadid()
        selected=audit isa AntEnvironmentAudits ? audit.callbacks[i] : audit
        task_local_storage(:dojo_ant_audit,selected) do
            task_local_storage(:dojo_ant_pre,nothing) do
                results[i]=dojo_worker_collect_one!(actor,cfg,obs_mean,obs_std,i,horizon,ecfg,errors,pres)
            end
        end
    end
    # Stateful audit callbacks deliberately use the scalar path so diagnostic
    # failure injection observes exactly one callback per environment step.
    # `static` is the conventional CPU mode: each thread owns a fixed set of
    # environment indices and completes the whole horizon before the batch is
    # merged. `batched` retains the synchronized matrix-policy path.
    collection_mode=String(getcfg(cfg,:parallel_collection_mode,"static"))
    collection_mode in ("batched","static") ||
        throw(ArgumentError("parallel_collection_mode must be batched or static"))
    use_batched=collection_mode=="batched" && n>1 && audit===nothing
    if use_batched
        # The batched path synchronizes at each physical step, so actor
        # inference is one matrix call while independent physics remains
        # threaded when requested.  A single environment keeps the simpler
        # scalar path used by failure-injection diagnostics.
        results=dojo_worker_collect_batched!(actor,cfg,obs_mean,obs_std,horizon,ecfg,errors,pres)
    elseif parallel
        # Preserve the fully independent scalar collector for stateful audit
        # callbacks and failure-injection tests.
        Threads.@threads :static for i in 1:n
            collect_one(i)
        end
    else
        for i in 1:n
            collect_one(i)
            errors[i]!==nothing && break
        end
    end
    use_batched || (DOJO_WORKER_THREAD_IDS[]=thread_ids)
    bad=findfirst(!isnothing,errors)
    failed_idx=findfirst(r -> r!==nothing && hasproperty(r,:failed) && r.failed, results)
    DOJO_WORKER_LAST_PRE[]=pres[bad===nothing ? (failed_idx===nothing ? n : failed_idx) : bad]
    dojo_worker_memory_boundary!()
    if bad!==nothing
        throw(errors[bad])
    end
    results
end

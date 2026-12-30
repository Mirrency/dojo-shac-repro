#!/usr/bin/env julia
#=Julia Ant SHAC, matching mineral DFlexAntSHAC training semantics.

SHAC and SAPO use the audited Dojo path. The legacy score-function helper is
retained only for checkpoint/script compatibility and is not used by SAPO.
=#
using Dojo, DojoEnvironments, Distributed, Flux, JLD2, Random, Statistics, TOML, LinearAlgebra
isdefined(@__MODULE__,:AntDFlexCompatConfig) || include(joinpath(@__DIR__,"ant_dflex_compat.jl"))
include(joinpath(@__DIR__,"ant_shac_sapo_worker.jl"))
include(joinpath(@__DIR__,"ant_shac_math.jl"))
include(joinpath(@__DIR__,"ant_policy_checkpoints.jl"))
# Legacy public names remain in this module for JLD2/script compatibility.
include(joinpath(@__DIR__,"experimental","legacy_sapo.jl"))

# W&B is optional. The default release path runs without credentials or
# Python-side setup. Install Wandb separately only when online logging is needed.
const WANDB_AVAILABLE = let
    if get(ENV, "SHAC_ENABLE_WANDB", "0") != "1"
        false
    elseif Base.find_package("Wandb") === nothing
        false
    else
        try
            @eval using Wandb
            true
        catch err
            @warn "Wandb is installed but unavailable; disabling W&B logging" exception=(err, catch_backtrace())
            false
        end
    end
end
const TRAINING_FORMAT_VERSION=4 # reward_mode is part of the checkpoint semantics
const DEFAULT_HORIZON=8
const DEFAULT_SHAC_EPISODE_LENGTH=1000
const DEFAULT_NUM_ENVS=8
const DEFAULT_WORKERS=8
const DEFAULT_SHAC_UPDATES=2000
const DEFAULT_AGENT_STEPS=DEFAULT_SHAC_UPDATES*DEFAULT_NUM_ENVS*DEFAULT_HORIZON
Base.@kwdef struct TrainConfig
    algorithm::String="SHAC"
    agent_steps::Int=algorithm == "SHAC" ? DEFAULT_AGENT_STEPS : 500*DEFAULT_NUM_ENVS*DEFAULT_HORIZON
    horizon::Int=DEFAULT_HORIZON
    episode_length::Int=algorithm == "SHAC" ? DEFAULT_SHAC_EPISODE_LENGTH : 50
    seed::Int=algorithm == "SHAC" ? 1 : 0
    output_dir::String=algorithm == "SHAC" ? "results/ant_shac_seed1_ep1000" : "results/ant_shac_sapo/dojo_SHAC_v2"
    # W&B is disabled by default. Set wandb_mode="online" only after
    # installing the optional Wandb package and configuring credentials.
    wandb_mode::String="disabled"
    wandb_project::String="shac-contact-study"
    wandb_group::String="dojo-ant"
    wandb_name::String=""
    actor_lr::Float64=5e-4
    critic_lr::Float64=5e-4
    sapo_critic_lr::Float64=5e-4
    min_lr::Float64=5e-4
    lr_schedule::String="constant"
    alpha_lr::Float64=5e-3
    gamma::Float64=0.99
    entropy_coef::Float64=0.0
    hidden::Int=64
    num_envs::Int=DEFAULT_NUM_ENVS
    # 0 means keep collection in this Julia process; positive values use
    # Distributed workers. With workers=0, parallel_envs enables Threads.@threads.
    workers::Int=min(DEFAULT_WORKERS,num_envs)
    parallel_envs::Bool=algorithm == "SHAC" && workers == 0 && num_envs > 1
    # `static` assigns fixed environment indices to threads and lets each
    # thread finish its complete horizon, removing the per-step barrier.
    # `batched` remains available as an explicit synchronized comparison mode.
    parallel_collection_mode::String="static"
    shac_lambda::Float64=0.95
    critic_iterations::Int=16
    num_critic_batches::Int=4
    target_critic_alpha::Float64=0.2
    max_grad_norm::Float64=1.0
    sapo_max_grad_norm::Float64=0.5
    checkpoint_interval::Int=50
    resume::Bool=algorithm != "SHAC"
    shac_sample_actions::Bool=true
    sapo_sample_actions::Bool=true
    action_mode::String="dflex"
    action_scale::Float64=5.0
    mass_scale::Float64=1.0
    reward_mode::String="ars_velocity"
    height_reward_weight::Float64=0.0
    height_reward_target::Float64=0.55
    upright_reward_weight::Float64=0.1
    heading_reward_weight::Float64=0.05
    action_reward_weight::Float64=0.005
    # ars_velocity always scores the contact cost. This weight controls its
    # explicit actor derivative (and scales the cost in ars_velocity_balanced).
    contact_reward_weight::Float64=0.0
    balance_bonus_weight::Float64=0.02
    stochastic_init::Bool=false # Fixed environment reset; action sampling remains enabled.
    stochastic_init_profile::String="dflex"
    control_dt::Float64=0.05
    physics_substeps::Int=1
    dampers::Float64=50.0
    springs::Float64=25.0
    actor_output_scale::Float64=0.01
    initial_logstd::Float64=-5.0
    sapo_update_alpha::Bool=true
    solver_max_iter::Int=1000
    # Match the original ARS/Dojo solver acceptance used for the compatibility run.
    # Strict tolerances remain available explicitly for diagnostics and tests.
    solver_rtol::Float64=1e-6
    solver_btol::Float64=1e-4
    # Use Dojo Algorithm 2's explicit continuation schedule by default for
    # training; the historical :legacy schedule remains available explicitly
    # for compatibility diagnostics.
    solver_continuation_schedule::String="paper"
    solver_continuation_kappa_tol::Float64=1e-5
    solver_continuation_tau_min::Float64=0.95
    solver_continuation_tau_max_soc::Float64=0.99
    # Independent relaxed fixed-positive-barrier ablation. Zero is strict
    # production behavior and must remain the default.
    solver_fixed_barrier::Float64=0.0
    solver_fixed_barrier_rtol::Float64=1e-6
    solver_fixed_barrier_btol::Float64=1e-6
    solver_fixed_barrier_stages::Int=1
    solver_fixed_barrier_decay::Float64=0.2
    solver_fixed_barrier_kkt_damping::Float64=0.0
    action_homotopy_stages::Int=1
    action_homotopy_start::Float64=0.1
    action_trust_region_adaptive::Bool=false
    action_trust_region_strict::Bool=false
    action_trust_region_zero_fallback::Bool=false
    action_trust_region_initial::Float64=0.1
    action_trust_region_min::Float64=1e-3
    action_trust_region_growth::Float64=1.5
    action_trust_region_shrink::Float64=0.5
    action_trust_region_max_attempts::Int=20
    action_delta_limit::Float64=Inf
    restoration_btol_factor::Float64=1.0
    # Production Dojo solver baseline: strict certificates, continuation
    # decay tuned by the validated 500 -> 2000 run, and warm starts.  These
    # are trainer-level defaults; the generic Dojo solver remains opt-in for
    # warm starts so unrelated examples keep their historical behavior.
    solver_restoration_mu_decay::Float64=0.3
    solver_restoration_strategy::String="legacy_then_adaptive"
    solver_restoration_max_attempts::Int=5
    solver_freeze_active_set::Bool=false # diagnostic ablation only
    solver_kkt_regularization::Float64=0.0 # diagnostic ablation; zero is production
    solver_kkt_regularization_growth::Float64=10.0
    solver_kkt_regularization_max::Float64=1.0e-3
    active_set_gradient_policy::String="skip" # strict, branch_or_skip, skip
    active_set_branch_mode::String="average" # average, minus, plus
    active_set_branch_epsilon::Float64=0.05
    active_set_branch_consistency_tol::Float64=0.05
    # SHAC pathwise VJP source. `auto` keeps the legacy production path strict
    # and selects the paper's positive-κ snapshot VJP only when the paper
    # continuation schedule is explicitly requested.
    gradient_vjp_source::String="auto"
    gradient_vjp_mu::Float64=0.0
    gradient_snapshot_refine::Bool=true
    gradient_snapshot_tolerance::Float64=1e-11
    gradient_snapshot_max_iter::Int=50
    solver_continuation_snapshot_limit::Int=32
    compatibility_adapter::String="ant_dflex_v2"
    stop_after_updates::Int=algorithm == "SHAC" ? DEFAULT_SHAC_UPDATES : 500
    # Keep valid rollout prefixes when one environment's forward solve fails;
    # other environments continue collecting and the failed suffix is masked.
    failure_handling::String="truncate" # abort or truncate
    failure_batch_threshold::Float64=algorithm == "SHAC" ? 0.99 : 0.25
    # SHAC retries skipped batches without a limit. Retain the field for
    # checkpoint compatibility and the optional SAPO diagnostic limit.
    failure_max_consecutive_skips::Int=0
    # A failed physical step marks the preceding valid transition as a
    # boundary sample.  Boundary samples remain available to the critic by
    # default, while actor/VJP updates mask them out.
    boundary_transition_policy::String="mask_actor" # none, mask_actor, mask_all
    # Zero disables the cap.  The new default equals the default horizon, so
    # each environment contributes at most one horizon of valid transitions.
    max_valid_transitions_per_env::Int=DEFAULT_HORIZON
    # Inert checkpoint-layout compatibility. Enabling fallback is rejected.
    gradient_fallback::Bool=false
    fallback_factor::Float64=2.0
    solver_warm_start::Bool=true
    # Full per-Newton traces are diagnostic-only. Production training keeps
    # them off so a repeated failed batch cannot fill the filesystem.
    solver_trace::Bool=false
    write_failure_diagnostics::Bool=false
    sapo_target_entropy_scalar::Float64=0.5
    sapo_init_alpha::Float64=1.0
    sapo_entropy_in_return::Bool=true
    sapo_entropy_in_targets::Bool=true
    sapo_alpha_lr::Float64=0.005
    sapo_weight_decay::Float64=0.0001
    sapo_double_critic::Bool=true
    sapo_offset_by_target_entropy::Bool=true
    sapo_scale_by_target_entropy::Bool=true
    sapo_unscale_entropy_alpha::Bool=true
    sapo_use_distr_ent::Bool=true
end
function validate_config(cfg)
    cfg.stochastic_init_profile in ("dflex","evaluation_range") || error("unknown stochastic_init_profile")
    cfg.stochastic_init || cfg.stochastic_init_profile=="dflex" || error("evaluation_range requires stochastic_init")
    cfg.action_mode in ("dflex","direct_torque") || error("action_mode must be dflex or direct_torque")
    cfg.wandb_mode in ("online", "offline", "disabled") || error("wandb_mode must be online, offline, or disabled")
    cfg.reward_mode in ("ars_velocity","ars_velocity_height","ars_velocity_balanced","dflex") || error("unknown reward_mode")
    cfg.algorithm in ("SHAC","SAPO") || error("algorithm must be SHAC or SAPO")
    all(>(0),(cfg.horizon,cfg.num_envs,cfg.episode_length,cfg.physics_substeps,
        cfg.agent_steps,cfg.critic_iterations,cfg.num_critic_batches,cfg.checkpoint_interval,cfg.solver_max_iter)) || error("counts must be positive")
    cfg.workers>=0 && cfg.workers<=cfg.num_envs || error("workers must be in [0,num_envs]")
    !cfg.parallel_envs || cfg.workers==0 || error("parallel_envs is only for the single-process mode (workers=0)")
    !cfg.parallel_envs || Threads.nthreads()>1 || error("parallel_envs requires JULIA_NUM_THREADS>=2")
    cfg.parallel_collection_mode in ("batched", "static") ||
        error("parallel_collection_mode must be batched or static")
    cfg.agent_steps%(cfg.num_envs*cfg.horizon)==0 || error("agent_steps must be an exact multiple of num_envs*horizon")
    0<=cfg.shac_lambda<=1 && 0<=cfg.gamma<=1 && 0<=cfg.target_critic_alpha<=1 || error("invalid discount/lambda/alpha")
    cfg.control_dt>0 && cfg.max_grad_norm>0 || error("invalid timestep/clip norm")
    cfg.action_scale>0 && cfg.mass_scale>0 && cfg.dampers>=0 && cfg.springs>=0 || error("invalid action/physical scale")
    isfinite(cfg.height_reward_weight) && cfg.height_reward_weight>=0 || error("height_reward_weight must be finite and nonnegative")
    isfinite(cfg.height_reward_target) && cfg.height_reward_target>0.27 || error("height_reward_target must exceed termination height")
    all(x->isfinite(x) && x>=0,(cfg.upright_reward_weight,cfg.heading_reward_weight,cfg.action_reward_weight,cfg.contact_reward_weight,cfg.balance_bonus_weight)) || error("invalid balanced reward weights")
    cfg.actor_output_scale>0 || error("actor_output_scale must be positive")
    cfg.initial_logstd<=2 || error("initial_logstd must be <= 2")
    cfg.solver_rtol>0 && cfg.solver_btol>0 || error("solver tolerances must be positive")
    cfg.solver_continuation_schedule in ("legacy", "paper") ||
        error("solver_continuation_schedule must be legacy or paper")
    cfg.solver_continuation_kappa_tol>0 && isfinite(cfg.solver_continuation_kappa_tol) ||
        error("solver_continuation_kappa_tol must be finite and positive")
    0<cfg.solver_continuation_tau_min<=1 && isfinite(cfg.solver_continuation_tau_min) ||
        error("solver_continuation_tau_min must be in (0,1]")
    0<cfg.solver_continuation_tau_max_soc<=1 && isfinite(cfg.solver_continuation_tau_max_soc) ||
        error("solver_continuation_tau_max_soc must be in (0,1]")
    cfg.solver_continuation_tau_max_soc>=cfg.solver_continuation_tau_min ||
        error("solver_continuation_tau_max_soc must be >= solver_continuation_tau_min")
    cfg.solver_fixed_barrier>=0 && isfinite(cfg.solver_fixed_barrier) || error("solver_fixed_barrier must be finite and nonnegative")
    cfg.solver_fixed_barrier_rtol>0 && isfinite(cfg.solver_fixed_barrier_rtol) || error("solver_fixed_barrier_rtol must be finite and positive")
    cfg.solver_fixed_barrier_btol>0 && isfinite(cfg.solver_fixed_barrier_btol) || error("solver_fixed_barrier_btol must be finite and positive")
    cfg.solver_fixed_barrier_stages>0 || error("solver_fixed_barrier_stages must be positive")
    0<cfg.solver_fixed_barrier_decay<1 && isfinite(cfg.solver_fixed_barrier_decay) || error("solver_fixed_barrier_decay must be in (0,1)")
    cfg.solver_fixed_barrier_kkt_damping>=0 && isfinite(cfg.solver_fixed_barrier_kkt_damping) || error("invalid solver_fixed_barrier_kkt_damping")
    cfg.action_homotopy_stages>0 || error("action_homotopy_stages must be positive")
    0<cfg.action_homotopy_start<=1 && isfinite(cfg.action_homotopy_start) || error("action_homotopy_start must be in (0,1]")
    cfg.solver_fixed_barrier>0 || cfg.action_homotopy_stages==1 || error("action homotopy requires fixed barrier mode")
    !cfg.action_trust_region_adaptive || cfg.solver_fixed_barrier>0 || cfg.action_trust_region_strict || error("adaptive action trust-region requires fixed barrier mode unless strict mode is enabled")
    0<cfg.action_trust_region_initial<=1 && isfinite(cfg.action_trust_region_initial) || error("invalid action_trust_region_initial")
    0<cfg.action_trust_region_min<=cfg.action_trust_region_initial && isfinite(cfg.action_trust_region_min) || error("invalid action_trust_region_min")
    cfg.action_trust_region_growth>1 && isfinite(cfg.action_trust_region_growth) || error("invalid action_trust_region_growth")
    0<cfg.action_trust_region_shrink<1 && isfinite(cfg.action_trust_region_shrink) || error("invalid action_trust_region_shrink")
    cfg.action_trust_region_max_attempts>0 || error("invalid action_trust_region_max_attempts")
    (isinf(cfg.action_delta_limit) && cfg.action_delta_limit>0) || (isfinite(cfg.action_delta_limit) && cfg.action_delta_limit>0) || error("invalid action_delta_limit")
    cfg.restoration_btol_factor>=1 && isfinite(cfg.restoration_btol_factor) || error("restoration_btol_factor must be finite and >= 1")
    0.05<=cfg.solver_restoration_mu_decay<=0.95 && isfinite(cfg.solver_restoration_mu_decay) || error("solver_restoration_mu_decay must be in [0.05,0.95]")
    cfg.solver_restoration_strategy in ("legacy","adaptive","legacy_then_adaptive") || error("unsupported solver_restoration_strategy")
    cfg.solver_restoration_max_attempts>=0 || error("negative restoration budget")
    cfg.solver_kkt_regularization>=0 && isfinite(cfg.solver_kkt_regularization) || error("invalid solver_kkt_regularization")
    cfg.solver_kkt_regularization_growth>=1 && isfinite(cfg.solver_kkt_regularization_growth) || error("invalid solver_kkt_regularization_growth")
    cfg.solver_kkt_regularization_max>=0 && isfinite(cfg.solver_kkt_regularization_max) || error("invalid solver_kkt_regularization_max")
    cfg.active_set_gradient_policy in ("strict","branch_or_skip","skip") || error("unsupported active_set_gradient_policy")
    cfg.active_set_branch_mode in ("average","minus","plus") || error("unsupported active_set_branch_mode")
    cfg.active_set_branch_epsilon>0 && isfinite(cfg.active_set_branch_epsilon) || error("invalid active_set_branch_epsilon")
    cfg.active_set_branch_consistency_tol>=0 && isfinite(cfg.active_set_branch_consistency_tol) || error("invalid active_set_branch_consistency_tol")
    cfg.gradient_vjp_source in ("auto","strict","relaxed","independent_relaxed") ||
        error("gradient_vjp_source must be auto, strict, relaxed, or independent_relaxed")
    isfinite(cfg.gradient_vjp_mu) && cfg.gradient_vjp_mu>=0 || error("gradient_vjp_mu must be finite and nonnegative")
    cfg.gradient_vjp_source in ("auto","strict") || cfg.gradient_vjp_mu>0 || error("relaxed VJP modes require gradient_vjp_mu>0")
    cfg.solver_continuation_snapshot_limit>0 || error("solver_continuation_snapshot_limit must be positive")
    isfinite(cfg.gradient_snapshot_tolerance) && cfg.gradient_snapshot_tolerance>0 || error("positive snapshot tolerance required")
    cfg.gradient_snapshot_max_iter>0 || error("positive snapshot refinement budget required")
    !cfg.gradient_fallback || error("gradient_fallback has been removed; only strict physical steps are supported")
    cfg.actor_lr>0 && cfg.critic_lr>0 && cfg.sapo_critic_lr>0 && 0<=cfg.min_lr<=min(cfg.actor_lr,cfg.critic_lr,cfg.sapo_critic_lr) || error("invalid learning rates")
    cfg.sapo_max_grad_norm>0 || error("invalid SAPO gradient norm")
    cfg.lr_schedule in ("linear","constant") || error("lr_schedule must be linear or constant")
    cfg.hidden==64 || error("fixed reference network requires hidden=64")
    cfg.stop_after_updates>=0 || error("stop_after_updates must be nonnegative")
    cfg.failure_handling in ("abort","truncate") || error("failure_handling must be abort or truncate")
    0<=cfg.failure_batch_threshold<1 && isfinite(cfg.failure_batch_threshold) || error("failure_batch_threshold must be in [0,1)")
    cfg.algorithm == "SHAC" && cfg.failure_max_consecutive_skips != 0 &&
        error("SHAC retries skipped batches without a limit; set failure_max_consecutive_skips=0")
    cfg.failure_max_consecutive_skips>=0 || error("failure_max_consecutive_skips must be nonnegative")
    cfg.boundary_transition_policy in ("none","mask_actor","mask_all") ||
        error("boundary_transition_policy must be none, mask_actor, or mask_all")
    cfg.max_valid_transitions_per_env>=0 ||
        error("max_valid_transitions_per_env must be nonnegative")
    cfg.compatibility_adapter in ("ant_dflex_v2", "ant_dflex9_dojo") || error("unsupported adapter")
    cfg.sapo_target_entropy_scalar>0 && cfg.sapo_init_alpha>0 && cfg.sapo_alpha_lr>0 && cfg.sapo_weight_decay>=0 || error("invalid SAPO entropy/weight-decay configuration")
    cfg
end
function parse_args(args)
    iseven(length(args)) || error("arguments require --key value pairs")
    values=Dict{Symbol,Any}()
    defaults=TrainConfig()
    for i in 1:2:length(args)
        startswith(args[i],"--") || error("expected --key")
        key=Symbol(replace(args[i][3:end],'-'=>'_'))
        key in fieldnames(TrainConfig) || error("unknown option: $(args[i])")
        typ=typeof(getfield(defaults,key));v=args[i+1]
        values[key]=typ==String ? v : typ==Bool ? parse(Bool,lowercase(v)) : parse(typ,v)
    end
    haskey(values,:algorithm) && (values[:algorithm]=uppercase(values[:algorithm]))
    get(values,:parallel_envs,false) && get!(values,:workers,0)
    validate_config(TrainConfig(;values...))
end
config_payload(cfg)=(;(key=>getproperty(cfg,key) for key in propertynames(cfg))...)
split_counts(total,groups)=[div(total,groups)+(i<=rem(total,groups)) for i in 1:groups]
function setup_workers!(cfg)
    # Do not let BLAS create a thread team inside each environment task.  The
    # solver is already parallelized at the environment level; nested BLAS
    # teams otherwise multiply CPU usage and allocator pressure.
    LinearAlgebra.BLAS.set_num_threads(cfg.parallel_envs ? 1 :
        max(1,parse(Int,get(ENV,"DOJO_BLAS_THREADS","1"))))
    if cfg.workers==0
        dojo_worker_init!(cfg.num_envs,config_payload(cfg),0)
        return Int[],[cfg.num_envs]
    end
    # Child workers own their environment subset; pin their Julia/BLAS teams
    # unless the caller explicitly requests another budget.
    child_threads=get(ENV,"DOJO_WORKER_THREADS","1")
    # `addprocs` treats the exeflags string as one Julia option; keep the
    # project flag separate and pass the thread budget through the environment
    # so it is not accidentally absorbed into the project path.
    pids=addprocs(cfg.workers;exeflags="--project=$(Base.active_project())",
        env=["JULIA_NUM_THREADS"=>child_threads,
             "OPENBLAS_NUM_THREADS"=>get(ENV,"DOJO_BLAS_THREADS","1"),
             "MKL_NUM_THREADS"=>get(ENV,"DOJO_BLAS_THREADS","1")])
    try
        file=joinpath(@__DIR__,"ant_shac_sapo_worker.jl")
        offset=0;counts=split_counts(cfg.num_envs,cfg.workers)
        for (pid,n) in zip(pids,counts)
            Distributed.remotecall_eval(Main,pid,:(begin using Dojo,DojoEnvironments,Random,Flux;include($file) end))
            remotecall_fetch(dojo_worker_init!,pid,n,config_payload(cfg),offset);offset+=n
        end
        pids,counts
    catch
        rmprocs(pids);rethrow()
    end
end
function collect_batch!(pids,counts,actor,cfg,mu,std;horizon=cfg.horizon)
    payload=config_payload(cfg)
    isempty(pids) && return dojo_worker_collect!(actor,payload,mu,std;horizon)
    futures=[remotecall(dojo_worker_collect!,p,actor,payload,mu,std;horizon) for p in pids]
    # Keep the rollout objects themselves and concatenate only their small
    # vector container.  `reduce(vcat, ...)` creates an additional temporary
    # vector on every update, which is noticeable with many worker groups.
    result=Vector{Any}();sizehint!(result,cfg.num_envs)
    for f in futures
        append!(result,fetch(f))
    end
    result
end
mutable struct RolloutMergeCache
    horizon::Int
    num_envs::Int
    arrays::Dict{Symbol,Any}
    completed_rewards::Vector{Float64}
    completed_lengths::Vector{Int}
    completed_components::Vector{Vector{Float64}}
    failure_reasons::Vector{String}
    failure_steps::Vector{Int}
end

const MERGE_2D_KEYS=(:observations,:next_observations,:states,:next_states,
    :raw_actions,:executed_actions,:noises,:components,:entropy_noises,
    :contact_state_gradients,:contact_action_gradients)
const MERGE_1D_KEYS=(:executed_action_fractions,:partial_action_accepts,
    :trust_region_attempt_counts,:valids,:terminateds,:truncateds,
    :boundary_transitions,
    :certificate_ratios,:active_set_switch_counts,:active_set_near_switch_counts,
    :gradient_vjp_snapshot_mus,:gradient_vjp_snapshot_convergeds,
    :gradient_vjp_snapshot_residuals,:gradient_vjp_snapshot_barriers,
    :gradient_vjp_same_physical_steps,:contact_vjp_valids,:gradient_valids,
    :gradient_skip_reasons,:logprobs,:entropies,:rewards)
const MERGE_3D_KEYS=(:state_jacobians,:control_jacobians)

function make_merge_cache(rollouts)
    r=first(rollouts);h=size(r.observations,2);n=length(rollouts);arrays=Dict{Symbol,Any}()
    for key in MERGE_2D_KEYS
        src=hasproperty(r,key) ? getproperty(r,key) : nothing
        arrays[key]=src===nothing ? nothing : zeros(eltype(src),size(src,1),size(src,2)*n)
    end
    src=hasproperty(r,:raw_observations) ? r.raw_observations : nothing
    arrays[:raw_observations]=src===nothing ? nothing : zeros(eltype(src),size(src,1),size(src,2)*n)
    for key in MERGE_1D_KEYS
        src=hasproperty(r,key) ? getproperty(r,key) : nothing
        if key==:gradient_skip_reasons
            arrays[key]=fill("",h*n)
        elseif key in (:certificate_ratios,:gradient_vjp_snapshot_mus,:gradient_vjp_snapshot_residuals,
                       :gradient_vjp_snapshot_barriers)
            arrays[key]=fill(NaN,h*n)
        elseif key==:executed_action_fractions
            arrays[key]=ones(Float64,h*n)
        elseif key in (:contact_vjp_valids,:gradient_valids)
            arrays[key]=trues(h*n)
        elseif key==:boundary_transitions
            arrays[key]=falses(h*n)
        else
            arrays[key]=src===nothing ? zeros(Float64,h*n) : zeros(eltype(src),h*n)
        end
    end
    for key in MERGE_3D_KEYS
        src=hasproperty(r,key) ? getproperty(r,key) : nothing
        arrays[key]=src===nothing ? nothing : zeros(eltype(src),size(src,1),size(src,2),size(src,3)*n)
    end
    RolloutMergeCache(h,n,arrays,Float64[],Int[],Vector{Float64}[],fill("",n),zeros(Int,n))
end

function merge_rollouts_cached(rollouts,gamma,cache;
        max_valid_transitions_per_env=0)
    h=size(first(rollouts).observations,2);n=length(rollouts)
    cache===nothing || (cache.horizon==h && cache.num_envs==n) || (cache=nothing)
    cache===nothing && (cache=make_merge_cache(rollouts))
    empty!(cache.completed_rewards);empty!(cache.completed_lengths);empty!(cache.completed_components)
    for (i,r) in enumerate(rollouts)
        base=(i-1)*h;rawbase=(i-1)*(h+1)
        for key in MERGE_2D_KEYS
            dest=cache.arrays[key];dest===nothing && continue
            src=getproperty(r,key);copyto!(view(dest,:,base+1:base+h),src)
        end
        dest=cache.arrays[:raw_observations]
        dest!==nothing && copyto!(view(dest,:,rawbase+1:rawbase+h+1),r.raw_observations)
        for key in MERGE_1D_KEYS
            dest=cache.arrays[key]
            src=hasproperty(r,key) ? getproperty(r,key) : nothing
            if src===nothing
                key==:gradient_skip_reasons ? fill!(view(dest,base+1:base+h),"") : nothing
            else
                copyto!(view(dest,base+1:base+h),src)
            end
        end
        for key in MERGE_3D_KEYS
            dest=cache.arrays[key];dest===nothing && continue
            src=getproperty(r,key);copyto!(view(dest,:,:,base+1:base+h),src)
        end
        cache.failure_reasons[i]=hasproperty(r,:failure_reason) ? r.failure_reason : ""
        cache.failure_steps[i]=hasproperty(r,:failure_step) ? r.failure_step : 0
        append!(cache.completed_rewards,r.completed_rewards)
        append!(cache.completed_lengths,r.completed_lengths)
        append!(cache.completed_components,r.completed_components)
    end
    cap=Int(max_valid_transitions_per_env)
    cap>=0 || throw(ArgumentError("max_valid_transitions_per_env must be nonnegative"))
    capped_transition_count=cap_valid_transitions_per_env!(cache.arrays[:valids],h,n,cap;
        boundary_transitions=cache.arrays[:boundary_transitions])
    (;observations=cache.arrays[:observations],next_observations=cache.arrays[:next_observations],
      raw_observations=cache.arrays[:raw_observations],states=cache.arrays[:states],next_states=cache.arrays[:next_states],
      raw_actions=cache.arrays[:raw_actions],executed_actions=cache.arrays[:executed_actions],
      executed_action_fractions=cache.arrays[:executed_action_fractions],partial_action_accepts=cache.arrays[:partial_action_accepts],
      trust_region_attempt_counts=cache.arrays[:trust_region_attempt_counts],valids=cache.arrays[:valids],
      boundary_transitions=cache.arrays[:boundary_transitions],
      noises=cache.arrays[:noises],rewards=cache.arrays[:rewards],components=cache.arrays[:components],
      entropy_noises=cache.arrays[:entropy_noises],terminateds=cache.arrays[:terminateds],truncateds=cache.arrays[:truncateds],
      certificate_ratios=cache.arrays[:certificate_ratios],active_set_switch_counts=cache.arrays[:active_set_switch_counts],
      active_set_near_switch_counts=cache.arrays[:active_set_near_switch_counts],
      gradient_vjp_snapshot_mus=cache.arrays[:gradient_vjp_snapshot_mus],gradient_vjp_snapshot_convergeds=cache.arrays[:gradient_vjp_snapshot_convergeds],
      gradient_vjp_snapshot_residuals=cache.arrays[:gradient_vjp_snapshot_residuals],gradient_vjp_snapshot_barriers=cache.arrays[:gradient_vjp_snapshot_barriers],
      gradient_vjp_same_physical_steps=cache.arrays[:gradient_vjp_same_physical_steps],
      state_jacobians=cache.arrays[:state_jacobians],control_jacobians=cache.arrays[:control_jacobians],
      contact_state_gradients=cache.arrays[:contact_state_gradients],contact_action_gradients=cache.arrays[:contact_action_gradients],
      contact_vjp_valids=cache.arrays[:contact_vjp_valids],gradient_valids=cache.arrays[:gradient_valids],
      gradient_skip_reasons=cache.arrays[:gradient_skip_reasons],logprobs=cache.arrays[:logprobs],entropies=cache.arrays[:entropies],
      completed_rewards=cache.completed_rewards,completed_lengths=cache.completed_lengths,completed_components=cache.completed_components,
      horizon=h,num_envs=n,max_residual=maximum(r.max_residual for r in rollouts),max_bilinear=maximum(r.max_bilinear for r in rollouts),
      max_full_residual=maximum(r.max_full_residual for r in rollouts),failed_envs=count(r -> hasproperty(r,:failed) && r.failed,rollouts),
      failure_reasons=cache.failure_reasons,failure_steps=cache.failure_steps,
      valid_step_count=count(identity,cache.arrays[:valids]),
      boundary_transition_count=count(identity,cache.arrays[:boundary_transitions]),
      capped_transition_count),cache
end

function merge_rollouts(rollouts,gamma)
    rollout,_=merge_rollouts_cached(rollouts,gamma,nothing);rollout
end
function critic_next_state_gradients(critic,next_states,mu,std;physics_dt=1/960)
    obs=Float32.((hcat((ant_augmented_observation(y;physics_dt) for y in eachcol(next_states))...).-mu)./std)
    grad=Flux.gradient(x->sum(critic(x)),obs)[1]
    result=zeros(Float64,36,size(next_states,2))
    for t in axes(next_states,2)
        H=ant_observation_jacobian(next_states[:,t];physics_dt)./reshape(std,:,1)
        result[:,t].=H'*grad[:,t]
    end
    result
end
function shac_actor_gradients(actor,target,rollout,cfg,mu,std)
    ecfg=worker_environment_config(cfg)
    n=length(rollout.rewards)
    boundary_policy=getcfg(cfg,:boundary_transition_policy,"none")
    valid=gradient_valid_mask(rollout,n;boundary_policy);valid_count=count(valid)
    # A rejected transition is cut out of the actor path.  Its contact VJP
    # need not be valid, but every transition that remains in the path must
    # carry a valid contact derivative.
    ecfg.contact_reward_weight == 0 || all((.!valid) .| Bool.(rollout.contact_vjp_valids)) ||
        throw(ArgumentError("contact-cost VJP is invalid on an active-set or clamp boundary"))
    A=zeros(36,36,n);B=zeros(36,8,n);P=zeros(8,36,n);rnext=zeros(36,n)
    rcurrent=zeros(36,n);raction=zeros(8,n)
    for t in 1:n
        valid[t] || continue
        A[1:28,1:28,t].=rollout.state_jacobians[:,:,t]
        B[1:28,:,t].=rollout.control_jacobians[:,:,t];B[29:36,:,t].=Matrix{Float64}(I,8,8)
        noise=reshape(rollout.noises[:,t],:,1)
        o=rollout.observations[:,t]
        J=Flux.jacobian(x->vec(reparameterized_action(actor,reshape(x,:,1),noise;action_mode=cfg.action_mode)),o)[1]
        H=ant_observation_jacobian(rollout.states[:,t];physics_dt=cfg.control_dt/cfg.physics_substeps)./reshape(std,:,1)
        P[:,:,t].=J*H
        partials=ant_training_reward_partials(rollout.next_states[1:28,t],rollout.next_states[29:36,t];
            cfg=ecfg,contact_gradient_external=true)
        rnext[1:28,t].=partials.state
        if ecfg.contact_reward_weight != 0
            rcurrent[1:28,t].=-ecfg.contact_reward_weight.*rollout.contact_state_gradients[:,t]
            raction[:,t].=-ecfg.contact_reward_weight.*rollout.contact_action_gradients[:,t]
        end
    end
    bootstrap=critic_next_state_gradients(target,rollout.next_states,mu,std;physics_dt=cfg.control_dt/cfg.physics_substeps)
    action_gradients=closed_loop_action_gradients(A,B,rnext,P,bootstrap,rollout.terminateds,
        rollout.truncateds,cfg.gamma,rollout.horizon,rollout.num_envs;
        r_current=rcurrent,r_action=raction,valid=valid)
    if cfg.reward_mode in ("ars_velocity","ars_velocity_height","ars_velocity_balanced")
        direct=zeros(8,n)
        for t in 1:n
            direct[:,t].=ant_training_reward_partials(
                rollout.next_states[1:28,t],rollout.next_states[29:36,t];
                cfg=ecfg,contact_gradient_external=(ecfg.contact_reward_weight != 0)).action
        end
        add_discounted_direct_action_gradients!(action_gradients,direct,rollout.terminateds,
            rollout.truncateds,cfg.gamma,rollout.horizon,rollout.num_envs)
    end
    # Direct reward derivatives must obey the same active-set gate as the
    # implicit dynamics derivative.  Invalid transitions are never allowed to
    # re-enter through a separately shaped action term.
    any(!,valid) && (action_gradients[:,.!valid].=0)
    params=Flux.params(actor)
    grads=Flux.gradient(params) do
        action=reparameterized_action(actor,rollout.observations,rollout.noises;action_mode=cfg.action_mode)
        -sum(action.*action_gradients)/max(valid_count,1)
    end
    grads,action_gradients
end

"""Pathwise SAPO actor derivative through the same Dojo A/B VJP as SHAC.

The entropy term uses the independent reparameterized sample saved by the
worker, matching Mineral's empirical `SquashedNormal.entropy()` contract.
"""
function sapo_pathwise_actor_gradients(actor,critic,target,rollout,cfg,mu,std,alpha)
    ecfg=worker_environment_config(cfg)
    n=length(rollout.rewards)
    boundary_policy=getcfg(cfg,:boundary_transition_policy,"none")
    valid=gradient_valid_mask(rollout,n;boundary_policy);valid_count=count(valid)
    ecfg.contact_reward_weight == 0 || all((.!valid) .| Bool.(rollout.contact_vjp_valids)) ||
        throw(ArgumentError("contact-cost VJP is invalid on an active-set or clamp boundary"))
    A=zeros(36,36,n);B=zeros(36,8,n);P=zeros(8,36,n);rnext=zeros(36,n)
    rcurrent=zeros(36,n);raction=zeros(8,n)
    for t in 1:n
        valid[t] || continue
        A[1:28,1:28,t].=rollout.state_jacobians[:,:,t]
        B[1:28,:,t].=rollout.control_jacobians[:,:,t];B[29:36,:,t].=Matrix{Float64}(I,8,8)
        noise=reshape(rollout.noises[:,t],:,1);o=rollout.observations[:,t]
        J=Flux.jacobian(x->vec(reparameterized_action(actor,reshape(x,:,1),noise;action_mode=cfg.action_mode)),o)[1]
        H=ant_observation_jacobian(rollout.states[:,t];physics_dt=cfg.control_dt/cfg.physics_substeps)./reshape(std,:,1)
        P[:,:,t].=J*H
        ecfg=worker_environment_config(cfg)
        partials=ant_training_reward_partials(rollout.next_states[1:28,t],rollout.next_states[29:36,t];
            cfg=ecfg,contact_gradient_external=true)
        rnext[1:28,t].=partials.state
        if ecfg.contact_reward_weight != 0
            rcurrent[1:28,t].=-ecfg.contact_reward_weight.*rollout.contact_state_gradients[:,t]
            raction[:,t].=-ecfg.contact_reward_weight.*rollout.contact_action_gradients[:,t]
        end
    end
    bootstrap=critic_next_state_gradients(target,rollout.next_states,mu,std;physics_dt=cfg.control_dt/cfg.physics_substeps)
    action_gradients=closed_loop_action_gradients(A,B,rnext,P,bootstrap,rollout.terminateds,
        rollout.truncateds,cfg.gamma,rollout.horizon,rollout.num_envs;
        r_current=rcurrent,r_action=raction,valid=valid)
    if cfg.reward_mode in ("ars_velocity","ars_velocity_height","ars_velocity_balanced")
        direct=zeros(8,n)
        for t in 1:n
            direct[:,t].=ant_training_reward_partials(rollout.next_states[1:28,t],rollout.next_states[29:36,t];
                cfg=worker_environment_config(cfg),
                contact_gradient_external=(worker_environment_config(cfg).contact_reward_weight != 0)).action
        end
        add_discounted_direct_action_gradients!(action_gradients,direct,rollout.terminateds,
            rollout.truncateds,cfg.gamma,rollout.horizon,rollout.num_envs)
    end
    any(!,valid) && (action_gradients[:,.!valid].=0)
    discounts=sapo_discount_weights(rollout.terminateds,rollout.truncateds,cfg.gamma,rollout.horizon,rollout.num_envs;
        valid=valid)
    params=Flux.params(actor)
    grads=Flux.gradient(params) do
        action=reparameterized_action(actor,rollout.observations,rollout.noises;action_mode=cfg.action_mode)
        loss=-sum(action.*action_gradients)/max(valid_count,1)
        if cfg.sapo_entropy_in_return
            loss += sapo_entropy_pathwise_loss(actor,rollout.observations,rollout.noises,
                rollout.entropy_noises,discounts,cfg,alpha;valid)
        end
        loss
    end
    grads,action_gradients
end
function update!(actor,critic,target,rollout,actor_opt,critic_opt,cfg,log_alpha,obs_std;obs_mean=zeros(Float32,37),rng=Random.default_rng())
    !cfg.gradient_fallback || error("gradient_fallback has been removed")
    obs=rollout.observations
    all(isfinite,obs) && all(isfinite,rollout.next_observations) && all(isfinite,rollout.rewards) || throw(DomainError("nonfinite rollout"))
    next_values=Float64.(vec(target(rollout.next_observations)))
    maximum(abs,next_values)<=1e6 || throw(DomainError("target value exceeds reference safety limit"))
    boundary_policy=getcfg(cfg,:boundary_transition_policy,"none")
    valid_transitions=training_valid_mask(rollout,length(rollout.rewards);boundary_policy)
    returns=td_lambda_returns(rollout.rewards,next_values,rollout.terminateds,rollout.truncateds,
        cfg.gamma,cfg.shac_lambda,rollout.horizon,rollout.num_envs;valid=valid_transitions)
    actor_loss=segmented_actor_loss(rollout.rewards,next_values,rollout.terminateds,rollout.truncateds,
        cfg.gamma,rollout.horizon,rollout.num_envs;valid=valid_transitions)
    actor_params=Flux.params(actor)
    valid_count=gradient_valid_count(rollout,length(rollout.rewards);boundary_policy)
    skipped_count=gradient_skipped_count(rollout,length(rollout.rewards);boundary_policy)
    actor_update_skipped=valid_count==0
    actor_norm=0.;action_max=0.
    if !actor_update_skipped
        actor_grads,action_max=ant_actor_gradient_dispatch(actor,critic,target,rollout,cfg,
            log_alpha,obs_mean,obs_std,next_values)
        actor_norm=clip_gradient_norm!(actor_grads,actor_params,cfg.max_grad_norm)
        Flux.Optimise.update!(actor_opt,actor_params,actor_grads)
        all(p->all(isfinite,p),actor_params) || throw(DomainError("nonfinite actor parameters"))
    end
    critic_params=Flux.params(critic);n=size(obs,2);valid_ids=findall(valid_transitions)
    bs=max(1,div(max(length(valid_ids),1),cfg.num_critic_batches))
    critic_loss=0.;critic_norm=0.;batches=0
    target_returns=Float32.(returns)
    # Mineral CriticDataset uses time-major flattening and shuffle=false.
    order=valid_ids
    for _ in 1:cfg.critic_iterations
        for first in (isempty(order) ? Int[] : (1:bs:length(order)))
            ids=order[first:min(first+bs-1,length(order))]
            loss=mean((vec(critic(obs[:,ids])).-target_returns[ids]).^2)
            isfinite(loss) || throw(DomainError("nonfinite critic loss"))
            grads=Flux.gradient(critic_params) do
                mean((vec(critic(obs[:,ids])).-target_returns[ids]).^2)
            end
            norm=clip_gradient_norm!(grads,critic_params,cfg.max_grad_norm)
            Flux.Optimise.update!(critic_opt,critic_params,grads)
            critic_loss+=loss;critic_norm=max(critic_norm,norm);batches+=1
        end
    end
    all(p->all(isfinite,p),critic_params) || throw(DomainError("nonfinite critic parameters"))
    update_target!(target,critic,cfg.target_critic_alpha)
    new_log_alpha=ant_legacy_log_alpha(rollout,cfg,log_alpha)
    (;returns,actor_loss,actor_norm,action_gradient_max=action_max,critic_loss=critic_loss/batches,critic_norm,
      log_alpha=new_log_alpha,gradient_valid_count=valid_count,
      gradient_skipped_count=skipped_count,actor_update_skipped)
end

"""Mineral SAPO update: squashed-normal policy, twin critics, pathwise Dojo
VJP actor update, and automatic entropy temperature."""
function sapo_update!(actor::SapoActor,critic::SapoDoubleCritic,target,rollout,
        actor_opt,critic_opt,alpha_opt,cfg,log_alpha,obs_std;
        obs_mean=zeros(Float32,37),alpha_param=Float64[log_alpha])
    n=length(rollout.rewards);obs=rollout.observations
    q1next,q2next=sapo_critic_values(target,rollout.next_observations);nextv=min.(q1next,q2next)
    alpha=exp(log_alpha)
    boundary_policy=getcfg(cfg,:boundary_transition_policy,"none")
    valid_transitions=training_valid_mask(rollout,n;boundary_policy)
    # Return and target entropy switches are independent in Mineral.
    entropy=sapo_entropy_term(-Float64.(rollout.entropies),cfg).*Float64.(valid_transitions)
    entropy_return=cfg.sapo_entropy_in_return ? entropy : zeros(Float64,n)
    entropy_target=cfg.sapo_entropy_in_targets ? entropy : zeros(Float64,n)
    shaped_target=Float64.(rollout.rewards) .+ alpha.*entropy_target
    returns=td_lambda_returns(shaped_target,Float64.(nextv),rollout.terminateds,rollout.truncateds,
        cfg.gamma,cfg.shac_lambda,rollout.horizon,rollout.num_envs;valid=valid_transitions)
    targetv=Float32.(returns)
    actor_loss=Float64(-sum(returns)/max(count(valid_transitions),1))
    params=Flux.params(actor)
    valid_count=gradient_valid_count(rollout,n;boundary_policy)
    skipped_count=gradient_skipped_count(rollout,n;boundary_policy)
    actor_update_skipped=valid_count==0
    actor_norm=0.
    if !actor_update_skipped
        actor_grads,_=sapo_pathwise_actor_gradients(actor,critic,target,rollout,cfg,obs_mean,obs_std,alpha)
        actor_norm=clip_gradient_norm!(actor_grads,params,cfg.sapo_max_grad_norm)
        # PyTorch AdamW applies decoupled decay to the parameter before its
        # adaptive gradient step (the decay therefore uses the pre-update value).
        decoupled_weight_decay!(params,optimizer_eta(actor_opt),cfg.sapo_weight_decay)
        Flux.Optimise.update!(actor_opt,params,actor_grads)
    end
    cparams=Flux.params(critic);critic_loss=0.;critic_norm=0.;batches=0
    ids=findall(valid_transitions);bs=max(1,div(max(length(ids),1),cfg.num_critic_batches))
    for _ in 1:cfg.critic_iterations
        for first in (isempty(ids) ? Int[] : (1:bs:length(ids)))
            ix=ids[first:min(first+bs-1,length(ids))]
            grads=Flux.gradient(cparams) do
                0.5f0.*(mean((vec(critic.q1(obs[:,ix])).-targetv[ix]).^2)+
                    mean((vec(critic.q2(obs[:,ix])).-targetv[ix]).^2))
            end
            loss=0.5f0.*(mean((vec(critic.q1(obs[:,ix])).-targetv[ix]).^2)+
                mean((vec(critic.q2(obs[:,ix])).-targetv[ix]).^2))
            critic_norm=max(critic_norm,clip_gradient_norm!(grads,cparams,cfg.sapo_max_grad_norm))
            decoupled_weight_decay!(cparams,optimizer_eta(critic_opt),cfg.sapo_weight_decay)
            Flux.Optimise.update!(critic_opt,cparams,grads)
            critic_loss+=loss;batches+=1
        end
    end
    # DFlexAntSAPO sets no_target_critic=true. Keep the target object as a
    # checkpoint-layout alias and do not soft-update it in this branch.
    # Independent Adam update of log(alpha), including d exp(log_alpha)/d
    # log_alpha. Deterministic SAPO diagnostics can disable this update while
    # retaining the policy and critic paths.
    alpha_entropy=Float64.(rollout.entropies)
    target_entropy=-8*cfg.sapo_target_entropy_scalar
    alpha_factor=cfg.sapo_unscale_entropy_alpha && cfg.sapo_scale_by_target_entropy ? abs(target_entropy) : 1.0
    alpha_grad=alpha_factor*exp(log_alpha)*sum((alpha_entropy.-target_entropy).*Float64.(valid_transitions))/max(count(valid_transitions),1)
    alpha_param[1]=log_alpha
    alpha_opt===nothing && throw(ArgumentError("SAPO requires an alpha optimizer"))
    if cfg.sapo_update_alpha
        Flux.Optimise.update!(alpha_opt,Flux.params(alpha_param),IdDict(alpha_param=>[alpha_grad]))
        alpha_param[1]=clamp(alpha_param[1],-5.,2.)
    end
    log_alpha_new=alpha_param[1]
    alpha_loss=alpha_factor*exp(log_alpha)*sum((alpha_entropy.-target_entropy).*Float64.(valid_transitions))/max(count(valid_transitions),1)
    (;returns,actor_loss,actor_norm,action_gradient_max=0.,critic_loss=critic_loss/batches,
      critic_norm,log_alpha=log_alpha_new,alpha=exp(log_alpha_new),alpha_grad,alpha_loss,
      entropy=mean(alpha_entropy),gradient_valid_count=valid_count,
      gradient_skipped_count=skipped_count,actor_update_skipped)
end

function sapo_entropy_term(logprob,cfg)
    entropy=-Float64.(logprob)
    target_abs=abs(-8*cfg.sapo_target_entropy_scalar)
    cfg.sapo_offset_by_target_entropy && (entropy=(entropy.+target_abs).*0.5)
    cfg.sapo_scale_by_target_entropy && (entropy=entropy./target_abs)
    entropy
end

"""Discount factors for the differentiable actor return, reset at boundaries."""
function sapo_discount_weights(terminated,truncated,gamma,horizon,num_envs;valid=nothing)
    length(terminated)==horizon*num_envs || throw(DimensionMismatch("boundary length"))
    valid!==nothing && length(valid)==length(terminated) || valid===nothing ||
        throw(DimensionMismatch("validity length"))
    weights=ones(Float64,length(terminated))
    for e in 1:num_envs
        first=(e-1)*horizon+1;last=e*horizon;d=1.0
        for t in first:last
            valid!==nothing && !valid[t] && (weights[t]=0.0; continue)
            weights[t]=d
            d=(terminated[t]||truncated[t]) ? 1.0 : d*gamma
        end
    end
    weights
end

"""Entropy contribution used by the SAPO pathwise actor objective."""
function sapo_entropy_pathwise_loss(actor,obs,noise,entropy_noise,discounts,cfg,alpha;valid=nothing)
    lp=sapo_sample_logprob(actor,obs,entropy_noise;action_mode=cfg.action_mode)[1]
    ent=sapo_entropy_term(lp,cfg)
    base_weights=Float64.(discounts)
    if valid === nothing
        weights=base_weights;denom=length(weights)
    else
        length(valid)==length(base_weights) || throw(DimensionMismatch("entropy validity length"))
        # Keep the mask path purely functional: this function is inside a
        # Zygote pullback, where `.*=` would be recorded as an unsupported
        # array mutation.
        weights=base_weights .* Float64.(valid);denom=max(count(valid),1)
    end
    -alpha*sum(weights.*ent)/denom
end

checkpoint_path(dir,u)=joinpath(dir,"checkpoint_update_$(lpad(u,6,'0')).jld2")
function save_checkpoint(path;kwargs...)
    tmp=path*".tmp"
    JLD2.jldsave(tmp;format_version=TRAINING_FORMAT_VERSION,convergence_beta=0.0,kwargs...)
    mv(tmp,path;force=true)
end
function load_checkpoint(path)
    d=JLD2.load(path)
    get(d,"convergence_beta",0.0)==0.0 || error("convergence weighting has been removed")
    get(d,"format_version",0)==TRAINING_FORMAT_VERSION || error("legacy checkpoint cannot resume corrected SHAC; use a fresh output directory")
    all(haskey(d,k) for k in ("actor","critic","target_critic","actor_opt","critic_opt","worker_states","cfg","rng","obs_mean","obs_var","obs_count","update_count","total_steps","log_alpha","episode_rewards","episode_lengths","wall_seconds")) || error("incomplete checkpoint")
    # JLD2 reconstructs older struct layouts when new config fields are added.
    # These optional reward/scheduling fields may be absent in version-4
    # checkpoints; defaults preserve the historical objective and execution.
    old=d["cfg"];defaults=TrainConfig()
    d["cfg"]=TrainConfig(;(k=>(hasproperty(old,k) ? getproperty(old,k) :
            k==:gradient_snapshot_refine ? false :
            k==:parallel_envs ? false :
            k==:failure_batch_threshold ? 0.25 :
            k==:parallel_collection_mode ? "batched" :
            k==:boundary_transition_policy ? "none" :
            k==:max_valid_transitions_per_env ? 0 :
            k in (:solver_warm_start,:solver_trace,:solver_restoration_mu_decay,:solver_restoration_strategy,:solver_restoration_max_attempts,:solver_freeze_active_set,
            :solver_kkt_regularization,:solver_kkt_regularization_growth,:solver_kkt_regularization_max,
            :active_set_gradient_policy,:active_set_branch_mode,:active_set_branch_epsilon,:active_set_branch_consistency_tol,
            :height_reward_weight,:height_reward_target,:gradient_fallback,:fallback_factor,
            :sapo_sample_actions,:sapo_update_alpha,:restoration_btol_factor,
            :upright_reward_weight,:heading_reward_weight,:action_reward_weight,
            :contact_reward_weight,:balance_bonus_weight,:sapo_target_entropy_scalar,:sapo_init_alpha,
            :sapo_entropy_in_return,:sapo_entropy_in_targets,:sapo_alpha_lr,:sapo_weight_decay,:sapo_double_critic,
            :sapo_offset_by_target_entropy,:sapo_scale_by_target_entropy,:sapo_unscale_entropy_alpha,:sapo_use_distr_ent,
            :sapo_critic_lr,:sapo_max_grad_norm,
            # Solver continuation, action trust-region, and active-set
            # diagnostics were added after the original v4 checkpoint.  Use
            # the production defaults when evaluating/resuming those files.
            :solver_continuation_schedule,:solver_continuation_kappa_tol,
            :solver_continuation_tau_min,:solver_continuation_tau_max_soc,
            :solver_fixed_barrier,:solver_fixed_barrier_rtol,:solver_fixed_barrier_btol,
            :solver_fixed_barrier_stages,:solver_fixed_barrier_decay,
            :solver_fixed_barrier_kkt_damping,:action_homotopy_stages,
            :action_homotopy_start,:action_trust_region_adaptive,
            :action_trust_region_strict,
            :action_trust_region_zero_fallback,
            :action_trust_region_initial,:action_trust_region_min,
            :action_trust_region_growth,:action_trust_region_shrink,
            :action_trust_region_max_attempts,:action_delta_limit,
            :active_set_gradient_policy,:active_set_branch_mode,
            :active_set_branch_epsilon,:active_set_branch_consistency_tol,
            :gradient_vjp_source,:gradient_vjp_mu,:solver_continuation_snapshot_limit,
            :gradient_snapshot_tolerance,:gradient_snapshot_max_iter,
            :failure_handling,:failure_max_consecutive_skips,
            :boundary_transition_policy,:max_valid_transitions_per_env,
            :write_failure_diagnostics,:wandb_mode,:wandb_project,:wandb_group,:wandb_name,:stochastic_init_profile) ? getproperty(defaults,k) :
        error("checkpoint config missing: $k")) for k in fieldnames(TrainConfig))...)
    cfg=d["cfg"]
    !cfg.gradient_fallback || error("checkpoint requires removed gradient_fallback")
    length(d["worker_states"])==(cfg.workers==0 ? 1 : cfg.workers) || error("checkpoint worker count mismatch")
    all(p->all(isfinite,p),Flux.params(d["actor"])) && all(p->all(isfinite,p),Flux.params(d["critic"])) &&
        all(p->all(isfinite,p),Flux.params(d["target_critic"])) || error("checkpoint contains nonfinite network parameters")
    d
end
function latest_checkpoint(dir)
    !isdir(dir) && return nothing
    paths=filter(p->occursin(r"^checkpoint_update_[0-9]+\.jld2$",basename(p)),readdir(dir;join=true))
    isempty(paths) ? nothing : last(sort(paths))
end
function write_metrics(path,metrics)
    open(path,"w") do io
        TOML.print(io,Dict(k=>(v isa AbstractFloat ? Float64(v) : v) for (k,v) in metrics))
    end
end
function write_failure_rollout_diagnostics!(output_dir,attempt,batch)
    files=String[]
    for (i,r) in enumerate(batch)
        hasproperty(r,:failed) && r.failed || continue
        hasproperty(r,:failure_snapshot) || continue
        snap=r.failure_snapshot
        snap===nothing && continue
        hasproperty(snap,:solver_trace) || continue
        path=joinpath(output_dir,"failure_batch_attempt_$(attempt)_env_$(i)_newton.csv")
        Dojo.write_solver_trace(path,snap.solver_trace)
        push!(files,basename(path))
    end
    files
end
optimizer_eta!(opt,value)=begin
    if hasproperty(opt,:eta)
        opt.eta=value
    elseif hasproperty(opt,:os) && !isempty(opt.os) && hasproperty(opt.os[1],:eta)
        opt.os[1].eta=value
    else
        throw(ArgumentError("optimizer does not expose a learning rate"))
    end
    value
end
optimizer_eta(opt)=hasproperty(opt,:eta) ? opt.eta : opt.os[1].eta
function decoupled_weight_decay!(params,eta,weight_decay)
    weight_decay==0 && return nothing
    factor=1-eta*weight_decay
    for p in params
        p .*= factor
    end
    nothing
end
# Static in-process SHAC and one environment per worker use the same scalar
# collector. Preserve environment order, RNGs and simulator warm starts.
function split_static_checkpoint(cfg, saved)
    cfg.algorithm == saved.algorithm == "SHAC" &&
        saved.workers == 0 && cfg.workers == cfg.num_envs == saved.num_envs &&
        cfg.parallel_collection_mode == saved.parallel_collection_mode == "static" &&
        !cfg.parallel_envs
end

function single_env_worker_states(s, n)
    keys(s) == (:envs,:rngs,:obs,:previous,:steps,:rewards,:components) ||
        error("unknown environment checkpoint fields")
    all(length(getproperty(s,k)) == n for k in (:envs,:rngs,:obs,:previous,:steps,:rewards)) &&
        size(s.components,2) == n || error("environment checkpoint count mismatch")
    [(envs=s.envs[i:i], rngs=s.rngs[i:i], obs=s.obs[i:i], previous=s.previous[i:i],
      steps=s.steps[i:i], rewards=s.rewards[i:i], components=s.components[:,i:i]) for i in 1:n]
end

function check_resume_config(cfg,saved)
    # Extending a budget changes a linear LR history, so it remains forbidden
    # there.  A constant-rate run has no such history dependency; allow only a
    # forward extension of agent_steps so a verified checkpoint can continue
    # to a larger training budget without rewriting optimizer state.
    resolved_current=resolve_gradient_vjp_config(config_payload(cfg))
    resolved_saved=resolve_gradient_vjp_config(config_payload(saved))
    resolved_current==resolved_saved || error("resume config changes resolved gradient VJP: $(resolved_saved) -> $(resolved_current)")
    for key in fieldnames(TrainConfig)
        key in (:workers,:parallel_envs) && split_static_checkpoint(cfg,saved) && continue
        key in (:gradient_snapshot_refine,:gradient_snapshot_tolerance,:gradient_snapshot_max_iter) &&
            resolved_current.source!=:relaxed && resolved_saved.source!=:relaxed && continue
        # Solver tolerances may be relaxed when resuming a valid checkpoint
        # after a marginal contact/limit solve rejection. They do not alter
        # optimizer state or the learning-rate schedule.
        key in (:output_dir,:resume,:checkpoint_interval,:stop_after_updates,
            :solver_rtol,:solver_btol,:solver_max_iter,:fallback_factor,:solver_warm_start,:solver_trace,
            :write_failure_diagnostics,
            :solver_restoration_mu_decay,:solver_restoration_strategy,:solver_restoration_max_attempts,:solver_freeze_active_set,
            :solver_kkt_regularization,:solver_kkt_regularization_growth,:solver_kkt_regularization_max,
            :active_set_gradient_policy,:active_set_branch_mode,:active_set_branch_epsilon,
            :active_set_branch_consistency_tol,:gradient_vjp_source,:gradient_vjp_mu,
            # Failure thresholds control collection retry policy and may be
            # changed when resuming a valid optimizer checkpoint.
            :failure_batch_threshold,:failure_max_consecutive_skips) && continue
        if key == :agent_steps
            current=getfield(cfg,key);prior=getfield(saved,key)
            current==prior && continue
            current>=prior || error("resume config reduces agent_steps")
            cfg.lr_schedule=="constant" || error("resume config changes linear agent_steps budget")
            continue
        end
        getfield(cfg,key)==getfield(saved,key) || error("resume config differs: $key")
    end
end
function main(cfg::TrainConfig)
    validate_config(cfg);mkpath(cfg.output_dir)
    previous=latest_checkpoint(cfg.output_dir)
    if previous===nothing && isfile(joinpath(cfg.output_dir,"updates.csv")) && filesize(joinpath(cfg.output_dir,"updates.csv"))>0
        error("output has training history but no checkpoint; choose a fresh directory")
    end
    !cfg.resume && previous!==nothing && error("output contains checkpoints; choose a fresh directory")
    saved=cfg.resume && previous!==nothing ? load_checkpoint(previous) : nothing
    if saved!==nothing
        check_resume_config(cfg,saved["cfg"])
        if split_static_checkpoint(cfg,saved["cfg"])
            saved["worker_states"]=single_env_worker_states(only(saved["worker_states"]),cfg.num_envs)
        end
    end
    failure_path=joinpath(cfg.output_dir,"failure.toml")
    cfg.write_failure_diagnostics && isfile(failure_path) &&
        mv(failure_path,joinpath(cfg.output_dir,"failure_previous_$(time_ns()).toml"))
    resolved_gradient=resolve_gradient_vjp_config(config_payload(cfg))
    resolved_config=Dict(string(k)=>getfield(cfg,k) for k in fieldnames(TrainConfig))
    resolved_config["resolved_gradient_vjp_source"]=String(resolved_gradient.source)
    resolved_config["resolved_gradient_vjp_mu"]=resolved_gradient.mu
    write_metrics(joinpath(cfg.output_dir,"resolved_config.toml"),resolved_config)
    wandb_logger=nothing
    if cfg.wandb_mode != "disabled"
        WANDB_AVAILABLE || error("W&B logging requested, but the optional Wandb package is unavailable")
        run_name=isempty(cfg.wandb_name) ? basename(cfg.output_dir) : cfg.wandb_name
        wandb_logger=Wandb.WandbLogger(project=cfg.wandb_project,name=run_name,
            group=cfg.wandb_group,mode=cfg.wandb_mode,resume="allow",
            dir=cfg.output_dir,config=resolved_config)
        println("W&B run: ",wandb_logger)
        flush(stdout)
    end
    pids=Int[];started=time();prior_wall=0.;stats=nothing;gate_stats=nothing
    try
        pids,counts=setup_workers!(cfg)
        Random.seed!(cfg.seed)
        actor=cfg.algorithm=="SAPO" ? SapoActor(37,8,cfg.hidden;output_scale=cfg.actor_output_scale,initial_logstd=cfg.initial_logstd) : GaussianActor(37,8,cfg.hidden;output_scale=cfg.actor_output_scale,initial_logstd=cfg.initial_logstd)
        critic=cfg.algorithm=="SAPO" ? make_sapo_critic() : make_ant_critic();target_critic=cfg.algorithm=="SAPO" ? critic : deepcopy(critic)
        # Flux's WeightDecay transform applies decay without multiplying by
        # eta. SAPO therefore uses Adam state plus explicit decoupled
        # eta*weight_decay to match PyTorch AdamW.  Set epsilon explicitly to
        # PyTorch's 1e-8; Flux otherwise defaults to machine epsilon.
        adam_eps=cfg.algorithm=="SAPO" ? 1e-8 : eps(Float64)
        actor_opt=Flux.Optimise.ADAM(cfg.actor_lr,(0.7,0.95),adam_eps)
        effective_critic_lr=cfg.algorithm=="SAPO" ? cfg.sapo_critic_lr : cfg.critic_lr
        critic_opt=Flux.Optimise.ADAM(effective_critic_lr,(0.7,0.95),adam_eps)
        alpha_param=Float64[cfg.algorithm=="SAPO" ? log(cfg.sapo_init_alpha) : 0.0]
        alpha_opt=cfg.algorithm=="SAPO" ? Flux.Optimise.ADAM(cfg.sapo_alpha_lr,(0.7,0.95),1e-8) : nothing
        rng=MersenneTwister(cfg.seed);obs_mean=zeros(Float32,37);obs_var=ones(Float32,37);obs_count=1e-4
        update_count=0;total_steps=0;log_alpha=alpha_param[1];episode_rewards=Float64[];episode_lengths=Int[]
        batch_failure_skips=0;collection_attempts=0;merge_cache=nothing
        gate_total_steps=0;gate_switch_events=0;gate_near_switch_events=0;gate_skipped_steps=0
        gate_boundary_transitions=0;gate_capped_transitions=0
        if saved!==nothing
            actor=saved["actor"];critic=saved["critic"];target_critic=saved["target_critic"]
            actor_opt=saved["actor_opt"];critic_opt=saved["critic_opt"];rng=saved["rng"]
            if cfg.algorithm=="SAPO"
                alpha_param=haskey(saved,"alpha_param") ? saved["alpha_param"] : Float64[saved["log_alpha"]]
                alpha_opt=haskey(saved,"alpha_opt") ? saved["alpha_opt"] : Flux.Optimise.ADAM(cfg.sapo_alpha_lr,(0.7,0.95),1e-8)
            end
            obs_mean=saved["obs_mean"];obs_var=saved["obs_var"];obs_count=saved["obs_count"]
            update_count=saved["update_count"];total_steps=saved["total_steps"]
            log_alpha=cfg.algorithm=="SAPO" ? alpha_param[1] : saved["log_alpha"]
            episode_rewards=saved["episode_rewards"];episode_lengths=saved["episode_lengths"];prior_wall=saved["wall_seconds"]
            if isempty(pids)
                dojo_worker_restore!(only(saved["worker_states"]))
            else
                for (pid,s) in zip(pids,saved["worker_states"])
                    remotecall_fetch(dojo_worker_restore!,pid,s)
                end
            end
        end
        metric_path=joinpath(cfg.output_dir,"updates.csv")
        # A CSV may contain updates beyond the chosen checkpoint after interruption.
        if saved!==nothing && isfile(metric_path)
            lines=readlines(metric_path);keep=[lines[1];filter(l->parse(Int,split(l,',')[1])<=update_count,lines[2:end])]
            write(metric_path,join(keep,"\n")*"\n")
        end
        stats=open(metric_path,saved===nothing ? "w" : "a")
        labels=ant_reward_component_labels(worker_environment_config(cfg))
        if saved===nothing || filesize(metric_path)==0
            println(stats,join(("update","agent_steps","wall_seconds","collect_seconds","update_seconds","rollout_reward_mean","episode_reward_mean","episodes",labels...,"actor_loss","critic_loss","actor_grad_norm","critic_grad_norm","action_gradient_max","alpha","alpha_grad","alpha_loss","entropy","max_residual","max_bilinear","max_full_residual","mean_executed_action_fraction","partial_action_count","trust_region_attempts","actor_lr","critic_lr"),","))
        end
        gate_path=joinpath(cfg.output_dir,"gradient_gate.csv")
        prepare_gradient_gate_log!(gate_path;resume_update=saved===nothing ? nothing : update_count)
        gate_stats=open(gate_path,"a")
        target_updates=cfg.agent_steps÷(cfg.horizon*cfg.num_envs)
        stop_update=cfg.stop_after_updates==0 ? target_updates : min(cfg.stop_after_updates,target_updates)
        if saved !== nothing && cfg.algorithm == "SHAC"
            publish_policy_checkpoints(cfg.output_dir, update_count; final=update_count==stop_update)
        end
        while update_count<stop_update
            collection_attempts+=1
            u=update_count+1;std=sqrt.(obs_var.+1f-5);t=time()
            batch=collect_batch!(pids,counts,actor,cfg,obs_mean,std)
            rollout,merge_cache=merge_rollouts_cached(batch,cfg.gamma,merge_cache;
                max_valid_transitions_per_env=cfg.max_valid_transitions_per_env);collect_seconds=time()-t;t=time()
            failure_policy=batch_failure_policy(rollout.failed_envs,rollout.num_envs,cfg.failure_batch_threshold)
            failure_fraction=failure_policy.fraction
            if cfg.write_failure_diagnostics && cfg.failure_handling=="truncate" && rollout.failed_envs>0
                trace_files=write_failure_rollout_diagnostics!(cfg.output_dir,collection_attempts,batch)
                failure_report=Dict("attempt"=>collection_attempts,"update"=>update_count,
                    "failed_envs"=>rollout.failed_envs,"num_envs"=>rollout.num_envs,
                    "failure_fraction"=>failure_fraction,"failure_reasons"=>rollout.failure_reasons,
                    "failure_steps"=>rollout.failure_steps,"valid_steps"=>rollout.valid_step_count,
                    "newton_trace_files"=>trace_files)
                write_metrics(joinpath(cfg.output_dir,"failure_batch_attempt_$(collection_attempts).toml"),failure_report)
            end
            if cfg.failure_handling=="truncate" && failure_policy.skip
                if cfg.write_failure_diagnostics
                    worker_states=isempty(pids) ? [dojo_worker_snapshot()] : [remotecall_fetch(dojo_worker_snapshot,p) for p in pids]
                    save_checkpoint(joinpath(cfg.output_dir,"failure_checkpoint_attempt_$(collection_attempts).jld2");
                        actor,critic,target_critic,actor_opt,critic_opt,rng,obs_mean,obs_var,obs_count,
                        update_count,total_steps,log_alpha,alpha_param,alpha_opt,episode_rewards,episode_lengths,
                        worker_states,cfg,wall_seconds=prior_wall+time()-started)
                end
                if cfg.algorithm == "SAPO" && cfg.failure_max_consecutive_skips > 0
                    batch_failure_skips+=1
                    batch_failure_skips<=cfg.failure_max_consecutive_skips ||
                        error("too many consecutive failed batches: $(batch_failure_skips)")
                end
                continue
            end
            batch_failure_skips=0
            optimizer_eta!(actor_opt,learning_rate(cfg.actor_lr,cfg.min_lr,u,target_updates,cfg.lr_schedule))
            critic_initial_lr=cfg.algorithm=="SAPO" ? cfg.sapo_critic_lr : cfg.critic_lr
            optimizer_eta!(critic_opt,learning_rate(critic_initial_lr,cfg.min_lr,u,target_updates,cfg.lr_schedule))
            result=cfg.algorithm=="SAPO" ? sapo_update!(actor,critic,target_critic,rollout,actor_opt,critic_opt,alpha_opt,cfg,log_alpha,std;obs_mean,alpha_param) :
                update!(actor,critic,target_critic,rollout,actor_opt,critic_opt,cfg,log_alpha,std;obs_mean,rng)
            log_alpha=result.log_alpha
            obs_mean,obs_var,obs_count=update_running_stats(obs_mean,obs_var,obs_count,
                valid_raw_observations(rollout;
                    boundary_policy=getcfg(cfg,:boundary_transition_policy,"none")))
            update_seconds=time()-t;update_count=u;total_steps+=rollout.valid_step_count
            append!(episode_rewards,rollout.completed_rewards);append!(episode_lengths,rollout.completed_lengths)
            epmean=isempty(episode_rewards) ? NaN : mean(episode_rewards[max(1,end-99):end])
            components=vec(mean(rollout.components;dims=2));wall=prior_wall+time()-started
            gate=active_set_gate_statistics(rollout,length(rollout.rewards);
                boundary_policy=getcfg(cfg,:boundary_transition_policy,"none"))
            gate_total_steps+=gate.total_steps;gate_switch_events+=gate.switch_events
            gate_near_switch_events+=gate.near_switch_events;gate_skipped_steps+=gate.skipped_steps
            gate_boundary_transitions+=gate.boundary_transition_count
            gate_capped_transitions+=gate.capped_transition_count
            vals=(u,total_steps,wall,collect_seconds,update_seconds,mean(sum(b.rewards) for b in batch),epmean,length(episode_rewards),
                components...,result.actor_loss,result.critic_loss,result.actor_norm,result.critic_norm,result.action_gradient_max,
                get(result,:alpha,exp(log_alpha)),get(result,:alpha_grad,0.0),get(result,:alpha_loss,0.0),get(result,:entropy,0.0),
                rollout.max_residual,rollout.max_bilinear,rollout.max_full_residual,
                mean(rollout.executed_action_fractions),count(rollout.partial_action_accepts),
                sum(rollout.trust_region_attempt_counts),optimizer_eta(actor_opt),optimizer_eta(critic_opt))
            println(stats,join(vals,","));flush(stats)
            println(gate_stats,join((u,gate.switch_events,gate.near_switch_events,
                gate.switch_rate,gate.near_switch_rate,result.gradient_valid_count,result.gradient_skipped_count,
                gate.skip_rate,
                result.actor_update_skipped,
                gate.boundary_transition_count,gate.capped_transition_count,rollout.valid_step_count,
                gradient_skip_reason_summary(rollout,length(rollout.rewards);
                    boundary_policy=getcfg(cfg,:boundary_transition_policy,"none"))),","));flush(gate_stats)
            println(cfg.algorithm," update=",u," agent_steps=",total_steps," rollout_reward=",round(mean(sum(b.rewards) for b in batch);digits=3),
                " progress_per_step=",round(components[1];digits=4)," actor_grad_norm=",round(result.actor_norm;digits=3),
                " gradient_valid=",result.gradient_valid_count," gradient_skipped=",result.gradient_skipped_count,
                " actor_update_skipped=",result.actor_update_skipped);flush(stdout)
            if wandb_logger !== nothing
                metric_names=("update","agent_steps","wall_seconds","collect_seconds","update_seconds",
                    "rollout_reward_mean","episode_reward_mean","episodes",labels...,"actor_loss","critic_loss",
                    "actor_grad_norm","critic_grad_norm","action_gradient_max","alpha","alpha_grad","alpha_loss",
                    "entropy","max_residual","max_bilinear","max_full_residual","mean_executed_action_fraction",
                    "partial_action_count","trust_region_attempts","actor_lr","critic_lr")
                payload=Dict{String,Any}()
                for (name,value) in zip(metric_names,vals)
                    value isa Number && isfinite(Float64(value)) && (payload[name]=Float64(value))
                end
                payload["gradient_gate/switch_rate"]=gate.switch_rate
                payload["gradient_gate/near_switch_rate"]=gate.near_switch_rate
                payload["gradient_gate/skip_rate"]=gate.skip_rate
                payload["gradient_gate/valid_steps"]=gate.valid_steps
                try
                    Wandb.log(wandb_logger,payload;step=total_steps)
                catch err
                    @warn "W&B log failed; continuing training" exception=(err,catch_backtrace())
                end
            end
            if u%cfg.checkpoint_interval==0 || u==stop_update
                worker_states=isempty(pids) ? [dojo_worker_snapshot()] : [remotecall_fetch(dojo_worker_snapshot,p) for p in pids]
                save_checkpoint(checkpoint_path(cfg.output_dir,u);actor,critic,target_critic,actor_opt,critic_opt,rng,
                    obs_mean,obs_var,obs_count,update_count,total_steps,log_alpha,alpha_param,alpha_opt,episode_rewards,episode_lengths,
                    worker_states,cfg,wall_seconds=wall,compatibility_adapter=cfg.compatibility_adapter)
                if cfg.algorithm == "SHAC"
                    publish_policy_checkpoints(cfg.output_dir, u; final=u==stop_update)
                end
            end
        end
        final_n=min(100,length(episode_rewards))
        metrics=Dict("algorithm"=>cfg.algorithm,"backend"=>"dojo_julia","updates"=>update_count,
            "agent_steps"=>total_steps,"episode_count"=>length(episode_rewards),"wall_seconds"=>prior_wall+time()-started,
            "last_reward_mean"=>(isempty(episode_rewards) ? NaN : mean(episode_rewards[max(1,end-99):end])),
            "seed"=>cfg.seed,"horizon"=>cfg.horizon,"num_envs"=>cfg.num_envs,"workers"=>cfg.workers,
            "parallel_envs"=>cfg.parallel_envs,
            "parallel_collection_mode"=>cfg.parallel_collection_mode,
            "julia_threads"=>Threads.nthreads(),
            "last_length_mean"=>(final_n==0 ? NaN : mean(episode_lengths[end-final_n+1:end])),
            "best_reward"=>(isempty(episode_rewards) ? NaN : maximum(episode_rewards)),
            "agent_steps_per_second"=>total_steps/max(prior_wall+time()-started,eps()),
            "final_alpha"=>exp(log_alpha),"compatibility_adapter"=>cfg.compatibility_adapter,
            "action_mode"=>cfg.action_mode,"dflex_action_aligned"=>(cfg.action_mode=="dflex"),
            "gradient_vjp_source"=>String(resolved_gradient.source),
            "gradient_vjp_mu"=>resolved_gradient.mu,
            "invocation_gate_total_steps"=>gate_total_steps,"invocation_gate_switch_events"=>gate_switch_events,
            "invocation_gate_near_switch_events"=>gate_near_switch_events,"invocation_gate_skipped_steps"=>gate_skipped_steps,
            "invocation_gate_skip_rate"=>(gate_total_steps==0 ? 0.0 : gate_skipped_steps/gate_total_steps),
            "invocation_gate_switch_rate"=>(gate_total_steps==0 ? 0.0 : gate_switch_events/gate_total_steps),
            "boundary_transition_count"=>gate_boundary_transitions,
            "capped_transition_count"=>gate_capped_transitions,
            "formal_training_qualified"=>false)
        write_metrics(joinpath(cfg.output_dir,"metrics.toml"),metrics)
        open(joinpath(cfg.output_dir,"episode_rewards.csv"),"w") do io
            println(io,"episode,reward,length")
            for i in eachindex(episode_rewards);println(io,i,",",episode_rewards[i],",",episode_lengths[i]);end
        end
        metrics
    catch err
        if cfg.write_failure_diagnostics
            try
                diagnostics=isempty(pids) ? [dojo_worker_last_transition()] : [remotecall_fetch(dojo_worker_last_transition,p) for p in pids]
                JLD2.jldsave(joinpath(cfg.output_dir,"failure_diagnostic.jld2");diagnostics,cfg,error=sprint(showerror,err))
                for (i,d) in enumerate(diagnostics)
                    if d!==nothing && hasproperty(d,:solver_trace)
                        Dojo.write_solver_trace(joinpath(cfg.output_dir,"failure_newton_worker_$(i).csv"),d.solver_trace)
                    end
                end
            catch diagnostic_error
                @warn "failed to save worker transition diagnostics" diagnostic_error
            end
        end
        cfg.write_failure_diagnostics &&
            write_metrics(joinpath(cfg.output_dir,"failure.toml"),Dict("error"=>sprint(showerror,err),"wall_seconds"=>time()-started))
        rethrow()
    finally
        stats!==nothing && close(stats)
        gate_stats!==nothing && close(gate_stats)
        !isempty(pids) && rmprocs(pids)
        wandb_logger !== nothing && close(wandb_logger)
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main(parse_args(ARGS))
end

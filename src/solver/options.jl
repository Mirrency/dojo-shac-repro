"""
    SolverOptions{T}

    Options and tolerances of primal-dual interior point solver.

    rtol: tolerance on residual violations (equality constraints); defaults to 1e-6
    btol: tolerance on bilinear violations (complementarity constraints); defaults to 1e-4
    ls_scale: line search scaling factor (α_new ← ls_scale * α_current); defaults to 0.5
    line_search_mode: `:legacy` uses the production merit/filter search;
        `:paper` uses the Algorithm 2 violation-OR rule
    max_iter: maximum number of Newton iterations; defaults to 50
    max_ls: maximum number of line search steps; defaults to 10
    undercut: complementarity slackness target; solver will aim at reaching complementarity violation = btol / undercut; defaults to Inf
    no_progress_max: number of Newton's iterations without progress trigerring the rescaling of the target complementarity violation; defaults to 3
    no_progress_undercut: undercut scaling factor (target_new ← target_current / no_progress_undercut); defaults to 10
    continuation_schedule: central-path target policy, `:legacy` preserves the
        historical Dojo heuristic and `:paper` reproduces Algorithm 2 in the
        Dojo paper; defaults to `:legacy`
    continuation_kappa_tol: κ tolerance used by the paper schedule; defaults to 1e-5
    continuation_tau_min: τmin in the paper cone line search; defaults to 0.95
    continuation_tau_max_soc: τmaxsoc in the paper cone line search; defaults to 0.99
    filter_eta: required fractional improvement for the filter's improving violation; defaults to 1e-4
    filter_gamma: allowed fractional increase in the other violation during a filter step; defaults to 0.1
    restoration_factor: barrier fraction used after repeated no-progress iterations; defaults to 0.1
    restoration_mu_factor: initial restoration barrier multiplier; defaults to 0.1
    restoration_mu_decay: barrier decay per converged stage (per Newton step for :legacy); defaults to 0.5
    restoration_strategy: :legacy_then_adaptive (default), :adaptive, or :legacy
    The default retries the same input with adaptive continuation only after a failed legacy solve; it can use two max_iter budgets.
    restoration_interior_margin: optional slack/dual interior lift, disabled by default
    restoration_stage_max_iter: maximum Newton steps at each fixed barrier; defaults to 40
    restoration_max_stages: maximum stages including rollback retries; defaults to 12
    restoration_mu_floor_factor: minimum barrier relative to `rtol`; defaults to 0.001
    restoration_tau: cone fraction used by restoration line search; defaults to 0.99
    soc_step_fraction: optional global SOC fraction for Newton line search; zero preserves the
    existing mode-specific defaults (0.95 strict, 0.99 fixed-barrier)
    restoration_max_iter: maximum Newton steps per restoration attempt; defaults to 20
    restoration_max_attempts: maximum restoration retries; defaults to 5
    warm_start: opt-in previous-solution initialization with cold fallback; defaults to false
    warm_start_margin: positive cone-interior slack/dual projection margin; defaults to 1e-6
    warm_start_centering: dual blend toward the central path, in [0,1]; defaults to 0.1
    warm_start_max_iter: warm attempt outer Newton budget; defaults to 50
    continuation_snapshots: optional vector receiving bounded primal/dual continuation snapshots; defaults to nothing
    continuation_snapshot_limit: maximum number of snapshots retained; defaults to 8
    gradient_vjp_source: optional SHAC VJP source, `:strict`, `:relaxed`,
        `:independent_relaxed`, or `:auto`; `:auto` selects `:relaxed` for
        the paper continuation schedule and `:strict` otherwise
    gradient_vjp_mu: target positive barrier for relaxed VJP replay; defaults to 0
    fixed_barrier: fixed positive relaxed barrier for the isolated ablation; zero keeps strict mode
    fixed_barrier_rtol: relaxed equality tolerance in fixed-barrier mode
    fixed_barrier_btol: relaxed complementarity tolerance in fixed-barrier mode
    fixed_barrier_stages: number of fixed-barrier continuation stages; defaults to 1
    fixed_barrier_decay: multiplicative μ reduction after each converged stage
    fixed_barrier_kkt_damping: explicit KKT diagonal damping for the ablation
    action_homotopy_stages: number of action continuation stages; one disables it
    action_homotopy_start: first nonzero action fraction in (0,1]
    action_trust_region_adaptive: enable adaptive action continuation
    action_trust_region_initial: initial action fraction
    action_trust_region_min: minimum fraction before rejecting the transition
    action_trust_region_growth: successful fraction growth factor
    action_trust_region_shrink: failed fraction shrink factor
    action_trust_region_max_attempts: maximum retries per physical step
    action_trust_region_state_restoration: retry the physical-step anchor with the previous/zero action after trust-region exhaustion
    action_trust_region_anchor_fractions: action fractions used by state restoration, from the previous action toward zero
    action_delta_limit: maximum norm of the action change from the previous action
    verbose: flag for printing the status of the solver during the solve; defaults to false
"""
Base.@kwdef mutable struct SolverOptions{T}
    rtol::T=1.0e-6
    btol::T=1.0e-4
    ls_scale::T=0.5
    line_search_mode::Symbol=:legacy
    max_iter::Int=50
    max_ls=10
    undercut::T=Inf
    no_progress_max::Int=3
    no_progress_undercut::T=10.0
    continuation_schedule::Symbol=:legacy
    # Forward transition acceptance. `:strict` requires the hard μ=0
    # certificate; `:paper` accepts the finite-κ continuation certificate
    # while retaining the hard certificate in diagnostics. The default is
    # deliberately strict so paper comparisons cannot change production.
    forward_acceptance::Symbol=:strict
    continuation_kappa_tol::T=1.0e-5
    continuation_tau_min::T=0.95
    continuation_tau_max_soc::T=0.99
    # Filter globalization: one violation may increase slightly only when
    # the other decreases materially.  This avoids accepting fully worse
    # contact/limit steps while preventing false stagnation at a kink.
    filter_eta::T=1.0e-4
    filter_gamma::T=0.10
    # Fraction of the current complementarity used by a restoration target
    # after repeated unsuccessful Newton steps.
    restoration_factor::T=0.10
    # A restoration barrier should be positive, but must stay close to the
    # normal complementarity scale.  A value of 10*btol can move the Newton
    # point away from equality feasibility at active contacts.
    restoration_mu_factor::T=0.1
    restoration_mu_decay::T=0.5
    restoration_mu_floor_factor::T=0.001
    restoration_tau::T=0.99
    # Zero keeps the historical strict/fixed-barrier SOC fractions. A positive
    # value is an opt-in diagnostic knob for more conservative cone steps.
    soc_step_fraction::T=0.0
    # Optional local Nesterov-Todd scaling for nonlinear contact SOC blocks.
    # The default keeps the historical unscaled KKT direction.
    soc_scaling::Symbol=:none
    soc_scaling_diagnostic::Bool=false
    # Restoration must not report success while the strict complementarity
    # certificate is still violated. Values above one remain available only
    # as an explicit diagnostic override.
    restoration_btol_factor::T=1.0
    restoration_max_iter::Int=20
    restoration_max_attempts::Int=5
    # :legacy preserves geometric per-iteration continuation for comparisons.
    restoration_strategy::Symbol=:legacy_then_adaptive
    restoration_interior_margin::T=0.0
    restoration_stage_max_iter::Int=40
    restoration_max_stages::Int=12
    # Optional Levenberg-style diagonal regularization of Newton/KKT blocks.
    # Zero is the production default; positive values are an explicit,
    # controlled diagnostic/retry path for ill-conditioned mixed constraints.
    kkt_regularization::T=0.0
    kkt_regularization_growth::T=10.0
    kkt_regularization_max::T=1.0e-3
    # Optional Vector{NamedTuple} receiving per-Newton diagnostics.
    # Opt-in: retain previous primal/dual solution, project into cone interior,
    # and blend duals toward the central path. Failed warm attempts retry cold.
    warm_start::Bool=false
    warm_start_margin::T=1.0e-6
    warm_start_centering::T=0.1
    warm_start_max_iter::Int=50
    trace::Any=nothing
    trace_active_set::Bool=false
    # Trust-region records always retain scalar Newton summaries. Full
    # per-iteration event vectors are opt-in because retaining them across
    # many candidates can dominate memory during long rollouts.
    trace_store_newton_events::Bool=true
    # Optional bounded snapshots of accepted continuation points. Each entry
    # contains a restoration point and barrier/violation scalars needed to
    # compare a relaxed VJP with the final strict VJP. `nothing` preserves the
    # production allocation and behavior.
    continuation_snapshots::Any=nothing
    continuation_snapshot_limit::Int=8
    # Optional SHAC pathwise-gradient source. `:strict` uses the final
    # converged state; `:relaxed` replays the saved snapshot nearest
    # `gradient_vjp_mu` without changing the forward state.
    gradient_vjp_source::Symbol=:strict
    gradient_vjp_mu::T=0.0
    # Optional numerical refinement of a positive-mu VJP root. This never
    # replaces the strict forward state or relaxes its certificate.
    gradient_snapshot_refine::Bool=false
    gradient_snapshot_tolerance::T=1.0e-11
    gradient_snapshot_max_iter::Int=50
    freeze_active_set::Bool=false
    # Independent fixed-positive-barrier continuation ablation. Zero is the
    # production hard-contact path; positive values never relax strict
    # acceptance in callers.
    fixed_barrier::T=0.0
    fixed_barrier_rtol::T=1.0e-6
    fixed_barrier_btol::T=1.0e-6
    fixed_barrier_stages::Int=1
    fixed_barrier_decay::T=0.2
    fixed_barrier_kkt_damping::T=0.0
    action_homotopy_stages::Int=1
    action_homotopy_start::T=0.1
    action_trust_region_adaptive::Bool=false
    # Diagnostic/training ablation: use the same adaptive action candidates
    # but accept only the hard strict certificate.  The default remains false
    # so the historical fixed-barrier trust-region path is unchanged.
    action_trust_region_strict::Bool=false
    # Strict diagnostic only: after all positive action fractions fail, try
    # one absolute zero-torque candidate. It is accepted only with the same
    # hard certificate and is disabled by default.
    action_trust_region_zero_fallback::Bool=false
    action_trust_region_initial::T=0.1
    action_trust_region_min::T=1.0e-3
    action_trust_region_growth::T=1.5
    action_trust_region_shrink::T=0.5
    action_trust_region_max_attempts::Int=20
    action_trust_region_state_restoration::Bool=false
    action_trust_region_anchor_fractions::Any=(1.0, 0.75, 0.5, 0.25, 0.125, 0.0)
    # `:first_feasible` preserves the historical conservative anchor order;
    # `:max_fraction` evaluates every anchor and commits the largest certified
    # action for a motion-quality ablation.
    action_trust_region_anchor_selection::Symbol=:first_feasible
    action_delta_limit::T=Inf
    freeze_active_set_names::Any=nothing
    line_search_steps::Int=0
    verbose::Bool=false
end

"""Validate options at the solver boundary.

`Base.@kwdef` supplies the keyword constructors for `SolverOptions`.  Keeping
those constructors intact is important for serialized/legacy option values;
validation therefore happens when an option is actually used by the solver.
"""
function _validate_solver_options!(opts::SolverOptions{T}) where T
    line_search_mode = _solver_opt(opts, :line_search_mode, :legacy)
    line_search_mode in (:legacy, :paper) ||
        throw(ArgumentError("line_search_mode must be :legacy or :paper"))
    schedule = _solver_opt(opts, :continuation_schedule, :legacy)
    schedule in (:legacy, :paper) ||
        throw(ArgumentError("continuation_schedule must be :legacy or :paper"))
    acceptance = _solver_opt(opts, :forward_acceptance, :strict)
    acceptance in (:strict, :paper) ||
        throw(ArgumentError("forward_acceptance must be :strict or :paper"))
    κtol = convert(T, _solver_opt(opts, :continuation_kappa_tol, opts.btol))
    isfinite(κtol) && κtol > zero(T) ||
        throw(ArgumentError("continuation_kappa_tol must be finite and positive"))
    τmin = convert(T, _solver_opt(opts, :continuation_tau_min, 0.95))
    τmax = convert(T, _solver_opt(opts, :continuation_tau_max_soc, 0.99))
    isfinite(τmin) && zero(T) < τmin <= one(T) ||
        throw(ArgumentError("continuation_tau_min must be in (0,1]"))
    isfinite(τmax) && zero(T) < τmax <= one(T) ||
        throw(ArgumentError("continuation_tau_max_soc must be in (0,1]"))
    τmax >= τmin || throw(ArgumentError("continuation_tau_max_soc must be >= continuation_tau_min"))
    fixed_barrier = _solver_opt(opts, :fixed_barrier, zero(T))
    isfinite(fixed_barrier) && fixed_barrier >= zero(T) ||
        throw(ArgumentError("fixed_barrier must be finite and nonnegative"))
    if fixed_barrier > zero(T)
        for (name, value) in ((:fixed_barrier_rtol, _solver_opt(opts, :fixed_barrier_rtol, opts.rtol)),
                              (:fixed_barrier_btol, _solver_opt(opts, :fixed_barrier_btol, opts.btol)))
            isfinite(value) && value > zero(T) ||
                throw(ArgumentError("$name must be finite and positive in fixed-barrier mode"))
        end
        stages = _solver_opt(opts, :fixed_barrier_stages, 1)
        stages isa Integer && stages > 0 ||
            throw(ArgumentError("fixed_barrier_stages must be a positive integer"))
        decay = _solver_opt(opts, :fixed_barrier_decay, convert(T, 0.2))
        isfinite(decay) && zero(T) < decay < one(T) ||
            throw(ArgumentError("fixed_barrier_decay must be finite and in (0,1)"))
        damping = _solver_opt(opts, :fixed_barrier_kkt_damping, zero(T))
        isfinite(damping) && damping >= zero(T) ||
            throw(ArgumentError("fixed_barrier_kkt_damping must be finite and nonnegative"))
    end
    soc_fraction = _solver_opt(opts, :soc_step_fraction, zero(T))
    (iszero(soc_fraction) || (isfinite(soc_fraction) && zero(T) < soc_fraction <= one(T))) ||
        throw(ArgumentError("soc_step_fraction must be zero or in (0,1]"))
    scaling = _solver_opt(opts, :soc_scaling, :none)
    scaling in (:none, :nt) || throw(ArgumentError("soc_scaling must be :none or :nt"))
    isfinite(opts.gradient_vjp_mu) && opts.gradient_vjp_mu>=zero(T) ||
        throw(ArgumentError("gradient_vjp_mu must be finite and nonnegative"))
    isfinite(opts.gradient_snapshot_tolerance) && opts.gradient_snapshot_tolerance>zero(T) ||
        throw(ArgumentError("gradient_snapshot_tolerance must be finite and positive"))
    opts.gradient_snapshot_max_iter>0 || throw(ArgumentError("positive snapshot refinement budget required"))
    vjp_source = _solver_opt(opts, :gradient_vjp_source, :strict)
    if vjp_source == :auto
        if schedule == :paper
            opts.gradient_vjp_source = :relaxed
            iszero(opts.gradient_vjp_mu) && (opts.gradient_vjp_mu = κtol / 5)
            opts.continuation_snapshots === nothing && (opts.continuation_snapshots = Any[])
            vjp_source = :relaxed
        else
            opts.gradient_vjp_source = :strict
            vjp_source = :strict
        end
    end
    vjp_source in (:strict, :relaxed, :independent_relaxed) ||
        throw(ArgumentError("gradient_vjp_source must be :auto, :strict, :relaxed, or :independent_relaxed"))
    vjp_mu = _solver_opt(opts, :gradient_vjp_mu, zero(T))
    isfinite(vjp_mu) && vjp_mu >= zero(T) ||
        throw(ArgumentError("gradient_vjp_mu must be finite and nonnegative"))
    vjp_source in (:relaxed, :independent_relaxed) && vjp_mu > zero(T) ||
        vjp_source == :strict ||
        throw(ArgumentError("relaxed VJP modes require gradient_vjp_mu > 0"))
    anchor_selection = _solver_opt(opts, :action_trust_region_anchor_selection, :first_feasible)
    anchor_selection in (:first_feasible, :max_fraction) ||
        throw(ArgumentError("action_trust_region_anchor_selection must be :first_feasible or :max_fraction"))
    stages = _solver_opt(opts, :action_homotopy_stages, 1)
    stages isa Integer && stages > 0 ||
        throw(ArgumentError("action_homotopy_stages must be a positive integer"))
    start = _solver_opt(opts, :action_homotopy_start, convert(T, 0.1))
    isfinite(start) && zero(T) < start <= one(T) ||
        throw(ArgumentError("action_homotopy_start must be finite and in (0,1]"))
    fixed_barrier > zero(T) || stages == 1 ||
        throw(ArgumentError("action homotopy is currently restricted to fixed-barrier mode"))
    adaptive = _solver_opt(opts, :action_trust_region_adaptive, false)
    if adaptive
        strict_action = _solver_opt(opts, :action_trust_region_strict, false)
        fixed_barrier > zero(T) || strict_action ||
            throw(ArgumentError("adaptive action trust-region requires fixed barrier mode unless strict mode is enabled"))
        initial = _solver_opt(opts, :action_trust_region_initial, convert(T, 0.1))
        minimum = _solver_opt(opts, :action_trust_region_min, convert(T, 1.0e-3))
        growth = _solver_opt(opts, :action_trust_region_growth, convert(T, 1.5))
        shrink = _solver_opt(opts, :action_trust_region_shrink, convert(T, 0.5))
        attempts = _solver_opt(opts, :action_trust_region_max_attempts, 20)
        isfinite(initial) && zero(T) < initial <= one(T) || throw(ArgumentError("invalid action_trust_region_initial"))
        isfinite(minimum) && zero(T) < minimum <= initial || throw(ArgumentError("invalid action_trust_region_min"))
        isfinite(growth) && growth > one(T) || throw(ArgumentError("action_trust_region_growth must be > 1"))
        isfinite(shrink) && zero(T) < shrink < one(T) || throw(ArgumentError("action_trust_region_shrink must be in (0,1)"))
        attempts isa Integer && attempts > 0 || throw(ArgumentError("invalid action_trust_region_max_attempts"))
    end
    limit = _solver_opt(opts, :action_delta_limit, convert(T, Inf))
    (isinf(limit) && limit > 0) || (isfinite(limit) && limit > 0) ||
        throw(ArgumentError("action_delta_limit must be positive or Inf"))
    opts
end

function Base.show(io::IO, mime::MIME{Symbol("text/plain")}, options::SolverOptions)
    summary(io, options)
    println(io, "")
    println(io, " rtol:                 "*string(options.rtol))
    println(io, " btol:                 "*string(options.btol))
    println(io, " ls_scale:             "*string(options.ls_scale))
    println(io, " line_search_mode:     "*string(options.line_search_mode))
    println(io, " max_iter:             "*string(options.max_iter))
    println(io, " max_ls:               "*string(options.max_ls))
    println(io, " undercut:             "*string(options.undercut))
    println(io, " no_progress_max:      "*string(options.no_progress_max))
    println(io, " no_progress_undercut: "*string(options.no_progress_undercut))
    println(io, " continuation_schedule:"*string(options.continuation_schedule))
    println(io, " forward_acceptance:   "*string(options.forward_acceptance))
    println(io, " continuation_kappa_tol:"*string(options.continuation_kappa_tol))
    println(io, " continuation_tau_min: "*string(options.continuation_tau_min))
    println(io, " continuation_tau_max_soc:"*string(options.continuation_tau_max_soc))
    println(io, " filter_eta:           "*string(options.filter_eta))
    println(io, " filter_gamma:         "*string(options.filter_gamma))
    println(io, " restoration_factor:   "*string(options.restoration_factor))
    println(io, " restoration_mu_factor:"*string(options.restoration_mu_factor))
    println(io, " restoration_mu_decay: "*string(options.restoration_mu_decay))
    println(io, " restoration_mu_floor_factor:"*string(options.restoration_mu_floor_factor))
    println(io, " restoration_tau:      "*string(options.restoration_tau))
    println(io, " soc_step_fraction:    "*string(options.soc_step_fraction))
    println(io, " soc_scaling:          "*string(options.soc_scaling))
    println(io, " soc_scaling_diagnostic:"*string(options.soc_scaling_diagnostic))
    println(io, " restoration_btol_factor:"*string(options.restoration_btol_factor))
    println(io, " restoration_max_iter: "*string(options.restoration_max_iter))
    println(io, " restoration_max_attempts:"*string(options.restoration_max_attempts))
    println(io, " restoration_strategy: "*string(options.restoration_strategy))
    println(io, " restoration_interior_margin: "*string(options.restoration_interior_margin))
    println(io, " kkt_regularization:    "*string(options.kkt_regularization))
    println(io, " kkt_regularization_growth:"*string(options.kkt_regularization_growth))
    println(io, " kkt_regularization_max: "*string(options.kkt_regularization_max))
    println(io, " trace_active_set:      "*string(options.trace_active_set))
    println(io, " trace_store_newton_events:"*string(options.trace_store_newton_events))
    println(io, " freeze_active_set:    "*string(options.freeze_active_set))
    println(io, " warm_start:           "*string(options.warm_start))
    println(io, " warm_start_margin:    "*string(options.warm_start_margin))
    println(io, " warm_start_centering: "*string(options.warm_start_centering))
    println(io, " warm_start_max_iter:  "*string(options.warm_start_max_iter))
    println(io, " fixed_barrier:       "*string(options.fixed_barrier))
    println(io, " fixed_barrier_rtol:  "*string(options.fixed_barrier_rtol))
    println(io, " fixed_barrier_btol:  "*string(options.fixed_barrier_btol))
    println(io, " fixed_barrier_stages: "*string(options.fixed_barrier_stages))
    println(io, " fixed_barrier_decay:  "*string(options.fixed_barrier_decay))
    println(io, " fixed_barrier_kkt_damping: "*string(options.fixed_barrier_kkt_damping))
    println(io, " action_homotopy_stages: "*string(options.action_homotopy_stages))
    println(io, " action_homotopy_start: "*string(options.action_homotopy_start))
    println(io, " action_trust_region_adaptive: "*string(options.action_trust_region_adaptive))
    println(io, " action_trust_region_initial: "*string(options.action_trust_region_initial))
    println(io, " action_trust_region_min: "*string(options.action_trust_region_min))
    println(io, " action_trust_region_growth: "*string(options.action_trust_region_growth))
    println(io, " action_trust_region_shrink: "*string(options.action_trust_region_shrink))
    println(io, " action_trust_region_max_attempts: "*string(options.action_trust_region_max_attempts))
    println(io, " action_trust_region_state_restoration: "*string(options.action_trust_region_state_restoration))
    println(io, " action_trust_region_anchor_fractions: "*string(options.action_trust_region_anchor_fractions))
    println(io, " action_trust_region_anchor_selection: "*string(options.action_trust_region_anchor_selection))
    println(io, " action_delta_limit: "*string(options.action_delta_limit))
    println(io, " verbose:              "*string(options.verbose))
end

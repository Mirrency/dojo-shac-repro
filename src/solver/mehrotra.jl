"""
    mehrotra!(mechanism; opts)

    interior-point solver for simulation-step feasibility problem

    mechanism: Mechanism
    opts: SolverOptions
"""
function mehrotra!(mechanism::Mechanism{T}; opts=SolverOptions{T}()) where T
    _validate_solver_options!(opts)
    if _solver_opt(opts, :fixed_barrier, zero(T)) > zero(T)
        if _solver_opt(opts, :warm_start, false)
            opts.warm_start_max_iter>0 || throw(ArgumentError("positive warm start budget required"))
            initial=restoration_point(mechanism)
            warm_opts=SolverOptions{T}(; (name=>getfield(opts,name) for name in fieldnames(SolverOptions{T}))...)
            warm_opts.max_iter=min(opts.max_iter,opts.warm_start_max_iter)
            ok=false
            try
                if prepare_warm_start!(mechanism,opts;
                        barrier_mu=_solver_opt(opts,:fixed_barrier,zero(T)))
                    _solver_trace!(opts,(;phase=:warm_start,μ=mechanism.μ);mechanism)
                    _fixed_barrier_core!(mechanism;opts=warm_opts,prepared=true)
                    r=residual_violation(mechanism)
                    b=barrier_violation(mechanism)
                    ok=isfinite(r+b) && r<=_solver_opt(opts,:fixed_barrier_rtol,opts.rtol) &&
                        b<=_solver_opt(opts,:fixed_barrier_btol,opts.btol)
                    ok && return :success
                else
                    _solver_trace!(opts,(;phase=:warm_start_invalid))
                end
            catch err
                if err isa LinearAlgebra.SingularException || err isa DomainError
                    _solver_trace!(opts,(;phase=:warm_start_error,error=sprint(showerror,err)))
                else
                    rethrow()
                end
            finally
                !ok && restore_restoration_point!(mechanism,initial)
            end
            _solver_trace!(opts,(;phase=:warm_start_retry))
        end
        return _fixed_barrier_core!(mechanism; opts)
    end
    if _solver_opt(opts, :warm_start, false)
        opts.warm_start_max_iter>0 || throw(ArgumentError("positive warm start budget required"))
        initial=restoration_point(mechanism)
        warm_opts=SolverOptions{T}(; (name=>getfield(opts,name) for name in fieldnames(SolverOptions{T}))...)
        warm_opts.max_iter=min(opts.max_iter,opts.warm_start_max_iter)
        warm_opts.restoration_strategy=:legacy
        ok=false
        try
            if prepare_warm_start!(mechanism,opts)
                _solver_trace!(opts,(;phase=:warm_start,μ=mechanism.μ);mechanism)
                _mehrotra_core!(mechanism;opts=warm_opts,prepared=true)
                r=max(residual_violation(mechanism),warm_start_limit_residual(mechanism));b=bilinear_violation(mechanism)
                rtol_f, btol_f = _forward_certificate_tolerances(opts)
                ok=isfinite(r+b) && r<=rtol_f && b<=btol_f
                ok && return :success
            else
                _solver_trace!(opts,(;phase=:warm_start_invalid))
            end
        catch err
            # Numerical failures of the optional initial guess can retry cold;
            # programming errors and user interrupts must still propagate.
            if err isa LinearAlgebra.SingularException || err isa DomainError
                _solver_trace!(opts,(;phase=:warm_start_error,error=sprint(showerror,err)))
            else
                rethrow()
            end
        finally
            !ok && restore_restoration_point!(mechanism,initial)
        end
        _solver_trace!(opts,(;phase=:warm_start_retry))
    end
    _mehrotra_cold!(mechanism;opts)
end

function _mehrotra_cold!(mechanism::Mechanism{T};opts) where T
    strategy=_restoration_strategy(opts)
    strategy==:legacy_then_adaptive || return _mehrotra_core!(mechanism;opts)
    initial=restoration_point(mechanism)
    local_opts=SolverOptions{T}(; (name=>getfield(opts,name) for name in fieldnames(SolverOptions{T}))...)
    local_opts.restoration_strategy=:legacy
    first_status=_mehrotra_core!(mechanism;opts=local_opts)
    r=residual_violation(mechanism);b=bilinear_violation(mechanism)
    rtol_f, btol_f = _forward_certificate_tolerances(opts)
    if isfinite(r+b) && r<=rtol_f && b<=btol_f
        return first_status
    end
    # Retry the SAME input, from the original numerical state. Keeping the
    # successful legacy path avoids regressions from changing its trajectory.
    first_solution=restoration_point(mechanism)
    first_snapshots=opts.continuation_snapshots===nothing ? nothing : copy(opts.continuation_snapshots)
    restore_restoration_point!(mechanism,initial)
    _solver_trace!(opts,(;phase=:solver_retry,strategy=:adaptive,residual=r,bilinear=b))
    local_opts.restoration_strategy=:adaptive
    selected=false
    try
        status=_mehrotra_core!(mechanism;opts=local_opts)
        r=residual_violation(mechanism);b=bilinear_violation(mechanism)
        rtol_f, btol_f = _forward_certificate_tolerances(opts)
        selected=isfinite(r+b) && r<=rtol_f && b<=btol_f
        selected ? status : first_status
    finally
        !selected && restore_restoration_point!(mechanism,first_solution)
        if !selected && first_snapshots!==nothing
            empty!(opts.continuation_snapshots);append!(opts.continuation_snapshots,first_snapshots)
        end
    end
end

"""Solve the explicitly relaxed, fixed-positive-barrier model.

This path is an isolated training ablation.  It never changes the default
strict Mehrotra path and its success status is only a relaxed certificate;
callers can inspect `bilinear_violation` separately for the hard certificate.
"""
function _fixed_barrier_core!(mechanism::Mechanism{T}; opts, prepared=false) where T
    opts.continuation_snapshots===nothing || empty!(opts.continuation_snapshots)
    μinitial = convert(T, _solver_opt(opts, :fixed_barrier, zero(T)))
    μinitial > zero(T) || return _mehrotra_cold!(mechanism; opts)
    rtol = convert(T, _solver_opt(opts, :fixed_barrier_rtol, opts.rtol))
    btol = convert(T, _solver_opt(opts, :fixed_barrier_btol, opts.btol))
    stages = _solver_opt(opts, :fixed_barrier_stages, 1)
    decay = convert(T, _solver_opt(opts, :fixed_barrier_decay, convert(T, 0.2)))
    damping = convert(T, _solver_opt(opts, :fixed_barrier_kkt_damping, zero(T)))
    soc_fraction = convert(T, _solver_opt(opts, :soc_step_fraction, zero(T)))
    fixed_soc_tau = iszero(soc_fraction) ? convert(T, 0.99) : soc_fraction
    max_iter = opts.max_iter
    if !prepared
        reset!.(mechanism.contacts, scale=1.0)
        reset!.(mechanism.joints, scale=1.0)
        initialize!.(mechanism.contacts)
    end
    # Diagnostic-only interior lift.  The default margin is zero, so the
    # production fixed-barrier path is unchanged.  Applying it after the
    # optional warm start lets us test whether a boundary-near primal/dual
    # state, rather than the requested action, is the immediate trigger.
    interior_margin = _solver_opt(opts, :restoration_interior_margin, zero(T))
    interior_margin > zero(T) && restoration_interior!(mechanism, interior_margin)
    mechanism.μ = μinitial
    set_entries!(mechanism)
    status = :failed
    opts.verbose && solver_header()
    μstage = μinitial
    for stage in Base.OneTo(stages)
        mechanism.μ = μstage
        set_entries!(mechanism)
        rvio = residual_violation(mechanism)
        bvio = barrier_violation(mechanism)
        stage_status = :failed
        kkt_reg = max(convert(T, _solver_opt(opts, :kkt_regularization, zero(T))), damping)
        kkt_growth = _solver_opt(opts, :kkt_regularization_growth, 10.0)
        kkt_reg_max = max(convert(T, _solver_opt(opts, :kkt_regularization_max, convert(T, 1.0e-3))), kkt_reg)
        for n in Base.OneTo(max_iter)
            opts.verbose && solver_status(mechanism, 1.0, rvio, bvio, n, μstage, Inf)
            if isfinite(rvio + bvio) && rvio <= rtol && bvio <= btol
                opts.continuation_snapshots === nothing ||
                    _capture_continuation_snapshot!(opts, mechanism;
                        phase=:fixed_barrier_newton, iteration=n-1, stage,
                        residual=rvio, barrier=bvio)
                stage_status = :success
                break
            end
            mechanism.μ = μstage
            set_entries!(mechanism)
            pull_residual!(mechanism)
            nt_transforms = _solver_opt(opts, :soc_scaling, :none) == :nt ?
                _apply_nt_scaling!(mechanism) : Dict{Int,Matrix}()
            kkt_regularization = _factorize_kkt!(mechanism, opts; regularization=kkt_reg)
            _restore_nt_direction!(mechanism, nt_transforms)
            α = cone_line_search!(mechanism; τort=0.99, τsoc=fixed_soc_tau, opts=opts)
            rvio_before, bvio_before = rvio, bvio
            rvio_, bvio_ = line_search!(mechanism, α, rvio, bvio, opts)
            accepted = hasproperty(opts, :line_search_steps) ? opts.line_search_steps < opts.max_ls : true
            update!.(mechanism.bodies)
            update!.(mechanism.joints)
            update!.(mechanism.contacts)
            set_entries!(mechanism)
            rvio = residual_violation(mechanism)
            bvio = barrier_violation(mechanism)
            strict_b = bilinear_violation(mechanism)
            _solver_trace!(opts, (; phase=:fixed_barrier_newton, stage, iteration=n,
                μ=μstage, residual_before=rvio_before, barrier_before=bvio_before,
                residual_after=rvio, barrier_after=bvio,
                residual=rvio, bilinear=bvio, relaxed_residual=rvio,
                relaxed_barrier=bvio, strict_bilinear=strict_b,
                strict_full_comp=strict_b, merit=max(rvio / rtol, bvio / btol), α,
                soc_step_fraction=fixed_soc_tau, interior_margin,
                soc_scaling=_solver_opt(opts, :soc_scaling, :none),
                soc_scaling_applied=!isempty(nt_transforms),
                kkt_regularization,
                backtracks=hasproperty(opts, :line_search_steps) ? opts.line_search_steps : -1,
                accepted); mechanism=mechanism)
            _capture_continuation_snapshot!(opts, mechanism;
                phase=:fixed_barrier_newton, iteration=n, stage=stage, μ=μstage,
                residual=rvio, bilinear=strict_b, barrier=bvio)
            stalled = !accepted || !(rvio < rvio_before || bvio < bvio_before)
            if kkt_reg > 0
                kkt_reg = _next_kkt_regularization(kkt_reg, kkt_growth, kkt_reg_max;
                    stalled)
            end
        end
        if stage_status != :success
            status = :failed
            break
        end
        _solver_trace!(opts, (; phase=:fixed_barrier_stage, stage, μ=μstage,
            residual=rvio, barrier=bvio, converged=true,
            next_mu=stage < stages ? μstage * decay : μstage,
            kkt_damping=damping); mechanism=mechanism)
        μstage *= decay
        status = :success
    end
    # Keep the last converged fixed μ model in the mechanism for relaxed replay.
    # The hard certificate is intentionally not substituted for this status.
    mechanism.μ = status == :success ? μstage / decay : μstage
    set_entries!(mechanism)
    status
end

function _mehrotra_core!(mechanism::Mechanism{T}; opts=SolverOptions{T}(), prepared=false) where T
    opts.continuation_snapshots===nothing || empty!(opts.continuation_snapshots)
    if !prepared
	reset!.(mechanism.contacts, scale=1.0) # resets the values of s and γ to the scaled neutral vector; TODO: solver option
	reset!.(mechanism.joints,   scale=1.0) # cold-start only
    end

	status = :failed
    mechanism.μ = 0.0
	μtarget = 0.0
    no_progress = 0
    restoration_cooldown = 0
    restoration_attempts = 0
    undercut = opts.undercut
    paper_schedule = _solver_opt(opts, :continuation_schedule, :legacy) == :paper
    soc_fraction = convert(T, _solver_opt(opts, :soc_step_fraction, zero(T)))
    strict_soc_tau = iszero(soc_fraction) ? convert(T, 0.95) : soc_fraction
    α = 1.0
    kkt_reg = _solver_opt(opts, :kkt_regularization, zero(T))
    kkt_growth = _solver_opt(opts, :kkt_regularization_growth, 10.0)
    kkt_reg_max = _solver_opt(opts, :kkt_regularization_max, convert(T, 1.0e-3))

	!prepared && initialize!.(mechanism.contacts)
    set_entries!(mechanism) # compute the residual

    bvio = bilinear_violation(mechanism) # does not require to apply set_entries!
    rvio = residual_violation(mechanism) # does not require to apply set_entries!
    
	opts.verbose && solver_header()
    for n = Base.OneTo(opts.max_iter)
        restoration_cooldown = max(restoration_cooldown - 1, 0)
        opts.verbose && solver_status(mechanism, α, rvio, bvio, n, μtarget, undercut)

        _continuation_stopping(opts, rvio, bvio) && (status=:success; break)
		(n == opts.max_iter) && (opts.verbose && (@warn "failed mehrotra"))

        # The affine predictor uses zero barrier, including cached residuals
        # left by the preceding corrector iteration.
		mechanism.μ = 0.0
		set_entries!(mechanism)
		pull_residual!(mechanism)               # store the residual inside mechanism.residual_entries
        kkt_regularization = _factorize_kkt!(mechanism, opts; regularization=kkt_reg)

		# Algorithm 2 uses an unrestricted cone fraction for the affine
		# predictor (the corrector receives τmin/τmaxsoc below).  Keep the
		# historical conservative affine fraction in the legacy path.
        affine_tau_ort = paper_schedule ? one(T) : convert(T, 0.95)
        affine_tau_soc = paper_schedule ? one(T) : strict_soc_tau
		αaff = cone_line_search!(mechanism;
            τort=affine_tau_ort, τsoc=affine_tau_soc, opts=opts)
		ν, νaff = centering!(mechanism, αaff)
		σcentering = clamp(νaff / (ν + 1e-20), 0.0, 1.0)^3

		# corrected search direction.  In paper mode this is exactly Algorithm 2:
		# κ=max(σμ,κtol/5), with cone fractions derived from the same violation
		# values.  The legacy branch retains the historical undercut heuristic.
        continuation = nothing
        if paper_schedule
            continuation = _continuation_parameters(opts, ν, νaff, rvio, bvio)
            μtarget = continuation.kappa_target
        else
		    μtarget = max(σcentering * ν, opts.btol / undercut)
        end
		mechanism.μ = μtarget
        if paper_schedule
            # Algorithm 2 solves -Rbar^-1*r(w;theta,kappa). The upstream
            # implementation additionally subtracts the affine quadratic
            # product; retain that Mehrotra enhancement only in legacy mode.
            paper_corrector_residual!(mechanism)
        else
            correction!(mechanism)
        end

		push_residual!(mechanism)               # cache residual + correction
        ldu_backsubstitution!(mechanism.system) # solve system

		trace_tau_ort = nothing
        trace_tau_soc = nothing
		if paper_schedule
            trace_tau_ort = continuation.tau_ort
            trace_tau_soc = continuation.tau_soc
            α = cone_line_search!(mechanism;
                τort=continuation.tau_ort, τsoc=continuation.tau_soc, opts=opts)
        else
            τ = max(strict_soc_tau, 1 - max(rvio, bvio)^2)
            trace_tau_ort = τ
            trace_tau_soc = min(τ, strict_soc_tau)
            α = cone_line_search!(mechanism; τort=τ, τsoc=min(τ, strict_soc_tau), opts=opts)
        end # uses system.vector_entries which holds the corrected search direction

		# steps taken without making progress
		rvio_before, bvio_before = rvio, bvio
		rvio_, bvio_ = line_search!(mechanism, α, rvio, bvio, opts)

        # evaluate progress
		made_progress = (!(rvio_ < opts.rtol) && (rvio_ < 0.8rvio)) || (!(bvio_ < opts.btol) && (bvio_ < 0.8bvio)) # we only care when progress is made while the tolerance is not met
		made_progress ? no_progress = max(no_progress - 1, 0) : no_progress += 1
        # A positive regularization is diagnostic/opt-in.  Increase it only
        # after a stalled line search and relax it again after progress.  The
        # zero default remains exactly unregularized.
        if kkt_reg > 0
            stalled = !made_progress ||
                (hasproperty(opts, :line_search_steps) && opts.line_search_steps >= opts.max_ls)
            kkt_reg = _next_kkt_regularization(kkt_reg, kkt_growth, kkt_reg_max;
                stalled)
        end
		rvio, bvio = rvio_, bvio_
		max_rest_attempts = _solver_opt(opts, :restoration_max_attempts, 5)
		trigger_restoration = no_progress >= opts.no_progress_max && restoration_cooldown == 0 && restoration_attempts < max_rest_attempts
		trigger_restoration && (undercut *= opts.no_progress_undercut)

		# update solution
        update!.(mechanism.bodies)
        update!.(mechanism.joints)
        update!.(mechanism.contacts)

		# recompute Jacobian and residual
        set_entries!(mechanism)

		_solver_trace!(opts, (; phase=:corrector, iteration=n, μ=μtarget,
			residual_before=rvio_before, bilinear_before=bvio_before,
			residual_after=rvio_, bilinear_after=bvio_,
			merit=max(rvio_ / opts.rtol, bvio_ / opts.btol), α,
			continuation_schedule=_solver_opt(opts, :continuation_schedule, :legacy),
			mu=ν, mu_aff=νaff, sigma=σcentering,
			kappa_floor=paper_schedule ?
				_solver_opt(opts, :continuation_kappa_tol, opts.btol) / 5 :
				opts.btol / undercut,
			tau_aff_ort=affine_tau_ort, tau_aff_soc=affine_tau_soc,
			tau_ort=trace_tau_ort, tau_soc=trace_tau_soc,
			kkt_regularization,
			backtracks=hasproperty(opts, :line_search_steps) ? opts.line_search_steps : -1,
			restoration=trigger_restoration); mechanism=mechanism)
		_capture_continuation_snapshot!(opts, mechanism;
		    phase=:strict_corrector, iteration=n, stage=0, μ=μtarget,
		    residual=rvio_, bilinear=bvio_)
		if trigger_restoration
			μfactor = _solver_opt(opts, :restoration_mu_factor, 10.0)
			restfactor = _solver_opt(opts, :restoration_factor, 0.10)
			μrestore = max(μfactor * opts.btol,
				restfactor * max(bvio_, opts.btol))
			# If a restoration path stalls, retry from the rolled-back point with
			# a different barrier continuation.  Different active sets can require
			# either faster or slower continuation; the retry schedule therefore
			# probes both directions instead of repeating one path.
			base_decay = _solver_opt(opts, :restoration_mu_decay, 0.5)
			decay_schedule = (base_decay,
				clamp(0.8 * base_decay, 0.20, 0.95),
				clamp(1.6 * base_decay, 0.20, 0.95),
				clamp(0.64 * base_decay, 0.20, 0.95),
				clamp(1.9 * base_decay, 0.20, 0.95))
			attempt_decay = decay_schedule[min(restoration_attempts + 1, length(decay_schedule))]
			restored = feasibility_restoration!(mechanism; opts, μrestore,
				μdecay=attempt_decay)
			_solver_trace!(opts, (; phase=:restoration, iteration=n, μ=μrestore,
				residual=residual_violation(mechanism),
				bilinear=bilinear_violation(mechanism), restored); mechanism=mechanism)
			if restored
				# Restoration changes the primal/dual state.  Refresh the values
				# used by the outer loop before the next line-search; otherwise it
				# compares candidates against the pre-restoration violation.
				set_entries!(mechanism)
				rvio = residual_violation(mechanism)
				bvio = bilinear_violation(mechanism)
				restoration_cooldown = _solver_opt(opts, :restoration_max_iter, 20)
				restoration_attempts = 0
			else
				restoration_attempts += 1
				set_entries!(mechanism)
				rvio = residual_violation(mechanism)
				bvio = bilinear_violation(mechanism)
			end
			no_progress = 0
		end
    end

    # Never return the relaxed restoration residual as the solver certificate.
    # Rebuild the strict μ=0 residual before the caller inspects violations.
    if status != :success
        mechanism.μ = 0.0
        set_entries!(mechanism)
    end
    return status
end

function _solver_trace!(opts, event; mechanism=nothing)
    hasproperty(opts, :trace) || return nothing
    if opts.trace !== nothing
        if event.phase in (:corrector,:restoration_newton,:adaptive_newton)
            r=hasproperty(event,:residual) ? event.residual : event.residual_after
            b=hasproperty(event,:bilinear) ? event.bilinear : event.bilinear_after
            accepted=hasproperty(event,:accepted) ? event.accepted : event.backtracks<opts.max_ls
            event=merge(event,(residual=r,bilinear=b,
                alpha_effective=accepted ? event.α*2.0^(-event.backtracks) : 0.0))
        end
        if mechanism !== nothing && _solver_opt(opts, :trace_active_set, false)
            tol = _solver_opt(opts, :trace_active_set_tol, opts.rtol)
            event = merge(event, (active_set=_active_set_signature(mechanism; tol),))
        end
        push!(opts.trace, event)
    end
    nothing
end

"""Return the central-path parameters prescribed by Dojo paper Algorithm 2.

The paper computes the average complementarity ``μ`` and its affine-predictor
counterpart ``μ_aff`` using the cone degree, then sets
``σ = clip(μ_aff / μ, 0, 1)^3`` and targets
``κ = max(σ * μ, κtol / 5)``.  Keeping this calculation in one small helper
also makes the schedule independently testable without constructing a full
mechanism.
"""
function _continuation_parameters(opts, μ, μaff, rvio, κvio)
    schedule = _solver_opt(opts, :continuation_schedule, :legacy)
    schedule == :paper || throw(ArgumentError("_continuation_parameters requires continuation_schedule=:paper"))
    T = promote_type(typeof(μ), typeof(μaff), typeof(rvio), typeof(κvio))
    tiny = eps(T)
    ratio = μaff / max(μ, tiny)
    σ = clamp(ratio, zero(T), one(T))^3
    κtol = convert(T, _solver_opt(opts, :continuation_kappa_tol, opts.btol))
    κtarget = max(σ * μ, κtol / convert(T, 5))
    τmin = convert(T, _solver_opt(opts, :continuation_tau_min, 0.95))
    τmaxsoc = convert(T, _solver_opt(opts, :continuation_tau_max_soc, 0.99))
    τort = max(τmin, one(T) - max(rvio, κvio)^2)
    τsoc = min(τmaxsoc, τort)
    (; sigma=σ, kappa_target=κtarget, tau_ort=τort, tau_soc=τsoc)
end

"""Stopping certificate for the selected continuation schedule."""
function _continuation_stopping(opts, rvio, κvio)
    schedule = _solver_opt(opts, :continuation_schedule, :legacy)
    κtol = schedule == :paper ?
        _solver_opt(opts, :continuation_kappa_tol, opts.btol) : opts.btol
    rvio < opts.rtol && κvio < κtol
end

"""Return the residual/complementarity tolerances for forward acceptance."""
function _forward_certificate_tolerances(opts)
    acceptance = _solver_opt(opts, :forward_acceptance, :strict)
    acceptance == :paper && return (opts.rtol,
        _solver_opt(opts, :continuation_kappa_tol, opts.btol))
    acceptance == :strict && return (opts.rtol, opts.btol)
    throw(ArgumentError("forward_acceptance must be :strict or :paper"))
end

"""Save a bounded copy of an accepted primal/dual continuation point.

Snapshots are opt-in through `SolverOptions.continuation_snapshots`; the
default `nothing` path is allocation-free. The stored restoration point is
independent of the solver's mutable matrices, so it can safely be replayed
after the solve to evaluate a VJP at the corresponding positive barrier.
"""
function _capture_continuation_snapshot!(opts, mechanism;
        phase=:continuation, iteration=0, stage=0, μ=mechanism.μ,
        residual=residual_violation(mechanism), bilinear=bilinear_violation(mechanism),
        barrier=barrier_violation(mechanism), rtol=nothing, btol=nothing)
    snapshots = _solver_opt(opts, :continuation_snapshots, nothing)
    snapshots === nothing && return nothing
    snapshots isa AbstractVector || throw(ArgumentError("continuation_snapshots must be an AbstractVector or nothing"))
    limit = _solver_opt(opts, :continuation_snapshot_limit, 8)
    limit isa Integer && limit >= 0 || throw(ArgumentError("continuation_snapshot_limit must be nonnegative"))
    iszero(limit) && return nothing
    inputs = [(deepcopy(j.translational.input), deepcopy(j.rotational.input))
        for j in mechanism.joints]
    rtol = something(rtol, phase == :fixed_barrier_newton ?
        _solver_opt(opts, :fixed_barrier_rtol, opts.rtol) : opts.rtol)
    btol = something(btol, phase == :fixed_barrier_newton ?
        _solver_opt(opts, :fixed_barrier_btol, opts.btol) : opts.btol)
    converged=isfinite(residual + barrier) && residual <= rtol && barrier <= btol
    target=_solver_opt(opts, :gradient_vjp_mu, zero(μ))
    priority(s)=(!s.converged, target>0 && s.μ>0 ? abs(log(s.μ/target)) : -s.iteration)
    candidate=(;μ,iteration,converged)
    # Do not fill the bounded buffer with early, unconverged Newton points
    # and silently lose the roots reached later in continuation.
    replace_index=isempty(snapshots) ? 0 : argmax(priority.(snapshots))
    length(snapshots)>=limit && priority(candidate)>priority(snapshots[replace_index]) && return nothing
    snapshot=(; phase, iteration, stage, μ=μ, residual=residual,
        bilinear=bilinear, barrier=barrier, state=restoration_point(mechanism),
        inputs, physical_state=copy(get_maximal_state(mechanism)),
        applied_impulses=[(copy(b.state.JF2),copy(b.state.Jτ2)) for b in mechanism.bodies],
        timestep=mechanism.timestep, rtol, btol, converged)
    length(snapshots)<limit ? push!(snapshots,snapshot) : (snapshots[replace_index]=snapshot)
    nothing
end

_solver_opt(opts, name::Symbol, default) = hasproperty(opts, name) ? getproperty(opts, name) : default

"""Return a compact contact/joint active-set snapshot for solver diagnostics."""
function _active_set_signature(mechanism::Mechanism; tol=1.0e-6)
    # A primal slack of O(sqrt(μ)) is the useful transition scale for a
    # barrier method.  Using only `γ > tol` would mark every regularized
    # contact active, even when its gap is macroscopic.
    threshold = max(100 * tol, sqrt(max(abs(mechanism.μ), eps(Float64))))
    parts = String[]
    for contact in mechanism.contacts
        s = contact.impulses_dual[2]
        γ = contact.impulses[2]
        margin = length(s) > 1 ? s[1] - norm(s[2:end]) : NaN
        comp = maximum(abs, complementarity(mechanism, contact))
        push!(parts, "C[" * string(contact.name) * "] gap=" * string(s[1]) *
            " impulse=" * string(γ[1]) * " cone_margin=" * string(margin) *
            " comp=" * string(comp) * " gap_active=" *
            string(s[1] <= threshold) * " dual_active=" *
            string(γ[1] >= threshold))
    end
    for joint in mechanism.joints
        for (label, block, index) in (("t", joint.translational, 1), ("r", joint.rotational, 2))
            λ = joint.impulses[2][joint_impulse_index(joint, index)]
            s, γ = split_impulses(block, λ)
            isempty(s) && continue
            comp = maximum(abs, s .* γ)
            push!(parts, "J[" * string(joint.name) * "/" * label * "] smin=" *
                string(minimum(s)) * " gmax=" * string(maximum(γ)) *
                " comp=" * string(comp) * " gap_active=" *
                string(any(s .<= threshold)) * " dual_active=" *
                string(any(γ .>= threshold)))
        end
    end
    join(parts, " | ")
end

function _active_set_labels(mechanism::Mechanism; tol=1.0e-6)
    threshold = max(100 * tol, sqrt(max(abs(mechanism.μ), eps(Float64))))
    labels = Dict{String,Bool}()
    for contact in mechanism.contacts
        s = contact.impulses_dual[2]
        labels["contact:" * string(contact.name)] = s[1] <= threshold
    end
    for joint in mechanism.joints
        for (label, block, index) in (("t", joint.translational, 1), ("r", joint.rotational, 2))
            λ = joint.impulses[2][joint_impulse_index(joint, index)]
            s, _ = split_impulses(block, λ)
            isempty(s) || (labels["joint:" * string(joint.name) * "/" * label] = any(s .<= threshold))
        end
    end
    labels
end

function _active_set_compatible(base, candidate, names)
    selected = names === nothing ? keys(base) : names
    for name in selected
        key = String(name)
        haskey(base, key) && get(candidate, key, base[key]) == base[key] || return false
    end
    true
end

"""Run a bounded fixed-barrier Newton phase after repeated line-search stalls."""
function feasibility_restoration!(mechanism::Mechanism{T}; opts=SolverOptions{T}(),
        μrestore::T, μdecay=nothing) where T
    if _restoration_strategy(opts)==:adaptive
        return adaptive_feasibility_restoration!(mechanism;opts,μrestore,μdecay)
    end
    rest_btol = max(opts.btol, _solver_opt(opts, :restoration_btol_factor, 10.0) * opts.btol)
    max_rest_iter = _solver_opt(opts, :restoration_max_iter, 20)
    μdecay = clamp(something(μdecay, _solver_opt(opts, :restoration_mu_decay, 0.5)), 0.05, 0.95)
    # Keep the restoration barrier strictly positive, but do not let it
    # become smaller than the equality tolerance scale while this phase is
    # still trying to recover feasibility.
    μfloor = max(eps(T), opts.rtol * _solver_opt(opts, :restoration_mu_floor_factor, 0.001))
    τrestore = clamp(_solver_opt(opts, :restoration_tau, 0.99), 0.90, 0.9999)
    backup_states = [deepcopy(b.state) for b in mechanism.bodies]
    backup_joint_impulses = [deepcopy(j.impulses) for j in mechanism.joints]
    backup_contact_impulses = [(deepcopy(c.impulses), deepcopy(c.impulses_dual)) for c in mechanism.contacts]
    backup_mu = mechanism.μ
    restored = false
    saved_btol = opts.btol
    saved_max_ls = opts.max_ls
    try
        opts.btol = rest_btol
        # Very small cone-feasible steps are common at an active-set kink;
        # restoration gets a longer backtracking budget than normal Newton.
        opts.max_ls = max(opts.max_ls, 30)
        for k in 1:max_rest_iter
            # Continuation: solve first with a positive barrier near the
            # current complementarity scale, then lower it geometrically so
            # the restored point is close to the normal μ=0 solve.
            mechanism.μ = max(μfloor, μrestore * μdecay^(k - 1))
            set_entries!(mechanism)
            pull_residual!(mechanism)
            rvio = residual_violation(mechanism)
            bvio = bilinear_violation(mechanism)
            # Restoration can return directly to the outer stopping test;
            # corrector-only capture otherwise loses every root on this path.
            # Use the original certificate, not the temporary rest_btol.
            opts.continuation_snapshots === nothing ||
                _capture_continuation_snapshot!(opts, mechanism;
                    phase=:restoration_snapshot, iteration=k-1,
                    residual=rvio, bilinear=bvio, btol=saved_btol)
            if rvio < opts.rtol && bvio < rest_btol
                restored = true
                return true
            end
            kkt_regularization = _factorize_kkt!(mechanism, opts)
            α = cone_line_search!(mechanism; τort=τrestore, τsoc=τrestore, opts=opts)
            rvio_before, bvio_before = rvio, bvio
            line_search!(mechanism, α, rvio_before, bvio_before, opts)
            update!.(mechanism.bodies)
            update!.(mechanism.joints)
            update!.(mechanism.contacts)
            set_entries!(mechanism)
            rvio_after = residual_violation(mechanism)
            bvio_after = bilinear_violation(mechanism)
            rvio, bvio = rvio_after, bvio_after
            opts.continuation_snapshots === nothing ||
                _capture_continuation_snapshot!(opts, mechanism;
                    phase=:restoration_snapshot, iteration=k,
                    residual=rvio_after, bilinear=bvio_after, btol=saved_btol)
            _solver_trace!(opts, (; phase=:restoration_newton, iteration=k,
                μ=mechanism.μ, residual_before=rvio_before, bilinear_before=bvio_before,
                residual_after=rvio_after, bilinear_after=bvio_after,
                backtracks=hasproperty(opts, :line_search_steps) ? opts.line_search_steps : -1,
                α, kkt_regularization,
                merit=max(rvio_after / opts.rtol, bvio_after / rest_btol),
                restoration=true); mechanism=mechanism)
        end
        set_entries!(mechanism)
        restored = residual_violation(mechanism) < opts.rtol && bilinear_violation(mechanism) < rest_btol
        restored
    finally
        opts.btol = saved_btol
        opts.max_ls = saved_max_ls
        if !restored
            for (b, s) in zip(mechanism.bodies, backup_states); b.state = s; end
            for (j, impulses) in zip(mechanism.joints, backup_joint_impulses); j.impulses = impulses; end
            for (c, saved) in zip(mechanism.contacts, backup_contact_impulses)
                c.impulses = saved[1]; c.impulses_dual = saved[2]
            end
            mechanism.μ = backup_mu
            set_entries!(mechanism)
        end
    end
end

function solver_status(mechanism::Mechanism, α, rvio, bvio, n, μtarget, undercut)
    fv = full_vector(mechanism.system)
    Δvar = norm(fv, Inf)
    fM = full_matrix(mechanism.system)
    fΔ = fM \ fv
    Δalt = norm(fΔ, Inf)
    res = norm(fv, Inf)
	println(
        n,
        "   ", scn(bvio, digits=0),
        "   ", scn(rvio, digits=0),
        "   ", scn(α, digits=0),
        "   ", scn(μtarget, digits=0),
        "   ", scn(res, digits=0),
        "   ", scn(Δvar, digits=0),
        # "   ucut", scn(undercut),
        )
end

function solver_header()
	println("                                                 ")
	println("n    bvio    rvio     α       μ     |res|∞   |Δ|∞")
	println("–––––––––––––––––––––––––––––––––––––––––––––––––")
end


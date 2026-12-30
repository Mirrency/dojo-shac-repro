function line_search!(mechanism::Mechanism, α, rvio, bvio, opts)
    # The production path uses a normalized merit/filter and restores the
    # base point when no candidate improves it.  Paper mode intentionally uses
    # Algorithm 2's weaker violation-OR rule: one monitored violation may rise
    # while the other falls.
    scale = 0
    system = mechanism.system
    paper_mode = _solver_opt(opts, :line_search_mode, :legacy) == :paper ||
        _solver_opt(opts, :continuation_schedule, :legacy) == :paper
    β = _solver_opt(opts, :ls_scale, 0.5)
    merit(r, b) = max(r / _solver_rtol(opts), b / _solver_btol(opts))
    base_merit = merit(rvio, bvio)
    freeze_active_set = _solver_opt(opts, :freeze_active_set, false)
    active_set_base = freeze_active_set ? _active_set_labels(mechanism;
        tol=_solver_opt(opts, :trace_active_set_tol, opts.rtol)) : nothing
    active_set_names = _solver_opt(opts, :freeze_active_set_names, nothing)
    hasproperty(opts, :line_search_steps) && (opts.line_search_steps = 0)
    for n = Base.OneTo(opts.max_ls)
        trial_α = paper_mode ? α * β^scale : α
        trial_scale = paper_mode ? 0 : scale
        for contact in mechanism.contacts
            candidate_step!(trial_α, contact, get_entry(system, contact.id), trial_scale)
        end
        for joint in mechanism.joints
            candidate_step!(trial_α, joint, get_entry(system, joint.id), trial_scale)
        end
        candidate_valid=true
        for body in mechanism.bodies
            ωmax = paper_mode ? Inf : 3.9 / mechanism.timestep^2
            if paper_mode && _solver_opt(opts,:continuation_schedule,:legacy)==:paper
                d=get_entry(system,body.id).value
                ω=paper_orientation_candidate(body.state.q2,body.state.ωsol[1],
                    d[SA[4,5,6]],mechanism.timestep,trial_α)
                if ω===nothing
                    candidate_valid=false
                else
                    body.state.vsol[2]=body.state.vsol[1]+trial_α*d[SA[1,2,3]]
                    body.state.ωsol[2]=ω
                end
            else
                candidate_step!(trial_α, mechanism, body, get_entry(system, body.id), trial_scale,
                    ωmax=ωmax, verbose=opts.verbose)
            end
            if !paper_mode && dot(body.state.ωsol[2], body.state.ωsol[2]) > 3.91 / mechanism.timestep^2
                error("Excessive angular velocity. Body-ID: $(string(body.name)) " * string(body.id) * ", ω: " * string(body.state.ωsol[2]) * ".")
            end
        end

        rvio_cand = candidate_valid ? residual_violation(mechanism) : Inf
        bvio_cand = candidate_valid ? _solver_bilinear_violation(mechanism, opts) : Inf
        candidate_merit = merit(rvio_cand, bvio_cand)
        mode_ok = active_set_base === nothing || _active_set_compatible(
            active_set_base,
            _active_set_labels(mechanism; tol=_solver_opt(opts, :trace_active_set_tol, opts.rtol)),
            active_set_names)

        # Require an actual improvement in the normalized combined merit, or
        # use a bounded filter step: one violation may increase by at most
        # filter_gamma when the other decreases by filter_eta.  This handles
        # active-set kinks without accepting a step that worsens both terms.
        # Old serialized SolverOptions do not contain the new filter fields.
        # Keep those checkpoints runnable with the conservative defaults.
        η = hasproperty(opts, :filter_eta) ? opts.filter_eta : 1.0e-4
        γ = hasproperty(opts, :filter_gamma) ? opts.filter_gamma : 0.10
        filter_step = (rvio_cand <= (1 - η) * rvio && bvio_cand <= (1 + γ) * bvio) ||
                      (bvio_cand <= (1 - η) * bvio && rvio_cand <= (1 + γ) * rvio)
        candidate_ok = if paper_mode
            isfinite(candidate_merit) &&
                _paper_line_search_accepts(rvio_cand, bvio_cand, rvio, bvio)
        else
            mode_ok && isfinite(candidate_merit) &&
                (candidate_merit < base_merit || filter_step)
        end
        if hasproperty(opts, :trace) && opts.trace !== nothing
            finite_merit = isfinite(candidate_merit)
            reason = candidate_ok ? :accepted :
                !finite_merit ? :nonfinite_merit :
                paper_mode ? :paper_violation_not_reduced :
                !mode_ok ? :active_set_incompatible :
                (candidate_merit >= base_merit && !filter_step) ? :merit_not_improved :
                :rejected
            _solver_trace!(opts, (; phase=:line_search_candidate, scale,
                base_residual=rvio, base_barrier=bvio, base_merit,
                candidate_residual=rvio_cand, candidate_barrier=bvio_cand,
                candidate_merit, candidate_alpha_effective=candidate_ok ?
                    (paper_mode ? trial_α : α / (2^scale)) : zero(α), filter_step,
                line_search_mode=paper_mode ? :paper : :legacy,
                active_set_compatible=mode_ok, accepted=candidate_ok,
                rejection_reason=reason); mechanism=mechanism)
        end
        if candidate_ok
            hasproperty(opts, :line_search_steps) && (opts.line_search_steps = scale)
            return rvio_cand, bvio_cand
        end
        scale += 1
    end

    # All candidates were rejected.  α=0 restores the Newton point because
    # candidate_step! computes each variable from its pre-step value.
    for contact in mechanism.contacts
        candidate_step!(0.0, contact, get_entry(system, contact.id), 0)
    end
    for joint in mechanism.joints
        candidate_step!(0.0, joint, get_entry(system, joint.id), 0)
    end
    for body in mechanism.bodies
        candidate_step!(0.0, mechanism, body, get_entry(system, body.id), 0;
            ωmax=paper_mode ? Inf : 3.9 / mechanism.timestep^2, verbose=opts.verbose)
    end
    hasproperty(opts, :line_search_steps) && (opts.line_search_steps = opts.max_ls)
    return rvio, bvio
end

"""Paper Algorithm 2's violation-OR line-search acceptance rule."""
function _paper_line_search_accepts(rvio_candidate, κvio_candidate, rvio_base, κvio_base)
    all(isfinite, (rvio_candidate, κvio_candidate, rvio_base, κvio_base)) || return false
    rvio_candidate <= rvio_base || κvio_candidate <= κvio_base
end

_solver_bilinear_violation(mechanism, opts) =
    _solver_opt(opts, :fixed_barrier, zero(typeof(mechanism.μ))) > 0 ?
        barrier_violation(mechanism) : bilinear_violation(mechanism)
_solver_rtol(opts) = _solver_opt(opts, :fixed_barrier, 0.0) > 0 ?
    _solver_opt(opts, :fixed_barrier_rtol, opts.rtol) : opts.rtol
_solver_btol(opts) = _solver_opt(opts, :fixed_barrier, 0.0) > 0 ?
    _solver_opt(opts, :fixed_barrier_btol, opts.btol) : opts.btol

function cone_line_search!(mechanism::Mechanism;
    τort::T=0.95,
    τsoc::T=0.95,
    opts=nothing) where T

    system = mechanism.system

    α = 1.0
    for (constraint_index, contact) in enumerate(mechanism.contacts)
        α_before = α
        entry = get_entry(system, contact.id)
        if _solver_opt(opts, :continuation_schedule, :legacy)==:paper && contact.model isa NonlinearContact
            α = cone_line_search!(α, mechanism, contact, entry, τort, τsoc;
                soc_step=paper_soc_step_length)
        else
            α = cone_line_search!(α, mechanism, contact, entry, τort, τsoc)
        end
        _trace_cone_constraint!(opts, mechanism, contact, entry, α_before, α, τort, τsoc;
            constraint_index=constraint_index)
    end
    for (constraint_index, joint) in enumerate(mechanism.joints)
        α_before = α
        entry = get_entry(system, joint.id)
        α = cone_line_search!(α, mechanism, joint, entry, τort, τsoc)
        _trace_cone_constraint!(opts, mechanism, joint, entry, α_before, α, τort, τsoc;
            constraint_index=constraint_index)
    end

    return α
end

_trace_cone_constraint!(::Nothing, args...) = nothing

function _soc_scaling_trace_fields(opts)
    (; soc_scaling=_solver_opt(opts, :soc_scaling, :none),
       soc_scaling_valid=false, soc_scaling_reason=:disabled,
       primal_soc_eigenvalue_max=NaN, primal_soc_eigenvalue_min=NaN,
       dual_soc_eigenvalue_max=NaN, dual_soc_eigenvalue_min=NaN,
       scaled_primal_soc_margin=NaN, scaled_dual_soc_margin=NaN,
       scaled_primal_soc_margin_direction=NaN,
       scaled_dual_soc_margin_direction=NaN,
       scaled_centrality_residual=NaN, soc_scaling_condition=NaN)
end

_soc_scaling_trace_fields(opts, cst, entry) = _soc_scaling_trace_fields(opts)

function _soc_scaling_trace_fields(opts,
        contact::ContactConstraint{T,N,Nc,Cs,N½}, entry::Entry) where
        {T,N,Nc,Cs<:NonlinearContact{T,N},N½}
    mode = _solver_opt(opts, :soc_scaling, :none)
    enabled = mode == :nt || _solver_opt(opts, :soc_scaling_diagnostic, false)
    enabled || return _soc_scaling_trace_fields(opts)
    s = contact.impulses_dual[2][SA[2,3,4]]
    γ = contact.impulses[2][SA[2,3,4]]
    nt = soc_nt_scaling(s, γ; margin=convert(T, _solver_opt(opts, :warm_start_margin, 0.0)))
    nt.valid || return merge(_soc_scaling_trace_fields(opts),
        (;soc_scaling_valid=false, soc_scaling_reason=nt.reason))
    Δs = entry.value[SUnitRange(1,N½)][SA[2,3,4]]
    Δγ = entry.value[SUnitRange(N½+1,2*N½)][SA[2,3,4]]
    scaled_s = nt.scaled_primal; scaled_γ = nt.scaled_dual
    scaled_Δs = nt.W * Δs; scaled_Δγ = nt.W_inv * Δγ
    margin_dir(x, dx) = begin
        r = norm(x[2:3])
        r > eps(T) ? dx[1] - dot(x[2:3], dx[2:3]) / r : dx[1]
    end
    λs = nt.primal_eigenvalues; λγ = nt.dual_eigenvalues
    merge(_soc_scaling_trace_fields(opts),
        (;soc_scaling_valid=true, soc_scaling_reason=:ok,
          primal_soc_eigenvalue_max=λs[1], primal_soc_eigenvalue_min=λs[2],
          dual_soc_eigenvalue_max=λγ[1], dual_soc_eigenvalue_min=λγ[2],
          scaled_primal_soc_margin=scaled_s[1]-norm(scaled_s[2:3]),
          scaled_dual_soc_margin=scaled_γ[1]-norm(scaled_γ[2:3]),
          scaled_primal_soc_margin_direction=margin_dir(scaled_s,scaled_Δs),
          scaled_dual_soc_margin_direction=margin_dir(scaled_γ,scaled_Δγ),
          scaled_centrality_residual=norm(scaled_s-scaled_γ),
          soc_scaling_condition=nt.condition_estimate))
end

function _trace_cone_constraint!(opts, mechanism, cst, entry, α_before, α_after,
        τort, τsoc; constraint_index=0)
    hasproperty(opts, :trace) && opts.trace !== nothing || return nothing
    d = _cone_constraint_diagnostics(cst, entry, τort, τsoc)
    local_residual_norm = NaN; local_complementarity_norm = NaN
    kkt_block_norm = NaN; kkt_rhs_norm = NaN
    kkt_direction_norm = NaN; complementarity_linearized_norm = NaN
    complementarity_kkt_error_norm = NaN
    try
        local_residual_norm = norm(Dojo.constraint(mechanism, cst))
        comp = Dojo.complementarityμ(mechanism, cst)
        local_complementarity_norm = norm(comp)
        diagonal = get_entry(mechanism.system, cst.id, cst.id).value
        kkt_block_norm = norm(diagonal)
        kkt_rhs_norm = norm(mechanism.residual_entries[cst.id].value)
        kkt_direction_norm = norm(entry.value)
        ncomp = length(comp)
        comp_linearized = diagonal[1:ncomp, :] * entry.value
        complementarity_linearized_norm = norm(comp_linearized)
        complementarity_kkt_error_norm = norm(comp_linearized + comp)
    catch
        # Diagnostics must never change solver behavior if a legacy mechanism
        # does not expose one of these optional local entries.
    end
    scaling_fields = _soc_scaling_trace_fields(opts, cst, entry)
    _solver_trace!(opts, merge((; phase=:cone_step_constraint,
        constraint_kind=d.constraint_kind, constraint_index, constraint_name=string(cst.name),
        block=d.block, alpha_before=α_before, alpha_after=α_after,
        alpha_limit=d.alpha_limit, limit_source=d.limit_source,
        limit_component=d.limit_component, local_residual_norm,
        local_complementarity_norm, kkt_block_norm, kkt_rhs_norm,
        kkt_direction_norm, complementarity_linearized_norm,
        complementarity_kkt_error_norm), d, scaling_fields); mechanism=mechanism)
    nothing
end

function _positive_orthant_detail(λ, Δ; τ)
    α = 1.0; index = 0
    for i in eachindex(λ)
        if Δ[i] < 0
            candidate = -τ * λ[i] / Δ[i]
            if candidate < α
                α = candidate; index = i
            end
        end
    end
    (;alpha=α, index, slack_min=isempty(λ) ? NaN : minimum(λ))
end

function _cone_constraint_diagnostics(contact::ContactConstraint{T,N,Nc,Cs,N½},
        entry::Entry, τort, τsoc) where {T,N,Nc,Cs<:Union{ImpactContact{T,N},LinearContact{T,N}},N½}
    s = contact.impulses_dual[2]; γ = contact.impulses[2]
    Δs = entry.value[SUnitRange(1,N½)]; Δγ = entry.value[SUnitRange(N½+1,2*N½)]
    ps = _positive_orthant_detail(s, Δs; τ=τort)
    pg = _positive_orthant_detail(γ, Δγ; τ=τort)
    vals=(ps.alpha,pg.alpha); i=argmin(vals); lim=vals[i]
    (;constraint_kind=:contact,block=:orthant,alpha_limit=lim,
      limit_source=i==1 ? :primal_slack : :dual_slack,
      limit_component=i==1 ? ps.index : pg.index,
      primal_orthant_alpha=ps.alpha,dual_orthant_alpha=pg.alpha,
      primal_soc_alpha=NaN,dual_soc_alpha=NaN,
      primal_slack_min=ps.slack_min,dual_slack_min=pg.slack_min,
      primal_soc_margin=NaN,dual_soc_margin=NaN,
      primal_soc_margin_direction=NaN,dual_soc_margin_direction=NaN,
      primal_soc_direction=NaN,dual_soc_direction=NaN)
end

function _cone_constraint_diagnostics(contact::ContactConstraint{T,N,Nc,Cs,N½},
        entry::Entry, τort, τsoc) where {T,N,Nc,Cs<:NonlinearContact{T,N},N½}
    s = contact.impulses_dual[2]; γ = contact.impulses[2]
    Δs = entry.value[SUnitRange(1,N½)]; Δγ = entry.value[SUnitRange(N½+1,2*N½)]
    ps = _positive_orthant_detail(SVector(s[1]), SVector(Δs[1]); τ=τort)
    pg = _positive_orthant_detail(SVector(γ[1]), SVector(Δγ[1]); τ=τort)
    psc = second_order_cone_step_length(s[SA[2;3;4]], Δs[SA[2;3;4]]; τ=τsoc)
    gsc = second_order_cone_step_length(γ[SA[2;3;4]], Δγ[SA[2;3;4]]; τ=τsoc)
    vals=(ps.alpha,pg.alpha,psc,gsc); i=argmin(vals); lim=vals[i]
    sources=(:primal_slack,:dual_slack,:primal_soc_boundary,:dual_soc_boundary)
    q=s[SA[2;3;4]]; dq=Δs[SA[2;3;4]]
    g=γ[SA[2;3;4]]; dg=Δγ[SA[2;3;4]]
    pnorm=norm(q[2:3]); dnorm=norm(g[2:3])
    pdir=pnorm > eps(T) ? dq[1] - dot(q[2:3],dq[2:3])/pnorm : dq[1]
    gdir=dnorm > eps(T) ? dg[1] - dot(g[2:3],dg[2:3])/dnorm : dg[1]
    (;constraint_kind=:contact,block=:soc,alpha_limit=lim,
      limit_source=sources[i],limit_component=i<=2 ? (i==1 ? ps.index : pg.index) : 0,
      primal_orthant_alpha=ps.alpha,dual_orthant_alpha=pg.alpha,
      primal_soc_alpha=psc,dual_soc_alpha=gsc,
      primal_slack_min=s[1],dual_slack_min=γ[1],
      primal_soc_margin=s[2]-norm(s[3:4]),dual_soc_margin=γ[2]-norm(γ[3:4]),
      primal_soc_margin_direction=pdir,dual_soc_margin_direction=gdir,
      primal_soc_direction=collect(dq),dual_soc_direction=collect(dg))
end

function _cone_constraint_diagnostics(joint::JointConstraint, entry::Entry, τort, τsoc)
    vals=Float64[]; labels=Symbol[]; indices=Int[]; slackmins=Float64[]; dualmins=Float64[]
    for (blockname, block, idx) in ((:translational,joint.translational,1),(:rotational,joint.rotational,2))
        s,γ=split_impulses(block,joint.impulses[2][joint_impulse_index(joint,idx)])
        Δs,Δγ=split_impulses(block,entry.value[joint_impulse_index(joint,idx)])
        ps=_positive_orthant_detail(s,Δs;τ=τort); pg=_positive_orthant_detail(γ,Δγ;τ=τort)
        push!(vals,ps.alpha);push!(labels,Symbol(blockname,:_primal_slack));push!(indices,ps.index)
        push!(vals,pg.alpha);push!(labels,Symbol(blockname,:_dual_slack));push!(indices,pg.index)
        push!(slackmins, isempty(s) ? NaN : minimum(s));push!(dualmins, isempty(γ) ? NaN : minimum(γ))
    end
    i=argmin(vals)
    (;constraint_kind=:joint,block=:joint,alpha_limit=vals[i],limit_source=labels[i],
      limit_component=indices[i],primal_orthant_alpha=minimum(vals[1:2:end]),
      dual_orthant_alpha=minimum(vals[2:2:end]),primal_soc_alpha=NaN,
      dual_soc_alpha=NaN,primal_slack_min=minimum(slackmins),
      dual_slack_min=minimum(dualmins),primal_soc_margin=NaN,dual_soc_margin=NaN,
      primal_soc_margin_direction=NaN,dual_soc_margin_direction=NaN,
      primal_soc_direction=NaN,dual_soc_direction=NaN)
end

function cone_line_search!(α, mechanism, contact::ContactConstraint{T,N,Nc,Cs,N½},
        vector_entry::Entry, τort, τsoc; soc_step=second_order_cone_step_length) where {T,N,Nc,Cs<:NonlinearContact{T,N},N½}

    s = contact.impulses_dual[2]
    γ = contact.impulses[2]
    Δs = vector_entry.value[SUnitRange(1,N½)]
    Δγ = vector_entry.value[SUnitRange(N½+1,2*N½)]
    αs_ort = positive_orthant_step_length(s[SA[1]], Δs[SA[1]], τ = τort)
    αγ_ort = positive_orthant_step_length(γ[SA[1]], Δγ[SA[1]], τ = τort)
    αs_soc = soc_step(s[SA[2;3;4]], Δs[SA[2;3;4]]; τ = τsoc)
    αγ_soc = soc_step(γ[SA[2;3;4]], Δγ[SA[2;3;4]]; τ = τsoc)

    return min(α, αs_soc, αγ_soc, αs_ort, αγ_ort)
end

function cone_line_search!(α, mechanism, contact::ContactConstraint{T,N,Nc,Cs,N½},
        vector_entry::Entry, τort, τsoc) where {T,N,Nc,Cs<:Union{ImpactContact{T,N},LinearContact{T,N}},N½}

    s = contact.impulses_dual[2]
    γ = contact.impulses[2]
    Δs = vector_entry.value[SUnitRange(1,N½)]
    Δγ = vector_entry.value[SUnitRange(N½+1,2*N½)]


    αs_ort = positive_orthant_step_length(s, Δs, τ = τort)
    αγ_ort = positive_orthant_step_length(γ, Δγ, τ = τort)

    return min(α, αs_ort, αγ_ort)
end

function cone_line_search!(α, mechanism, joint::JointConstraint{T,N,Nc},
        vector_entry::Entry, τort, τsoc) where {T,N,Nc}

    
    s, γ = split_impulses(joint.translational, joint.impulses[2][joint_impulse_index(joint,1)])
    Δs, Δγ = split_impulses(joint.translational,  vector_entry.value[joint_impulse_index(joint,1)])
    αs_ort = positive_orthant_step_length(s, Δs, τ = τort)
    αγ_ort = positive_orthant_step_length(γ, Δγ, τ = τort)
    α = min(α, αs_ort, αγ_ort)

    s, γ = split_impulses(joint.rotational, joint.impulses[2][joint_impulse_index(joint,2)])
    Δs, Δγ = split_impulses(joint.rotational,  vector_entry.value[joint_impulse_index(joint,2)])
    αs_ort = positive_orthant_step_length(s, Δs, τ = τort)
    αγ_ort = positive_orthant_step_length(γ, Δγ, τ = τort)
    α = min(α, αs_ort, αγ_ort)

    return α
end

function positive_orthant_step_length(λ::AbstractVector{T}, Δ::AbstractVector{T};
    τ::T = 0.99) where T

    α = 1.0
    for i in eachindex(λ)
        if Δ[i] < 0 # safer
            α = min(α, - τ * λ[i] / Δ[i])
        end
    end

    return α
end

"""Analytic SOC boundary from paper Eqs. (42–46), with fraction-to-boundary τ.

Normalize first to preserve scale invariance. τ multiplies the boundary step,
as in the author's implementation; scaling the direction by τ would instead
step OUT of the cone. Boundary/non-interior starting points are rejected.
"""
function paper_soc_step_length(λ::AbstractVector{T}, Δ::AbstractVector{T};τ::T=T(.99)) where T
    zero(T)<τ<=one(T) || throw(ArgumentError("cone fraction must be in (0,1]"))
    all(isfinite,λ) && all(isfinite,Δ) || throw(DomainError("nonfinite cone direction"))
    scale=max(maximum(abs,λ),maximum(abs,Δ))
    iszero(scale) && return one(T)
    x=λ/scale;d=Δ/scale;v=x[2:end];dv=d[2:end]
    margin=x[1]-norm(v)
    margin>0 || return zero(T)
    ν=margin*(x[1]+norm(v));root=sqrt(ν)
    ζ=x[1]*d[1]-dot(v,dv)
    ρ0=ζ/ν
    ρv=dv/root-((ρ0+d[1]/root)/(x[1]+root))*v
    boundary_inverse=norm(ρv)-ρ0
    boundary_inverse>0 ? min(one(T),τ/boundary_inverse) : one(T)
end

function second_order_cone_step_length(λ::AbstractVector{T}, Δ::AbstractVector{T};
        τ::T=0.99, ϵ::T=1e-14) where T
    # The former absolute determinant epsilon changed the cone at small scales
    # and permitted slightly exterior iterates. Bracket the actual cone boundary
    # instead. Keep the epsilon keyword for source compatibility only.
    zero(T)<τ<=one(T) || throw(ArgumentError("cone fraction must be in (0,1]"))
    all(isfinite,λ) && all(isfinite,Δ) || throw(DomainError("nonfinite cone direction"))
    λ[1]>=norm(λ[SUnitRange(2,end)]) || return zero(T)
    scale=max(maximum(abs,λ),maximum(abs,Δ))
    iszero(scale) && return one(T)
    x=λ/scale;d=Δ/scale
    feasible(a)=(x[1]+a*d[1]>=norm(x[SUnitRange(2,end)]+a*d[SUnitRange(2,end)]))
    lo=zero(T);hi=one(T)/τ
    feasible(hi) && return one(T)
    for _ in 1:64
        mid=(lo+hi)/2
        (mid==lo || mid==hi) && break
        if feasible(mid);lo=mid;else;hi=mid;end
    end
    min(one(T),τ*lo)
end

"""Paper Eq. (48) in the existing velocity storage chart.

Map the velocity Newton direction into the tangent at q+, apply the unit
quaternion retraction, then recover ω from q2⁻¹q+. Returning nothing requests
backtracking when the retraction or the integrator's positive-scalar chart
would be left; no angular-velocity clipping is performed.
"""
function paper_orientation_candidate(q2,ω,dω,dt,α)
    iszero(α) && return ω
    q=next_orientation(q2,ω,dt)
    ψ=α*(LVᵀmat(q)'*rotational_integrator_jacobian_velocity(q2,ω,dt))*dω
    n=dot(ψ,ψ)
    isfinite(n) && n<1 || return nothing
    trial=q*Quaternion(sqrt(1-n),ψ...)
    relative=inv(q2)*trial
    v=vector(relative)
    v[1]>0 || return nothing
    2/dt*v[SA[2,3,4]]
end

function candidate_step!(α, mechanism::Mechanism, body::Body, vector_entry::Entry, scale; 
    ωmax = Inf, verbose=true)
    body.state.vsol[2] = body.state.vsol[1] + 1 / (2^scale) * α * vector_entry.value[SA[1; 2; 3]]
    body.state.ωsol[2] = body.state.ωsol[1] + 1 / (2^scale) * α * vector_entry.value[SA[4; 5; 6]]
    ω = body.state.ωsol[2]
    ωdot = dot(ω, ω)
    if ωdot > ωmax
        verbose && println("clipping ", scale, scn((ωdot - ωmax) / ωmax), " ", scn(ωdot), " ", scn(ωmax), " ", body.name)
        body.state.ωsol[2] *= ωmax / ωdot # this is overkill, but works better than sqrt(ωmax/ωdot)
    end
    return
end

function candidate_step!(α, joint::JointConstraint, vector_entry::Entry, scale)
    joint.impulses[2] = joint.impulses[1] + 1.0 / (2^scale) * α * vector_entry.value
    return
end

function candidate_step!(α::T, contact::ContactConstraint{T,N,Nc,Cs,N½}, vector_entry::Entry, scale) where {T,N,Nc,Cs,N½}
    contact.impulses_dual[2] = contact.impulses_dual[1] + 1 / (2^scale) * α * vector_entry.value[SVector{N½,Int64}(1:N½)]
    contact.impulses[2] = contact.impulses[1] + 1 / (2^scale) * α * vector_entry.value[SVector{N½,Int64}(N½+1:N)]
    return
end

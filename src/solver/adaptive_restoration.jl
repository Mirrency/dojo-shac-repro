# Stage-converged barrier continuation. This changes numerical search only;
# acceptance is always tested using original residual and complementarity.
function _restoration_strategy(opts)
    strategy=_solver_opt(opts,:restoration_strategy,:legacy)
    strategy in (:legacy,:adaptive,:legacy_then_adaptive) || throw(ArgumentError("unknown restoration strategy"))
    strategy
end

restoration_point(m)=(states=deepcopy([b.state for b in m.bodies]),
    joints=deepcopy([j.impulses for j in m.joints]),
    contacts=deepcopy([(c.impulses,c.impulses_dual) for c in m.contacts]),mu=m.μ)
function restore_restoration_point!(m,p)
    for (b,s) in zip(m.bodies,p.states);b.state=deepcopy(s);end
    for (j,s) in zip(m.joints,p.joints);j.impulses=deepcopy(s);end
    for (c,(g,s)) in zip(m.contacts,p.contacts);c.impulses=deepcopy(g);c.impulses_dual=deepcopy(s);end
    m.μ=p.mu
    set_entries!(m)
    # `set_entries!` rebuilds physical blocks but the LDU solver caches
    # diagonal inverses separately.  A restored candidate must invalidate
    # those caches or a later Newton solve can reuse an inverse from a
    # different anchor state.
    reset_inverse_diagonals!(m.system)
    nothing
end
function restoration_interior!(m,delta)
    isfinite(delta)&&delta>0 || throw(ArgumentError("positive finite interior margin required"))
    for c in m.contacts
        for slots in (c.impulses,c.impulses_dual)
            v=collect(slots[2])
            if c.model isa NonlinearContact
                v[1]=max(v[1],delta)
                v[2]=max(v[2],norm(v[3:4])+delta)
            else
                v.=max.(v,delta)
            end
            slots[1]=v;slots[2]=v
        end
    end
    for j in m.joints
        v=collect(j.impulses[2])
        for (idx,el) in enumerate((j.translational,j.rotational))
            inds=joint_impulse_index(j,idx);nb=limits_length(el)
            for k in 1:2nb;v[inds[k]]=max(v[inds[k]],delta);end
        end
        j.impulses[1]=v;j.impulses[2]=v
    end
    set_entries!(m);nothing
end
function central_violation(m)
    v=0.
    for c in m.contacts;v=max(v,maximum(abs,complementarityμ(m,c)));end
    for j in m.joints
        c=complementarity(m,j)
        isempty(c)|| (v=max(v,maximum(abs,c.-m.μ)))
    end
    v
end
function restoration_stage_merit(m,opts)
    max(residual_violation(m)/opts.rtol,central_violation(m)/max(opts.rtol,.1m.μ))
end
function restoration_stage_step!(m,opts)
    set_entries!(m)
    kkt_regularization = _factorize_kkt!(m, opts)
    tau=_solver_opt(opts,:restoration_tau,.99)
    alpha=cone_line_search!(m;τort=tau,τsoc=tau,opts=opts);base=restoration_stage_merit(m,opts)
    frozen=_solver_opt(opts,:freeze_active_set,false) ? _active_set_labels(m;tol=opts.rtol) : nothing
    accepted=false;backtracks=30
    for scale in 0:29
        for c in m.contacts;candidate_step!(alpha,c,get_entry(m.system,c.id),scale);end
        for j in m.joints;candidate_step!(alpha,j,get_entry(m.system,j.id),scale);end
        for b in m.bodies;candidate_step!(alpha,m,b,get_entry(m.system,b.id),scale;ωmax=3.9/m.timestep^2,verbose=false);end
        candidate=restoration_stage_merit(m,opts)
        mode_ok=frozen===nothing || _active_set_compatible(frozen,_active_set_labels(m;tol=opts.rtol),_solver_opt(opts,:freeze_active_set_names,nothing))
        if mode_ok && isfinite(candidate) && candidate<base
            accepted=true;backtracks=scale;break
        end
    end
    if !accepted
        for c in m.contacts;candidate_step!(0.,c,get_entry(m.system,c.id),0);end
        for j in m.joints;candidate_step!(0.,j,get_entry(m.system,j.id),0);end
        for b in m.bodies;candidate_step!(0.,m,b,get_entry(m.system,b.id),0;ωmax=Inf,verbose=false);end
    end
    update!.(m.bodies);update!.(m.joints);update!.(m.contacts);set_entries!(m)
    (;accepted,alpha,backtracks,kkt_regularization)
end
function adaptive_feasibility_restoration!(m;opts,μrestore,μdecay=nothing)
    original=restoration_point(m);success=false
    isfinite(μrestore) && μrestore>0 || throw(ArgumentError("positive restoration barrier required"))
    try
        margin=_solver_opt(opts,:restoration_interior_margin,0.)
        margin>0 && restoration_interior!(m,margin)
        decay=clamp(something(μdecay,_solver_opt(opts,:restoration_mu_decay,.5)),.05,.95);mu=μrestore;previous=nothing;retries=0
        for stage in 1:_solver_opt(opts,:restoration_max_stages,12)
            m.μ=mu;set_entries!(m);converged=false
            for k in 1:_solver_opt(opts,:restoration_stage_max_iter,40)
                if restoration_stage_merit(m,opts)<=1
                    converged=true;break
                end
                info=restoration_stage_step!(m,opts)
                _solver_trace!(opts,(;phase=:adaptive_newton,stage,iteration=k,μ=mu,
                    residual=residual_violation(m),bilinear=bilinear_violation(m),
                    central=central_violation(m),merit=restoration_stage_merit(m,opts),
                    α=info.alpha,backtracks=info.backtracks,accepted=info.accepted,
                    kkt_regularization=info.kkt_regularization);mechanism=m)
                !info.accepted && break
            end
            converged |= restoration_stage_merit(m,opts)<=1
            # Adaptive stage tolerances can be looser than the VJP root
            # certificate. Capture the actual positive-mu state and let the
            # regular snapshot certificate decide whether it is admissible.
            opts.continuation_snapshots === nothing ||
                _capture_continuation_snapshot!(opts,m;
                    phase=:adaptive_restoration_snapshot,stage)
            _solver_trace!(opts,(;phase=:adaptive_stage,stage,μ=mu,converged,
                residual=residual_violation(m),bilinear=bilinear_violation(m)))
            if converged
                if residual_violation(m)<=opts.rtol && bilinear_violation(m)<=opts.btol
                    success=true;return true
                end
                previous=restoration_point(m);mu=max(opts.rtol*.001,mu*decay);retries=0
            elseif previous!==nothing && retries<3
                restore_restoration_point!(m,previous);decay=sqrt(decay);mu=previous.mu*decay;retries+=1
            else
                break
            end
        end
        false
    finally
        !success && restore_restoration_point!(m,original)
    end
end

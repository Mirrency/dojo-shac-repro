"""Prepare a previous solution without changing configuration, velocity or inputs.

Project scalar cones and friction SOCs strictly inside, then convexly blend each
positive dual with μ times the Jordan inverse of its slack. Equality multipliers
are retained. This is an initial guess only; normal acceptance is unchanged.
"""
function prepare_warm_start!(m,opts; barrier_mu=nothing)
    delta=opts.warm_start_margin;beta=opts.warm_start_centering
    isfinite(delta)&&delta>0 || throw(ArgumentError("positive finite warm margin required"))
    isfinite(beta)&&0<=beta<=1 || throw(ArgumentError("warm centering must be in [0,1]"))
    all(j->all(isfinite,j.impulses[2]),m.joints) || return false
    all(c->all(isfinite,c.impulses[2])&&all(isfinite,c.impulses_dual[2]),m.contacts) || return false
    all(b->all(isfinite,b.state.vsol[2])&&all(isfinite,b.state.ωsol[2]),m.bodies) || return false
    restoration_interior!(m,delta)
    mu=barrier_mu === nothing ? opts.btol*0.1 : barrier_mu
    isfinite(mu) && mu>0 || throw(ArgumentError("warm-start barrier must be positive"))
    for c in m.contacts
        s=c.impulses_dual[2];g=collect(c.impulses[2]);target=collect(mu./s)
        if c.model isa NonlinearContact
            # Stable determinant of the strictly interior SOC slack.
            radius=norm(s[3:4]);det=(s[2]-radius)*(s[2]+radius)
            target[2:4].=mu.*[s[2],-s[3],-s[4]]./det
        end
        g.=(1-beta).*g.+beta.*target
        all(isfinite,g) || return false
        c.impulses[1]=g;c.impulses[2]=g
    end
    for j in m.joints
        v=collect(j.impulses[2])
        for (idx,el) in enumerate((j.translational,j.rotational))
            ids=joint_impulse_index(j,idx);n=limits_length(el)
            for k in 1:n
                v[ids[n+k]]=(1-beta)*v[ids[n+k]]+beta*mu/v[ids[k]]
            end
        end
        all(isfinite,v) || return false
        j.impulses[1]=v;j.impulses[2]=v
    end
    for b in m.bodies
        b.state.vsol[1]=b.state.vsol[2];b.state.ωsol[1]=b.state.ωsol[2]
    end
    m.μ=mu;set_entries!(m)
    true
end

"""Write heterogeneous solver events as quoted CSV, including Newton and final certificates."""
function write_solver_trace(path,events)
    fields=(:phase,:substep,:iteration,:stage,:μ,:residual,:bilinear,:full_residual,
        :full_comp,:merit,:α,:alpha_effective,:backtracks,:active_set,
        :scale,:base_residual,:base_barrier,:base_merit,
        :candidate_residual,:candidate_barrier,:candidate_merit,
        :candidate_alpha_effective,:filter_step,:active_set_compatible,
        :rejection_reason,
        :constraint_kind,:constraint_index,:constraint_name,:block,:alpha_before,:alpha_after,
        :alpha_limit,:limit_source,:limit_component,
        :local_residual_norm,:local_complementarity_norm,:kkt_block_norm,:kkt_rhs_norm,
        :kkt_direction_norm,:complementarity_linearized_norm,
        :complementarity_kkt_error_norm,
        :primal_orthant_alpha,:dual_orthant_alpha,:primal_soc_alpha,
        :dual_soc_alpha,:primal_slack_min,:dual_slack_min,
        :primal_soc_margin,:dual_soc_margin,:primal_soc_margin_direction,
        :dual_soc_margin_direction,:primal_soc_direction,:dual_soc_direction,
        :active_set_before,:active_set_after,:slack_before,:dual_before,
        :slack_after,:dual_after,:active_set_changed,:active_set_near_switch,
        :vjp_valid,:vjp_clamp_valid,:vjp_active_set_valid,:vjp_reason,
        :gradient_vjp_source,:gradient_vjp_mu,:gradient_vjp_snapshot_mu,
        :gradient_vjp_snapshot_converged,:gradient_vjp_snapshot_residual,
        :gradient_vjp_snapshot_barrier,:gradient_vjp_same_physical_step,:gradient_skipped,
        :accepted,:status)
    cell(x)="\""*replace(string(x),"\""=>"\"\"")*"\""
    open(path,"w") do io
        println(io,join(string.(fields),","))
        for e in events
            println(io,join((cell(hasproperty(e,k) ? getproperty(e,k) : "") for k in fields),","))
        end
    end
    path
end

# The stock equality metric omits joint-limit slack equations. Check these too
# before returning a warm solution, so the adapter need not reject it afterward.
function warm_start_limit_residual(m)
    violation=0.0
    for j in m.joints
        r=constraint(m,j)
        for (idx,el) in enumerate((j.translational,j.rotational))
            n=limits_length(el);ids=joint_impulse_index(j,idx)
            for k in n+1:2n
                violation=max(violation,abs(r[ids[k]]))
            end
        end
    end
    violation
end

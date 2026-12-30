function residual_violation(mechanism::Mechanism)
    violation = 0.0
    for joint in mechanism.joints
        violation = max(violation, joint_residual_violation(mechanism, joint))
    end
    for body in mechanism.bodies
        res = constraint(mechanism, body)
        violation = max(violation, norm(res, Inf))
    end
    for contact in mechanism.contacts
        violation = max(violation, contact_residual_violation(mechanism, contact))
    end
    return violation
end

function joint_residual_violation(mechanism, joint)
    res = constraint(mechanism, joint)
    
    joint_t = joint.translational
    Nλ = joint_length(joint_t)
    Nb = limits_length(joint_t)
    # The first Nb entries are complementarity equations.  The remaining
    # entries include both the joint-limit slack equations and the ordinary
    # joint equalities; all of them belong to the equality certificate.
    subres = res[SUnitRange(Nb+1,2*Nb+Nλ)]
    violation = norm(subres, Inf)

    shift = impulses_length(joint_t)
    joint_r = joint.rotational
    Nλ = joint_length(joint_r)
    Nb = limits_length(joint_r)
    subres = res[SUnitRange(shift+Nb+1,shift+2Nb+Nλ)]
    violation = max(violation, norm(subres, Inf))

    return violation
end

"""Complete equality residual, including joint-limit slack equations.

Historically `residual_violation` omitted the limit-slack rows and only
checked the unconstrained joint equalities.  Keeping this named entry point
allows certificates and diagnostics to state explicitly that the full
constraint residual is being checked.
"""
complete_residual_violation(mechanism::Mechanism) = residual_violation(mechanism)

function contact_residual_violation(mechanism, contact)
    res = constraint(mechanism, contact)
    violation = norm(res, Inf)

    return violation
end

function bilinear_violation(mechanism::Mechanism)
    violation = 0.0
    for joint in mechanism.joints
        violation = max(violation, joint_bilinear_violation(mechanism, joint))
    end
    for contact in mechanism.contacts
        violation = max(violation, contact_bilinear_violation(mechanism, contact))
    end
    return violation
end

"""Maximum complementarity residual for a fixed positive barrier.

This is deliberately separate from `bilinear_violation`: the latter is the
hard-contact (μ=0) certificate used by production.  In fixed-barrier mode
the relaxed model targets `complementarity == μ * e`, while callers must
still report the hard certificate independently.
"""
function barrier_violation(mechanism::Mechanism)
    μ = mechanism.μ
    isfinite(μ) && μ >= 0 || return Inf
    violation = 0.0
    for joint in mechanism.joints
        comp = complementarity(mechanism, joint)
        isempty(comp) || (violation = max(violation, maximum(abs, comp .- μ)))
    end
    for contact in mechanism.contacts
        comp = complementarityμ(mechanism, contact)
        isempty(comp) || (violation = max(violation, maximum(abs, comp)))
    end
    violation
end

function joint_bilinear_violation(mechanism, joint)
    comp = complementarity(mechanism, joint)
    violation = norm(comp, Inf)

    return violation
end

function contact_bilinear_violation(mechanism, contact)
    comp = complementarity(mechanism, contact)
    violation = norm(comp, Inf)

    return violation
end

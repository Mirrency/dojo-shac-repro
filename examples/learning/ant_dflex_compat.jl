#=Policy/task adapter; Dojo core dynamics and contact method remain unchanged.=#
using Dojo, DojoEnvironments, LinearAlgebra, ForwardDiff

# Optional diagnostic/veto hook. It can NEVER authorize a failed certificate.
# Hooks must record the original certificate, not alter the mechanism/solver.
const ANT_TRANSITION_AUDIT = Ref{Any}(nothing)
ant_transition_audit()=get(task_local_storage(),:dojo_ant_audit,ANT_TRANSITION_AUDIT[])

Base.@kwdef struct AntDFlexCompatConfig
    episode_length::Int = 1000
    timestep::Float64 = 1/60 # control period, not the physics substep
    physics_substeps::Int = 16
    gravity::Float64 = -9.81
    dampers::Float64 = 1.0 # parsed URDF value (matches DFlex)
    springs::Float64 = 0.0
    friction_coefficient::Float64 = 0.5
    initial_height::Float64 = 0.75
    termination_height::Float64 = 0.27
    action_scale::Float64 = 200.0
    # Optional physical scaling for the DFlex9 diagnostic/training adapter.
    # The default preserves the native DFlex9 mass and inertia values.
    mass_scale::Float64 = 1.0
    action_mode::String = "dflex" # dflex: -200*tanh(raw); direct_torque: raw
    reward_mode::String = "ars_velocity" # ars_velocity, ars_velocity_height, or dflex
    # Optional bounded height shaping. It is disabled for the legacy modes.
    height_reward_weight::Float64 = 0.0
    height_reward_target::Float64 = 0.55
    upright_reward_weight::Float64 = 0.1
    heading_reward_weight::Float64 = 0.05
    action_reward_weight::Float64 = 0.005
    # Legacy adapter default.  Analytic SHAC uses TrainConfig's aligned zero
    # contact weight; nonzero adapter values remain available for forward-only
    # reward diagnostics and are rejected by shac_actor_gradients!.
    contact_reward_weight::Float64 = 1.0
    balance_bonus_weight::Float64 = 0.02
    # Active-set gradient handling is strict by default. Branch modes are
    # opt-in diagnostics until long-horizon finite-difference gates pass.
    active_set_gradient_policy::Symbol = :strict # :strict, :branch_or_skip, :skip
    active_set_branch_mode::Symbol = :average # :average, :minus, :plus
    active_set_branch_epsilon::Float64 = 0.05
    active_set_branch_consistency_tol::Float64 = 0.05
    # Inert legacy fields retained for serialized configuration compatibility.
    gradient_fallback::Bool = false
    fallback_factor::Float64 = 2.0
end

function ant_dflex_make_environment(cfg::AntDFlexCompatConfig)
    cfg.action_mode in ("dflex","direct_torque") || throw(ArgumentError("unknown action mode"))
    cfg.physics_substeps > 0 || throw(ArgumentError("physics_substeps must be positive"))
    dt=cfg.timestep/cfg.physics_substeps
    get_environment(:ant_ars; horizon=cfg.episode_length, timestep=dt,
        input_scaling=dt, gravity=cfg.gravity, dampers=cfg.dampers,
        springs=cfg.springs, friction_coefficient=cfg.friction_coefficient,
        contact_feet=true, contact_body=true)
end

function ant_dflex_reset!(env,cfg::AntDFlexCompatConfig=AntDFlexCompatConfig())
    initialize!(env,:ant;body_position=[0.,0.,cfg.initial_height],
        body_orientation=one(Quaternion),ankle_angle=0.25)
    Float64.(DojoEnvironments.get_state(env)[1:28])
end

function ant_dflex_action(action;cfg::AntDFlexCompatConfig=AntDFlexCompatConfig())
    cfg.action_mode=="direct_torque" && return copy(action)
    cfg.action_mode=="dflex" || throw(ArgumentError("unknown action mode"))
    -cfg.action_scale .* clamp.(action,-1,1)
end
function ant_control_scale(action,cfg)
    cfg.action_mode=="direct_torque" && return ones(length(action))
    cfg.action_mode=="dflex" || throw(ArgumentError("unknown action mode"))
    -cfg.action_scale .* (abs.(action).<1)
end

# Stable at zero also when differentiated by ForwardDiff.
function ant_rotation_quaternion(rv)
    t2=sum(abs2,rv)
    if t2 < 1e-12
        w=1-t2/8+t2*t2/384
        c=0.5-t2/48+t2*t2/3840
    else
        t=sqrt(t2);w=cos(t/2);c=sin(t/2)/t
    end
    [w;c.*rv]
end
ant_dflex_quaternion_from_rotation_vector(rv)=Quaternion(ant_rotation_quaternion(rv)...)
function ant_dflex_orientation_terms(q)
    1-2*(q.v1^2+q.v2^2),1-2*(q.v2^2+q.v3^2)
end
function ant_task_terms(state)
    w,x,y,z=ant_rotation_quaternion(state[4:6])
    up=1-2*(x*x+y*y)
    tx=10000-state[1];ty=-state[2];den=sqrt(tx*tx+ty*ty+1e-12)
    heading=((1-2*(y*y+z*z))*tx+2*(x*y+w*z)*ty)/den
    up,heading
end
function ant_dflex_observation(state,previous_action;physics_dt=1/960)
    w,x,y,z=ant_rotation_quaternion(state[4:6]);c=sqrt(0.5)
    up,heading=ant_task_terms(state)
    # World rotation C=Rx(-pi/2): Z-up -> Y-up, and xyzw quaternion order.
    omega=state[10:12]
    a2=sum(abs2,omega)*(physics_dt/2)^2
    ratio=a2<1e-12 ? 1-a2/6+a2*a2/120 : sin(sqrt(a2))/sqrt(a2)
    body_omega=ratio.*omega
    # Minimal root rotation rates are body-frame finite rotation increments.
    # Undo the discrete angular-rate map, then rotate into world coordinates.
    world_omega=body_omega+2 .*cross([x,y,z],cross([x,y,z],body_omega)+w.*body_omega)
    vcat(state[3],c.*[x-w,y+z,z-y,w+x],
        state[[7,9,8]].*[1,1,-1],world_omega[[1,3,2]].*[1,1,-1],
        state[13:2:27],0.1.*state[14:2:28],up,heading,previous_action)
end
ant_augmented_observation(y;physics_dt=1/960)=ant_dflex_observation(y[1:28],y[29:36];physics_dt)
ant_observation_jacobian(y;physics_dt=1/960)=ForwardDiff.jacobian(x->ant_augmented_observation(x;physics_dt),y)
"""The original DFlex shaping reward, retained for parity and regression tests."""
function ant_reward_terms(state)
    up,heading=ant_task_terms(state)
    progress=state[7];upright=0.1*up;height=state[3]-0.27
    (;total=progress+upright+heading+height,progress,upright,heading,height)
end

"""ARS reward using SHAC's observed forward velocity as progress."""
function ant_ars_reward_terms(state,action=zeros(8);contact_cost=0.0)
    progress=state[7]
    control=-(0.05/10)*sum(abs2,action)
    contact=-contact_cost
    survive=0.05
    (;total=progress+control+contact+survive,progress,control,contact,survive)
end

function ant_height_reward(state,cfg::AntDFlexCompatConfig)
    cfg.height_reward_weight == 0 && return 0.0
    # The slope decreases continuously to zero at the target, with no incentive
    # to jump above it. The lower endpoint is the termination height.
    lo=cfg.termination_height; hi=cfg.height_reward_target
    deficit=clamp((hi-state[3])/(hi-lo),0.0,1.0)
    cfg.height_reward_weight * (1-deficit^2)
end

function ant_balanced_reward_terms(state,action, cfg::AntDFlexCompatConfig; contact_cost=0.0)
    progress=state[7]
    up,heading=ant_task_terms(state)
    upright=cfg.upright_reward_weight*clamp(up,0.0,1.0)
    heading_term=cfg.heading_reward_weight*clamp(heading,0.0,1.0)
    height=ant_height_reward(state,cfg)
    action_term=-cfg.action_reward_weight*sum(abs2,action)
    contact=-cfg.contact_reward_weight*contact_cost
    survive=.05
    balance=cfg.balance_bonus_weight*clamp(up,0.0,1.0)*clamp(heading,0.0,1.0)
    (;total=progress+upright+heading_term+height+action_term+contact+survive+balance,
      progress,upright,heading=heading_term,height,action=action_term,contact,survive,
      balance_bonus=balance)
end

function ant_contact_cost(env)
    cost=0.0
    for contact in env.mechanism.contacts
        impulse=contact.impulses[2][1]
        cost += 0.5*1.0e-3*clamp(impulse,-1,1)^2
    end
    cost
end

"""Return scalar contact/limit slack and dual values for diagnostics.

Each entry corresponds to one scalar nonnegative slack/dual pair. The
snapshot is plain data so it can be serialized without retaining mechanism
storage.
"""
function ant_active_set_snapshot(m; tol=1e-6)
    isfinite(tol) && tol > 0 || throw(ArgumentError("active-set tolerance must be positive"))
    entries=NamedTuple[]
    for contact in m.contacts
        s=contact.impulses_dual[2]; γ=contact.impulses[2]
        slack=Float64(s[1]);dual=Float64(γ[1])
        push!(entries,(kind=:contact,name=string(contact.name),component=:normal,
            slack,dual,near_switch=abs(slack)<=tol && abs(dual)<=tol,
            active=slack<=tol || dual>=tol))
    end
    for joint in m.joints
        for (label,block,index) in ((:t,joint.translational,1),(:r,joint.rotational,2))
            λ=joint.impulses[2][Dojo.joint_impulse_index(joint,index)]
            s,γ=Dojo.split_impulses(block,λ)
            for (k,(slack0,dual0)) in enumerate(zip(s,γ))
                slack=Float64(slack0);dual=Float64(dual0)
                push!(entries,(kind=:joint,name=string(joint.name),component=Symbol(string(label),k),
                    slack,dual,near_switch=abs(slack)<=tol && abs(dual)<=tol,
                    active=slack<=tol || dual>=tol))
            end
        end
    end
    entries
end

function ant_active_set_diagnostics(m; tol=1e-6)
    entries=ant_active_set_snapshot(m;tol)
    key(e)="$(e.kind):$(e.name)/$(e.component)"
    signature=join(("$(key(e))=$(e.active)" for e in entries),";")
    values=join(("$(key(e)):slack=$(e.slack):dual=$(e.dual)" for e in entries),";")
    slack_values=join(("$(key(e))=$(e.slack)" for e in entries),";")
    dual_values=join(("$(key(e))=$(e.dual)" for e in entries),";")
    near=filter(e->e.near_switch,entries)
    (;entries,signature,values,slack_values,dual_values,near_switch=!isempty(near),
      near_switch_entries=near,valid=isempty(near))
end

function ant_active_set_changed(before,after)
    b=Dict((e.kind,e.name,e.component)=>e.active for e in before.entries)
    a=Dict((e.kind,e.name,e.component)=>e.active for e in after.entries)
    b != a
end

function ant_branch_gradient_consistency(left,right; tol=0.05)
    isfinite(tol) && tol >= 0 || throw(ArgumentError("branch consistency tolerance must be finite and nonnegative"))
    fields=(:A,:B,:contact_state_gradient,:contact_action_gradient)
    dl=vcat((vec(Float64.(getproperty(left,k))) for k in fields)...)
    dr=vcat((vec(Float64.(getproperty(right,k))) for k in fields)...)
    all(isfinite,dl) && all(isfinite,dr) ||
        return (;consistent=false,relative_error=Inf,tolerance=tol)
    relative_error=norm(dl-dr)/max(norm(dl),norm(dr),1.0)
    (;consistent=relative_error<=tol,relative_error,tolerance=tol)
end

function ant_active_set_policy_config(cfg::AntDFlexCompatConfig, policy::Symbol)
    policy in (:strict,:branch_or_skip,:skip) || throw(ArgumentError("unknown active-set gradient policy"))
    AntDFlexCompatConfig(;(name=>(name==:active_set_gradient_policy ? policy : getfield(cfg,name))
        for name in fieldnames(AntDFlexCompatConfig))...)
end

"""Probe the two local branches around a transition without enabling gradients.

The three replays are isolated copies of the environment.  This is a
diagnostic/validation tool: it reports whether the minus/base/plus solutions
stay on one active-set branch, but it never authorizes a production VJP.
"""
function ant_active_set_branch_probe(env,state,action,cfg;
        direction=:action,index=1,epsilon=1e-6,
        opts=Dojo.SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000))
    direction in (:state,:action) || throw(ArgumentError("direction must be :state or :action"))
    n=direction==:state ? length(state) : length(action)
    1<=index<=n || throw(BoundsError(direction==:state ? state : action,index))
    isfinite(epsilon) && epsilon>0 || throw(ArgumentError("positive finite branch epsilon required"))
    function replay(sign)
        e=deepcopy(env);s=copy(state);a=copy(action)
        direction==:state ? (s[index]+=sign*epsilon) : (a[index]+=sign*epsilon)
        try
            local_opts=deepcopy(opts);local_opts.trace=nothing;local_opts.trace_active_set=false
            result=ant_checked_transition!(e,s,a;cfg,gradients=false,opts=local_opts)
            snap=ant_active_set_diagnostics(e.mechanism)
            (;status=:ok,sign,input_state=s,input_action=a,snapshot=snap,state=result.state,
              cost=ant_contact_cost(e),error="")
        catch err
            snap=try ant_active_set_diagnostics(e.mechanism) catch; nothing end
            (;status=:failed,sign,input_state=s,input_action=a,snapshot=snap,state=nothing,cost=NaN,
              error=sprint(showerror,err))
        end
    end
    minus=replay(-1);base=replay(0);plus=replay(1)
    solved=all(x->x.status==:ok,(minus,base,plus))
    same=solved && minus.snapshot.signature==base.snapshot.signature==plus.snapshot.signature
    near=solved && (minus.snapshot.near_switch || base.snapshot.near_switch || plus.snapshot.near_switch)
    classification=!solved ? :branch_failure : (same && !near ? :within_active_set : :crossing)
    (;base,minus,plus,classification,valid=solved,
      branch_derivative_valid=classification==:within_active_set)
end

"""Evaluate an implicit VJP on one explicitly selected local branch.

This is an opt-in diagnostic continuation: the perturbed input is solved and
 differentiated only if its branch probe is smooth. It never substitutes the
 result into `ant_checked_transition!` production rollouts.
"""
function ant_active_set_branch_vjp(env,state,action,cfg;
        direction=:action,index=1,epsilon=1e-6,side=:minus,
        opts=Dojo.SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000))
    side in (:minus,:plus) || throw(ArgumentError("side must be :minus or :plus"))
    branch_cfg=ant_active_set_policy_config(cfg,:strict)
    probe=ant_active_set_branch_probe(env,state,action,branch_cfg;
        direction,index,epsilon,opts)
    branch=getproperty(probe,side)
    if branch.status != :ok || branch.snapshot.near_switch
        return (;valid=false,side,reason=:branch_unavailable,result=nothing,
          input_state=branch.input_state,input_action=branch.input_action,probe)
    end
    sign=side==:minus ? -1 : 1
    s=copy(state);a=copy(action)
    direction==:state ? (s[index]+=sign*epsilon) : (a[index]+=sign*epsilon)
    e=deepcopy(env)
    try
        local_opts=deepcopy(opts)
        result=ant_checked_transition!(e,s,a;cfg=branch_cfg,gradients=true,opts=local_opts)
        (;valid=result.active_set_vjp_valid,side,reason=result.vjp_reason,result,
          input_state=s,input_action=a,probe)
    catch err
        (;valid=false,side,reason=:branch_vjp_failure,result=nothing,
          input_state=s,input_action=a,probe,
          error=sprint(showerror,err))
    end
end

"""Probe both one-sided branches along a full perturbation direction.

This is deliberately a diagnostic API.  The `+` replay is the branch reached
by moving in `direction_vector`, while the `-` replay is the branch reached by
moving against it.  No result from this function is used by the default
production transition path.
"""
function ant_active_set_directional_branch_probe(env,state,action,cfg;
        direction=:action,direction_vector,epsilon=1e-6,
        opts=Dojo.SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000))
    direction in (:state,:action) || throw(ArgumentError("direction must be :state or :action"))
    vector=Float64.(direction_vector)
    expected=direction==:state ? length(state) : length(action)
    length(vector)==expected || throw(DimensionMismatch("direction length"))
    isfinite(epsilon) && epsilon>0 || throw(ArgumentError("positive finite branch epsilon required"))
    all(isfinite,vector) && isfinite(norm(vector)) && norm(vector)>0 ||
        throw(ArgumentError("direction must be finite and nonzero"))
    unit=vector./norm(vector)
    function replay(sign)
        e=deepcopy(env);s=copy(state);a=copy(action)
        direction==:state ? (s .+= sign*epsilon.*unit) : (a .+= sign*epsilon.*unit)
        try
            local_opts=deepcopy(opts);local_opts.trace=nothing;local_opts.trace_active_set=false
            result=ant_checked_transition!(e,s,a;cfg,gradients=false,opts=local_opts)
            snap=ant_active_set_diagnostics(e.mechanism)
            (;status=:ok,sign,input_state=s,input_action=a,snapshot=snap,state=result.state,
              cost=ant_contact_cost(e),error="")
        catch err
            snap=try ant_active_set_diagnostics(e.mechanism) catch; nothing end
            (;status=:failed,sign,input_state=s,input_action=a,snapshot=snap,state=nothing,cost=NaN,
              error=sprint(showerror,err))
        end
    end
    minus=replay(-1);base=replay(0);plus=replay(1)
    solved=all(x->x.status==:ok,(minus,base,plus))
    same=solved && minus.snapshot.signature==base.snapshot.signature==plus.snapshot.signature
    near=solved && (minus.snapshot.near_switch || base.snapshot.near_switch || plus.snapshot.near_switch)
    classification=!solved ? :branch_failure : (same && !near ? :within_active_set : :crossing)
    (;base,minus,plus,classification,valid=solved,
      branch_derivative_valid=classification==:within_active_set,direction=unit,epsilon)
end

"""Diagnose one-sided branch Jacobians around an active-set transition.

This is deliberately *not* a production generalized derivative.  Each
returned branch is an implicit Jacobian evaluated at a finite perturbed
endpoint.  The `:plus` endpoint is the forward directional candidate and is
selected only for diagnostics; callers must still verify its directional
finite-difference error before using it in an experiment.
"""
function ant_active_set_generalized_vjp(env,state,action,cfg;
        direction=:action,direction_vector,epsilon=1e-6,
        cotangent=ones(28),
        opts=Dojo.SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000))
    length(cotangent)==28 || throw(DimensionMismatch("next-state cotangent must have length 28"))
    all(isfinite,cotangent) || throw(ArgumentError("finite cotangent required"))
    branch_cfg=ant_active_set_policy_config(cfg,:strict)
    probe=ant_active_set_directional_branch_probe(env,state,action,branch_cfg;
        direction,direction_vector,epsilon,opts)
    function branch_vjp(side)
        branch=getproperty(probe,side)
        if branch.status != :ok || branch.snapshot.near_switch
            return (;valid=false,side,reason=:branch_unavailable,result=nothing,
                input_state=branch.input_state,input_action=branch.input_action)
        end
        e=deepcopy(env)
        try
            local_opts=deepcopy(opts);local_opts.trace=nothing;local_opts.trace_active_set=false
            # Offline candidate only: preserve strict physical certificates,
            # but retain endpoint matrices even if the temporal signature gate
            # rejects them. The FD audit, not a temporal label, tests the local
            # input -> next-state derivative. No training caller uses this API.
            result=ant_checked_transition!(e,branch.input_state,branch.input_action;
                cfg=ant_active_set_policy_config(branch_cfg,:skip),gradients=true,opts=local_opts)
            candidate_valid=all(isfinite,result.A) && all(isfinite,result.B) &&
                result.vjp_reason in (:not_requested,:ok,:active_set_switch)
            (;valid=candidate_valid,strict_valid=result.active_set_vjp_valid,
              side,reason=result.vjp_reason,result,
              input_state=branch.input_state,input_action=branch.input_action)
        catch err
            (;valid=false,side,reason=:branch_vjp_failure,result=nothing,
              input_state=branch.input_state,input_action=branch.input_action,
              error=sprint(showerror,err))
        end
    end
    minus=branch_vjp(:minus);plus=branch_vjp(:plus)
    valid=probe.valid && plus.valid
    unit=probe.direction
    directional_result(result)=direction==:state ? result.A*unit : result.B*unit
    selected_directional_state=plus.valid ? directional_result(plus.result) : nothing
    opposite_directional_state=minus.valid ? directional_result(minus.result) : nothing
    contract(branch)=branch.valid ?
        (state=branch.result.A'*cotangent,action=branch.result.B'*cotangent) : nothing
    plus_vjp=contract(plus);minus_vjp=contract(minus)
    (;valid,classification=probe.classification,selected_side=:plus,
      result=plus.valid ? plus.result : nothing,
      selected_directional_state,opposite_directional_state,
      minus,plus,probe,opposite_valid=minus.valid,plus_vjp,minus_vjp,
      selected_vjp=plus_vjp,production_qualified=false)
end

"""Check the two one-sided directional Jacobians against replay finite differences.

The solver and active-set policy remain strict for all replays.  The check is
diagnostic only and returns one record per epsilon so that convergence (or a
branch crossing) is visible instead of being hidden by one arbitrary step.
"""
function ant_active_set_directional_fd_check(env,state,action,cfg;
        direction=:action,direction_vector,epsilons=(1e-4,1e-5,1e-6),
        opts=Dojo.SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000),
        tolerance=0.05)
    direction in (:state,:action) || throw(ArgumentError("direction must be :state or :action"))
    eps=Float64.(collect(epsilons))
    !isempty(eps) && all(x->isfinite(x)&&x>0,eps) ||
        throw(ArgumentError("epsilons must be positive and finite"))
    isfinite(tolerance) && tolerance>=0 || throw(ArgumentError("finite nonnegative tolerance required"))
    samples=NamedTuple[]
    for epsilon in eps
        g=ant_active_set_generalized_vjp(env,state,action,cfg;
            direction,direction_vector,epsilon,opts)
        p=g.probe
        solved=p.valid && p.base.status==:ok && p.minus.status==:ok && p.plus.status==:ok
        if solved
            plus_fd=(p.plus.state-p.base.state)./epsilon
            minus_fd=(p.base.state-p.minus.state)./epsilon
            # Keep the contraction explicit; broadcasting a matrix selector
            # here would obscure which endpoint Jacobian is being tested.
            plus_jac=g.plus.valid ? (direction==:state ? g.plus.result.A : g.plus.result.B) : nothing
            minus_jac=g.minus.valid ? (direction==:state ? g.minus.result.A : g.minus.result.B) : nothing
            # Matrix-vector products are used for the actual state derivative.
            plus_model=plus_jac===nothing ? nothing : plus_jac*p.direction
            minus_model=minus_jac===nothing ? nothing : minus_jac*p.direction
            plus_error=plus_model===nothing ? Inf : norm(plus_fd-plus_model)/max(norm(plus_fd),norm(plus_model),1e-12)
            minus_error=minus_model===nothing ? Inf : norm(minus_fd-minus_model)/max(norm(minus_fd),norm(minus_model),1e-12)
        else
            plus_error=Inf;minus_error=Inf
        end
        push!(samples,(epsilon,classification=g.classification,solved,
            plus_valid=g.plus.valid,minus_valid=g.minus.valid,
            plus_relative_error=plus_error,minus_relative_error=minus_error,
            selected_side=g.selected_side,selected_valid=g.valid,
            plus_strict_valid=get(g.plus,:strict_valid,false),
            minus_strict_valid=get(g.minus,:strict_valid,false),
            plus_reason=g.plus.reason,minus_reason=g.minus.reason,
            plus_error=get(g.plus,:error,p.plus.error),minus_error=get(g.minus,:error,p.minus.error),
            plus_certificate=g.plus.valid ? g.plus.result.max_certificate_ratio : Inf,
            minus_certificate=g.minus.valid ? g.minus.result.max_certificate_ratio : Inf,
            plus_slack_dual=p.plus.status==:ok ? p.plus.snapshot.values : "",
            minus_slack_dual=p.minus.status==:ok ? p.minus.snapshot.values : "",
            plus_signature=solved ? p.plus.snapshot.signature : "",
            minus_signature=solved ? p.minus.snapshot.signature : ""))
    end
    selected_ok=all(s->s.selected_valid && isfinite(s.plus_relative_error),samples)
    (;valid=selected_ok,samples,selected_side=:plus,tolerance,
      max_selected_error=isempty(samples) ? Inf : maximum(s.plus_relative_error for s in samples),
      within_tolerance=selected_ok && all(s->s.plus_relative_error<=tolerance,samples),
      production_qualified=false)
end

"""Conservative production guard for small scalar primal/dual pairs.

This threshold is a diagnostic indicator, not a proof of nondifferentiability.
A temporal active-signature change differs from a local input perturbation
crossing a nonsmooth branch. Friction-cone degeneracy also needs separate
checking; this guard alone does not certify differentiability.
"""
function ant_contact_active_set_vjp_valid(m; tol=1e-6)
    ant_active_set_diagnostics(m;tol).valid
end

"""Strict clamp contact-cost VJP at the current converged solver point."""
function ant_contact_cost_normal_derivative(normal::Real; kink_tol=1e-8)
    x=Float64(normal)
    abs(abs(x)-1.0) <= kink_tol && return (0.0,false)
    abs(x) < 1.0 ? (1e-3*x,true) : (0.0,true)
end

function ant_contact_cost_vjp(env, action, cfg::AntDFlexCompatConfig;
        solution_state_jacobian=nothing, solution_control_jacobian=nothing, active_set_tol=1e-6,
        active_set_before=nothing, cost_impulses=nothing, relaxed=false)
    cotangent=Float64[];valid=true;clamp_valid=true;cost=0.0
    for (i,contact) in enumerate(env.mechanism.contacts)
        gamma=cost_impulses===nothing ? contact.impulses[2] : cost_impulses[i]
        normal=Float64(gamma[1]);clamped=clamp(normal,-1.0,1.0)
        cost += 0.5e-3*clamped^2
        # The clamp is not differentiable at either kink.  Refuse to use a
        # gradient in a small neighbourhood instead of silently choosing a
        # branch that can corrupt the policy update.
        dnormal,branch_valid=ant_contact_cost_normal_derivative(normal)
        valid &= branch_valid
        clamp_valid &= branch_valid
        # Strict clamp derivative: it is one inside (-1,1) and zero on the
        # saturated branches.  At either kink the derivative is undefined and
        # `valid` remains false, so the caller rejects that transition.
        append!(cotangent,[dnormal;zeros(Float64,length(gamma)-1)])
    end
    vjp=if solution_control_jacobian===nothing
        Dojo.contact_impulse_vjp(env.mechanism,cotangent;solution_state_jacobian)
    else
        m=env.mechanism;off=sum(length,m.joints)+6length(m.bodies);rows=Int[]
        for c in m.contacts
            n=length(c.impulses[2]);append!(rows,off+n+1:off+2n);off+=2n
        end
        (;state=solution_state_jacobian[rows,:]'*cotangent,
          control=solution_control_jacobian[rows,:]'*cotangent)
    end
    scale=ant_control_scale(action,cfg)
    length(vjp.control)>=length(action)+6 || throw(DimensionMismatch("ant actuator control VJP length"))
    actuator_vjp=vjp.control[7:6+length(action)]
    active_set=ant_active_set_diagnostics(env.mechanism;tol=active_set_tol)
    active_set_changed=active_set_before === nothing ? false :
        ant_active_set_changed(active_set_before,active_set)
    active_set_valid=relaxed || (active_set.valid && !active_set_changed)
    valid &= active_set_valid
    reason=!clamp_valid ? :contact_clamp_kink :
        !active_set_valid ? :active_set_switch : :ok
    (;cost,state=Float64.(vjp.state),action=Float64.(actuator_vjp).*scale,valid,
      clamp_valid,active_set_valid,active_set_changed,active_set,reason)
end

"""Contract the forward clamp cotangent with a certified relaxed KKT branch.

Reward values and clamp branches are evaluated at the actual forward impulses.
Only the implicit impulse sensitivity is replaced by the positive-κ surrogate,
just as state-reward cotangents use the forward state and the relaxed A/B map.
"""
function ant_contact_cost_vjp_at_snapshot(env,action,cfg,snapshot,y,u)
    m=env.mechanism
    saved=Dojo.restoration_point(m)
    inputs=[(deepcopy(j.translational.input),deepcopy(j.rotational.input)) for j in m.joints]
    cost_impulses=[copy(c.impulses[2]) for c in m.contacts]
    try
        Dojo.restore_restoration_point!(m,snapshot.state)
        for (j,(t,r)) in zip(m.joints,snapshot.inputs)
            j.translational.input=deepcopy(t);j.rotational.input=deepcopy(r)
        end
        Dojo.set_entries!(m)
        snapshot.converged && snapshot.μ>0 || throw(ArgumentError("contact VJP requires a certified positive-barrier snapshot"))
        g=ant_implicit_gradients!(m,y,u)
        ant_contact_cost_vjp(env,action,cfg;solution_state_jacobian=g.state_solution,
            solution_control_jacobian=g.control_solution,cost_impulses,relaxed=true)
    finally
        Dojo.restore_restoration_point!(m,saved)
        for (j,(t,r)) in zip(m.joints,inputs)
            j.translational.input=t;j.rotational.input=r
        end
        Dojo.set_entries!(m)
    end
end

function ant_training_reward_terms(state,action=zeros(8);
        cfg::AntDFlexCompatConfig=AntDFlexCompatConfig(),env=nothing,contact_cost=nothing)
    cfg.reward_mode=="dflex" && return ant_reward_terms(state)
    cfg.reward_mode in ("ars_velocity","ars_velocity_height","ars_velocity_balanced") || throw(ArgumentError("unknown reward_mode: $(cfg.reward_mode)"))
    cc=contact_cost===nothing ? (env===nothing ? 0.0 : ant_contact_cost(env)) : Float64(contact_cost)
    cfg.reward_mode=="ars_velocity_balanced" && return ant_balanced_reward_terms(state,action,cfg;
        contact_cost=cc)
    base=ant_ars_reward_terms(state,action;contact_cost=cc)
    cfg.reward_mode=="ars_velocity" && return base
    (;total=base.total+ant_height_reward(state,cfg),progress=base.progress,
        control=base.control,contact=base.contact,survive=base.survive,
        height=ant_height_reward(state,cfg))
end

"""Whether every forward reward term has a local derivative in the SHAC path.

Contact impulse cost depends on the primal/dual solution.  Until its implicit
derivative is supplied, an analytic actor update must use contact weight zero;
silently treating the impulse as a constant would make the forward and gradient
objectives different.
"""
ant_reward_gradient_complete(cfg::AntDFlexCompatConfig)=cfg.contact_reward_weight==0

"""Explicit reward partials used by the pathwise SHAC adjoint.

`contact_cost` is accepted for logging and value parity.  A nonzero contact
weight requires explicit contact-cost derivatives from the simulator and is
rejected by default.  `contact_gradient_external=true` is used by the
pathwise actor when those derivatives were supplied by the transition VJP
and are added separately to the closed-loop adjoint.  The legacy
`allow_incomplete_contact=true` switch remains diagnostic-only.
"""
function ant_training_reward_partials(state,action;
        cfg::AntDFlexCompatConfig=AntDFlexCompatConfig(),contact_cost=0.0,
        contact_state_gradient=zeros(Float64,length(state)),
        contact_action_gradient=zeros(Float64,length(action)),
        allow_incomplete_contact=false, contact_gradient_external=false)
    complete = ant_reward_gradient_complete(cfg) || contact_gradient_external
    complete || allow_incomplete_contact ||
        throw(ArgumentError("contact reward gradient is not supplied; set contact_reward_weight=0 or provide contact derivatives"))
    nstate=ForwardDiff.gradient(x->ant_training_reward_terms(x,action;cfg,contact_cost=contact_cost).total,state)
    naction=ForwardDiff.gradient(x->ant_training_reward_terms(state,x;cfg,contact_cost=contact_cost).total,action)
    cstate=Float64.(contact_state_gradient);caction=Float64.(contact_action_gradient)
    length(cstate)==length(state) || throw(DimensionMismatch("contact state gradient length"))
    length(caction)==length(action) || throw(DimensionMismatch("contact action gradient length"))
    (;state=nstate.-cfg.contact_reward_weight.*cstate,
      action=naction.-cfg.contact_reward_weight.*caction,
      contact_cost=Float64(contact_cost),complete)
end

function ant_training_component_vector(terms,cfg::AntDFlexCompatConfig)
    cfg.reward_mode=="dflex" && return [terms.progress,terms.upright,terms.heading,terms.height]
    cfg.reward_mode=="ars_velocity" && return [terms.progress,terms.control,terms.contact,terms.survive]
    cfg.reward_mode=="ars_velocity_height" && return [terms.progress,terms.control,terms.contact,terms.survive,terms.height]
    cfg.reward_mode=="ars_velocity_balanced" && return [terms.progress,terms.upright,terms.heading,terms.height,terms.action,terms.contact,terms.survive,terms.balance_bonus]
    throw(ArgumentError("unknown reward_mode: $(cfg.reward_mode)"))
end
function ant_reward_component_labels(cfg::AntDFlexCompatConfig)
    cfg.reward_mode=="dflex" && return ("progress_per_step","upright_per_step","heading_per_step","height_per_step")
    cfg.reward_mode=="ars_velocity" && return ("progress_per_step","control_per_step","contact_per_step","survive_per_step")
    cfg.reward_mode=="ars_velocity_height" && return ("progress_per_step","control_per_step","contact_per_step","survive_per_step","height_per_step")
    cfg.reward_mode=="ars_velocity_balanced" && return ("progress_per_step","upright_per_step","heading_per_step","height_per_step","action_per_step","contact_per_step","survive_per_step","balance_bonus_per_step")
    throw(ArgumentError("unknown reward_mode: $(cfg.reward_mode)"))
end

function ant_training_reward_gradient(state,cfg::AntDFlexCompatConfig=AntDFlexCompatConfig();contact_cost=0.0,
        contact_state_gradient=zeros(Float64,length(state)),allow_incomplete_contact=true)
    cfg.reward_mode=="dflex" && return ForwardDiff.gradient(x->ant_reward_terms(x).total,state)
    cfg.reward_mode in ("ars_velocity","ars_velocity_height","ars_velocity_balanced") || throw(ArgumentError("unknown reward_mode: $(cfg.reward_mode)"))
    ant_training_reward_partials(state,zeros(8);cfg,contact_cost=contact_cost,
        contact_state_gradient=contact_state_gradient,allow_incomplete_contact=allow_incomplete_contact).state
end
function ant_training_action_gradient(action,cfg::AntDFlexCompatConfig=AntDFlexCompatConfig();contact_cost=0.0,
        contact_action_gradient=zeros(Float64,length(action)),allow_incomplete_contact=true)
    cfg.reward_mode=="dflex" && return zeros(Float64,length(action))
    cfg.reward_mode in ("ars_velocity","ars_velocity_height","ars_velocity_balanced") || throw(ArgumentError("unknown reward_mode: $(cfg.reward_mode)"))
    ant_training_reward_partials(zeros(28),action;cfg,contact_cost=contact_cost,
        contact_action_gradient=contact_action_gradient,allow_incomplete_contact=allow_incomplete_contact).action
end

ant_dflex_reward_components(env,before,after;cfg::AntDFlexCompatConfig=AntDFlexCompatConfig())=ant_reward_terms(after)
ant_reward_gradient(state)=ForwardDiff.gradient(x->ant_reward_terms(x).total,state)
ant_dflex_terminal(state;finite=all(isfinite,state),cfg::AntDFlexCompatConfig=AntDFlexCompatConfig()) = !finite || state[3]<cfg.termination_height

struct AntSimulationError <: Exception
    substep::Int
    status::Symbol
    residual::Float64
    bilinear::Float64
    full_residual::Float64
end
Base.showerror(io::IO,e::AntSimulationError)=print(io,"Ant simulation rejected: substep=",e.substep," status=",e.status," residual=",e.residual," bilinear=",e.bilinear," full_residual=",e.full_residual)

function ant_kinematic_maximal!(scratch,y)
    dims=Dojo.input_dimensions(scratch);ne=length(scratch.joints)
    for id in scratch.root_to_leaves
        id>ne && continue
        offset=2*sum(dims[1:id-1]);nu=dims[id]
        Dojo.set_minimal_coordinates_velocities!(scratch,scratch.joints[id];xmin=y[offset+1:offset+2nu])
    end
    Dojo.get_maximal_state(scratch)
end
function ant_negative_residual(m)
    vcat((-Dojo.constraint(m,j) for j in m.joints)...,
        (-Dojo.constraint(m,b) for b in m.bodies)...,
        (vcat(-Dojo.complementarityμ(m,c),-Dojo.constraint(m,c)) for c in m.contacts)...)
end
function ant_constraint_certificate(m)
    eq=0.0;comp=0.0
    for j in m.joints
        r=Dojo.constraint(m,j);tr=j.translational;rr=j.rotational
        n1=Dojo.limits_length(tr);n2=Dojo.limits_length(rr)
        # Each joint's first Nb entries are s*gamma-mu; all gap and e1
        # entries are equality/feasibility residuals.
        nt=Dojo.joint_length(tr)+2*n1; nr=Dojo.joint_length(rr)+2*n2
        comp=max(comp,norm(r[1:n1],Inf),norm(r[Dojo.impulses_length(tr)+1:Dojo.impulses_length(tr)+n2],Inf))
        eq=max(eq,norm(r[n1+1:nt],Inf),norm(r[Dojo.impulses_length(tr)+n2+1:Dojo.impulses_length(tr)+nr],Inf))
    end
    for c in m.contacts
        eq=max(eq,maximum(abs,Dojo.constraint(m,c)))
    end
    for b in m.bodies
        eq=max(eq,maximum(abs,Dojo.constraint(m,b)))
    end
    eq,comp
end

"""Check the forward certificate selected by the caller.

The paper continuation stops at a finite positive-κ point.  Its acceptance
gate uses the equality tolerance and `continuation_kappa_tol` for both the
raw complementarity and the complete complementarity rows.  Production keeps
the hard μ=0 certificate as the default.  Both paths retain all four scalar
diagnostics so an experiment can show when paper acceptance differs from
strict acceptance.
"""
function ant_forward_certificate_valid(status, residual, bilinear,
        full_residual, full_comp, opts; fixed_mode=false)
    # The solver may report :failed on the final Newton budget even when the
    # requested certificate was reached on that last iteration.  The existing
    # strict path treats the scalar certificate as authoritative, so paper
    # acceptance follows the same rule; exceptions remain rejected by callers.
    status in (:success, :failed) || return false
    all(isfinite, (residual, bilinear, full_residual, full_comp)) || return false
    if fixed_mode
        rtol = hasproperty(opts, :fixed_barrier_rtol) ? opts.fixed_barrier_rtol : opts.rtol
        btol = hasproperty(opts, :fixed_barrier_btol) ? opts.fixed_barrier_btol : opts.btol
        return residual <= rtol && bilinear <= btol &&
            full_residual <= rtol && full_comp <= btol
    end
    acceptance = hasproperty(opts, :forward_acceptance) ? opts.forward_acceptance : :strict
    if acceptance == :paper
        κtol = hasproperty(opts, :continuation_kappa_tol) ?
            opts.continuation_kappa_tol : opts.btol
        return residual <= opts.rtol && bilinear <= κtol &&
            full_residual <= opts.rtol && full_comp <= κtol
    elseif acceptance == :strict
        return residual <= opts.rtol && bilinear <= opts.btol &&
            full_residual <= opts.rtol && full_comp <= opts.btol
    end
    throw(ArgumentError("forward_acceptance must be :strict or :paper"))
end

include(joinpath(@__DIR__, "ant_residual_ad.jl"))

"""Implicit state derivative using the unchanged Dojo residual and solution matrix.

The stock state-data Jacobian fails a translation invariance / finite-difference
check for this Ant (even in flight). Evaluate only the residual's DATA partial
numerically, at a FIXED converged solution, then use Dojo's implicit solve.
This is not a finite-difference rollout and never reruns the nonlinear solver.
Control derivatives continue to use the verified stock implicit Jacobian.
"""
function ant_implicit_state_jacobian_fd!(m,y,u; return_solution_jacobian=false)
    solution=Dojo.get_solution(m);K=Dojo.full_matrix(m.system)
    scratch=deepcopy(m);ns=length(solution);nb=length(m.bodies)
    Q=zeros(12*nb,ns);off=sum(length,m.joints)
    for (i,b) in enumerate(m.bodies)
        rows=(i-1)*12;cols=off+(i-1)*6
        Q[rows+1:rows+3,cols+1:cols+3].=m.timestep.*Matrix{Float64}(I,3,3)
        Q[rows+4:rows+6,cols+1:cols+3].=Matrix{Float64}(I,3,3)
        qnext=Dojo.next_orientation(b.state.q2,b.state.ωsol[2],m.timestep)
        Q[rows+7:rows+9,cols+4:cols+6].=Dojo.LVᵀmat(qnext)' *
            Dojo.rotational_integrator_jacobian_velocity(b.state.q2,b.state.ωsol[2],m.timestep)
        Q[rows+10:rows+12,cols+4:cols+6].=Matrix{Float64}(I,3,3)
    end
    Q=Dojo.maximal_to_minimal_jacobian(m,Dojo.get_next_state(m))*Q
    ny=length(y)
    R=zeros(ns,ny);G=zeros(ny,ny)
    function fixed_solution(yp)
        Dojo.set_maximal_state!(m,ant_kinematic_maximal!(scratch,yp))
        Dojo.set_input!(m,u);Dojo.set_solution!(m,solution)
        ant_negative_residual(m),Dojo.maximal_to_minimal(m,Dojo.get_next_state(m))
    end
    try
        for j in 1:ny
            delta=1e-5*max(1,abs(y[j]));yp=copy(y);ym=copy(y);yp[j]+=delta;ym[j]-=delta
            rp,gp=fixed_solution(yp);rm,gm=fixed_solution(ym)
            R[:,j].=(rp-rm)/(2delta);G[:,j].=(gp-gm)/(2delta)
        end
        solution_jacobian = K\R
        state_jacobian = G + Q*solution_jacobian
        return_solution_jacobian ? (state_jacobian, solution_jacobian) : state_jacobian
    finally
        fixed_solution(y)
        Dojo.set_entries!(m)
    end
end

"""AD residual partials and graph KKT solve, at the current certified root."""
function ant_implicit_gradients!(m,y,u)
    D,G=ant_residual_partials_ad(m,y,u)
    S=ant_structured_sensitivity(m,D;exact=true)
    ns=size(S,1);nb=length(m.bodies)
    Q=zeros(12*nb,ns);off=sum(length,m.joints)
    for (i,b) in enumerate(m.bodies)
        rows=(i-1)*12;cols=off+(i-1)*6
        Q[rows+1:rows+3,cols+1:cols+3].=m.timestep.*Matrix{Float64}(I,3,3)
        Q[rows+4:rows+6,cols+1:cols+3].=Matrix{Float64}(I,3,3)
        qnext=Dojo.next_orientation(b.state.q2,b.state.ωsol[2],m.timestep)
        Q[rows+7:rows+9,cols+4:cols+6].=Dojo.LVᵀmat(qnext)' *
            Dojo.rotational_integrator_jacobian_velocity(b.state.q2,b.state.ωsol[2],m.timestep)
        Q[rows+10:rows+12,cols+4:cols+6].=Matrix{Float64}(I,3,3)
    end
    J=G+Dojo.maximal_to_minimal_jacobian(m,Dojo.get_next_state(m))*Q*S
    all(isfinite,J) || throw(DomainError(:nonfinite_jacobian,"nonfinite implicit state/control Jacobian"))
    ny=length(y)
    (;A=J[:,1:ny],B=J[:,ny+1:end],state_solution=S[:,1:ny],control_solution=S[:,ny+1:end])
end

# Explicit legacy entry preserves the old strict production/checkpoint path.
function ant_implicit_state_jacobian!(m,y,u;return_solution_jacobian=false,backend=:legacy)
    backend==:legacy && return ant_implicit_state_jacobian_fd!(m,y,u;return_solution_jacobian)
    backend==:ad || throw(ArgumentError("unknown residual derivative backend"))
    g=ant_implicit_gradients!(m,y,u)
    return_solution_jacobian ? (g.A,g.state_solution) : g.A
end

"""Evaluate the Ant implicit Jacobian at a saved solver continuation point."""
function ant_implicit_state_jacobian_at_snapshot!(m,y,u,snapshot;
        return_solution_jacobian=false,return_all=false)
    hasproperty(snapshot, :state) || throw(ArgumentError("continuation snapshot has no state"))
    saved=Dojo.restoration_point(m)
    saved_inputs=[(deepcopy(j.translational.input),deepcopy(j.rotational.input)) for j in m.joints]
    try
        Dojo.restore_restoration_point!(m,snapshot.state)
        if hasproperty(snapshot,:inputs)
            for (j,(t,r)) in zip(m.joints,snapshot.inputs)
                j.translational.input=deepcopy(t);j.rotational.input=deepcopy(r)
            end
            Dojo.set_entries!(m)
        end
        g=ant_implicit_gradients!(m,y,u)
        return_all ? g : return_solution_jacobian ? (g.A,g.state_solution) : g.A
    finally
        Dojo.restore_restoration_point!(m,saved)
        for (j,(t,r)) in zip(m.joints,saved_inputs)
            j.translational.input=deepcopy(t);j.rotational.input=deepcopy(r)
        end
        Dojo.set_entries!(m)
    end
end

"""Select the saved continuation point closest to a target positive barrier."""
function ant_select_continuation_snapshot(snapshots,target_mu; physical_state=nothing,inputs=nothing,applied_impulses=nothing)
    snapshots===nothing && return nothing
    isempty(snapshots) && return nothing
    isfinite(target_mu) && target_mu>0 || throw(ArgumentError("target μ must be positive"))
    # An accepted Newton point is required.  Unconverged points can have a
    # convenient μ but do not define a valid KKT branch for the VJP.
    valid=filter(s->hasproperty(s,:μ) && isfinite(s.μ) && s.μ>0 &&
        hasproperty(s,:converged) && s.converged &&
        (physical_state===nothing || (hasproperty(s,:physical_state) &&
            isapprox(s.physical_state,physical_state;rtol=0,atol=1e-12))) &&
        (inputs===nothing || (hasproperty(s,:inputs) && s.inputs==inputs)) &&
        (applied_impulses===nothing || (hasproperty(s,:applied_impulses) && s.applied_impulses==applied_impulses)),snapshots)
    isempty(valid) && return nothing
    # Log-distance treats 1e-3 and 2e-4 as meaningful multiplicative targets.
    first(sort(valid;by=s->abs(log(s.μ/target_mu))))
end

"""Refine the same-step positive-mu root without advancing/replacing forward.

The forward residual threshold alone can be too loose for contact-cost
sensitivities. Hold the selected mu fixed and solve its KKT equations to the
gradient tolerance. If no snapshot exists, start from the certified forward
primal/dual state at target_mu. No action/state modification or strict-VJP
fallback is used. Failure leaves the caller's forward state intact.
"""
function ant_refine_continuation_snapshot!(m,snapshot;opts,target_mu,
        tolerance=1e-11,max_iter=50)
    isfinite(tolerance) && tolerance>0 || throw(ArgumentError("positive refinement tolerance required"))
    max_iter>0 || throw(ArgumentError("positive refinement budget required"))
    mu=snapshot===nothing ? target_mu : snapshot.μ
    isfinite(mu) && mu>0 || throw(ArgumentError("positive refinement mu required"))
    saved=Dojo.restoration_point(m)
    inputs=[(deepcopy(j.translational.input),deepcopy(j.rotational.input)) for j in m.joints]
    local_opts=Dojo.SolverOptions(; (name=>getfield(opts,name) for name in fieldnames(typeof(opts)))...)
    local_opts.fixed_barrier=mu;local_opts.fixed_barrier_stages=1
    local_opts.fixed_barrier_rtol=min(tolerance,opts.rtol)
    local_opts.fixed_barrier_btol=min(tolerance,opts.btol)
    local_opts.max_iter=max_iter
    # Fixed-mu refinement uses the existing merit line search; it is an
    # explicit numerical extension, not a change to paper forward scheduling.
    local_opts.continuation_schedule=:legacy;local_opts.line_search_mode=:legacy
    local_opts.continuation_snapshots=Any[];local_opts.continuation_snapshot_limit=1
    local_opts.gradient_vjp_mu=mu
    local_opts.trace=Any[];local_opts.trace_active_set=false
    selected=nothing;error_text="";r0=Inf;b0=Inf;r=Inf;b=Inf
    try
        if snapshot!==nothing
            Dojo.restore_restoration_point!(m,snapshot.state)
            for (j,(t,rinput)) in zip(m.joints,snapshot.inputs)
                j.translational.input=deepcopy(t);j.rotational.input=deepcopy(rinput)
            end
        end
        m.μ=mu;Dojo.set_entries!(m)
        r0=Dojo.residual_violation(m);b0=Dojo.barrier_violation(m)
        Dojo._fixed_barrier_core!(m;opts=local_opts,prepared=true)
        r=Dojo.residual_violation(m);b=Dojo.barrier_violation(m)
        selected=ant_select_continuation_snapshot(local_opts.continuation_snapshots,mu)
        # The certificate, including the final permitted iteration, is
        # authoritative; never accept a root just because a status says success.
        if !(isfinite(r+b) && r<=local_opts.fixed_barrier_rtol && b<=local_opts.fixed_barrier_btol)
            selected=nothing
        end
    catch err
        (err isa LinearAlgebra.SingularException || err isa DomainError) || rethrow()
        error_text=sprint(showerror,err);selected=nothing
    finally
        Dojo.restore_restoration_point!(m,saved)
        for (j,(t,rinput)) in zip(m.joints,inputs)
            j.translational.input=t;j.rotational.input=rinput
        end
        Dojo.set_entries!(m)
    end
    iterations=count(e->e.phase==:fixed_barrier_newton,local_opts.trace)
    valid=selected!==nothing
    Dojo._solver_trace!(opts,(;phase=:vjp_snapshot_refinement,μ=mu,
        residual_before=r0,barrier_before=b0,residual=r,barrier=b,iterations,
        tolerance,valid,error=error_text,from_snapshot=snapshot!==nothing))
    (;snapshot=selected,valid,iterations,residual=r,barrier=b)
end

"""Solve an independent fixed-positive-barrier model for one physical step.

The strict forward mechanism is never mutated by this helper.  It restores the
physical-step primal/dual anchor into a deep-copied mechanism, solves the
requested fixed `μ` model to its own certificate, and evaluates the complete
minimal state/control KKT Jacobian at that converged state.  This is the
training path for `gradient_vjp_source=:independent_relaxed`; the older
`:relaxed` mode continues to replay a previously captured continuation point.
"""
function ant_independent_relaxed_vjp(env, current, action, cfg, opts,
        physical_anchor)
    target_mu=hasproperty(opts,:gradient_vjp_mu) ? opts.gradient_vjp_mu : 0.0
    target_mu>0 || throw(ArgumentError("independent relaxed VJP requires positive gradient_vjp_mu"))
    rm=deepcopy(env.mechanism)
    Dojo.restore_restoration_point!(rm,physical_anchor)
    u=[zeros(6);Float64.(ant_dflex_action(action;cfg))]
    Dojo.set_maximal_state!(rm,Dojo.minimal_to_maximal(rm,current))
    Dojo.set_input!(rm,u)
    local_opts=deepcopy(opts)
    local_opts.fixed_barrier=target_mu
    local_opts.fixed_barrier_stages=1
    local_opts.restoration_strategy=:legacy
    local_opts.warm_start=false
    local_opts.trace=Any[]
    local_opts.trace_active_set=true
    local_opts.continuation_snapshots=Any[]
    status=:failed;error_text=""
    try
        status=Dojo.mehrotra!(rm;opts=local_opts)
    catch err
        error_text=sprint(showerror,err)
    end
    residual=Dojo.residual_violation(rm)
    barrier=Dojo.barrier_violation(rm)
    bilinear=Dojo.bilinear_violation(rm)
    full_residual,full_comp=ant_constraint_certificate(rm)
    relaxed_rtol=hasproperty(local_opts,:fixed_barrier_rtol) ? local_opts.fixed_barrier_rtol : local_opts.rtol
    relaxed_btol=hasproperty(local_opts,:fixed_barrier_btol) ? local_opts.fixed_barrier_btol : local_opts.btol
    converged=status==:success && isfinite(residual+barrier+full_residual+full_comp) &&
        residual<=relaxed_rtol && barrier<=relaxed_btol &&
        full_residual<=relaxed_rtol && full_comp<=relaxed_btol
    inputs=[(deepcopy(j.translational.input),deepcopy(j.rotational.input)) for j in rm.joints]
    snapshot=(;phase=:independent_fixed_mu,iteration=0,stage=1,μ=target_mu,
        residual,bilinear,barrier,state=Dojo.restoration_point(rm),inputs,converged)
    if !converged
        return (;valid=false,status,error=error_text,residual,barrier,bilinear,
            full_residual,full_comp,mu=target_mu,snapshot,trace=local_opts.trace,
            active_set=try ant_active_set_diagnostics(rm) catch; nothing end,
            A=nothing,B=nothing,relative_to_strict=NaN)
    end
    g=ant_implicit_state_jacobian_at_snapshot!(rm,current,u,snapshot;return_all=true)
    A,B=g.A,g.B
    all(isfinite,A) && all(isfinite,B) ||
        return (;valid=false,status=:nonfinite_vjp,error="nonfinite independent relaxed VJP",
            residual,barrier,bilinear,full_residual,full_comp,mu=target_mu,snapshot,
            trace=local_opts.trace,active_set=ant_active_set_diagnostics(rm),
            A=nothing,B=nothing,relative_to_strict=NaN)
    (;valid=true,status,residual,barrier,bilinear,full_residual,full_comp,mu=target_mu,
        snapshot,trace=local_opts.trace,active_set=ant_active_set_diagnostics(rm),A,B,
        relative_to_strict=NaN)
end

"""Hold one action for a control period, composing the implicit substep Jacobians.

Read derivatives BEFORE update_state!: the core derivative API expects current
configuration plus the solved next velocity, not an already advanced state.
Reject every unconverged substep. ANT_TRANSITION_AUDIT can log or veto a
transition but cannot override the strict residual/complementarity certificate.
"""
function ant_checked_transition!(env,state,action;cfg=AntDFlexCompatConfig(),gradients=true,
        previous_action=zeros(Float64,length(action)),
        opts=Dojo.SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000))
    cfg.active_set_gradient_policy in (:strict,:branch_or_skip,:skip) ||
        throw(ArgumentError("unsupported active-set gradient policy; unvalidated smoothing surrogate withdrawn"))
    !cfg.gradient_fallback || error("gradient_fallback has been removed")
    Dojo._validate_solver_options!(opts)
    gradient_vjp_source=opts.gradient_vjp_source
    gradient_vjp_mu=opts.gradient_vjp_mu
    gradient_vjp_source in (:strict,:relaxed,:independent_relaxed) ||
        throw(ArgumentError("unsupported gradient VJP source"))
    gradient_vjp_source==:strict || gradient_vjp_mu>0 ||
        throw(ArgumentError("relaxed VJP modes require a positive target μ"))
    m=env.mechanism
    isapprox(m.timestep,cfg.timestep/cfg.physics_substeps;rtol=1e-12) || error("physics config mismatch")
    all(isfinite,state) && all(isfinite,action) || throw(DomainError(action,"nonfinite transition input"))
    current=Float64.(state[1:28]);A=Matrix{Float64}(I,28,28);B=zeros(28,8)
    max_residual=0.;max_bilinear=0.;max_full_residual=0.;max_full_comp=0.;max_certificate_ratio=0.
    max_relaxed_barrier=0.;max_strict_bilinear=0.
    contact_state_gradient=zeros(Float64,28);contact_action_gradient=zeros(Float64,8)
    contact_vjp_valid=true
    pathwise_vjp_valid=true
    gradient_valid_all=true
    relaxed_certificate_all=true
    fixed_mode=hasproperty(opts,:fixed_barrier) && opts.fixed_barrier>0
    gradient_skipped_any=false
    branch_consistent=false
    branch_relative_error=NaN
    branch_side=:none
    gradient_vjp_relative_to_strict=NaN
    gradient_vjp_snapshot_mu=NaN
    gradient_vjp_snapshot_converged=false
    gradient_vjp_snapshot_residual=NaN
    gradient_vjp_snapshot_barrier=NaN
    gradient_vjp_same_physical_step=false
    gradient_vjp_independent_valid=true
    independent_relaxed_solve_count=0
    independent_relaxed_failures=0
    first_vjp_reason=:not_requested
    active_set_switch_count=0
    active_set_near_switch_count=0
    previous_action=Float64.(previous_action)
    length(previous_action)==length(action) || throw(DimensionMismatch("previous action length"))
    requested_action=Float64.(action)
    action_delta_limit=hasproperty(opts,:action_delta_limit) ? opts.action_delta_limit : Inf
    action_delta=requested_action.-previous_action
    action_delta_norm=norm(action_delta)
    action_delta_clipped=isfinite(action_delta_limit) && action_delta_norm>action_delta_limit
    effective_action=action_delta_clipped ?
        previous_action .+ (action_delta .* (action_delta_limit/action_delta_norm)) : requested_action
    action=effective_action
    homotopy_stages=hasproperty(opts,:action_homotopy_stages) ? opts.action_homotopy_stages : 1
    homotopy_start=hasproperty(opts,:action_homotopy_start) ? opts.action_homotopy_start : 0.1
    homotopy_fractions=homotopy_stages==1 ? (1.0,) :
        (homotopy_start, collect(range(homotopy_start,1.0;length=homotopy_stages))...)
    homotopy_fractions=unique(sort(collect(Float64.(homotopy_fractions))))
    u=[zeros(6);Float64.(ant_dflex_action(action;cfg))]
    trust_region_records=NamedTuple[]
    partial_action_accepted=false
    accepted_action=copy(action)
    accepted_fraction=1.0
    active_before=nothing
    active_after=nothing
    for k in 1:cfg.physics_substeps
        gradient_vjp_snapshot_mu=NaN
        gradient_vjp_snapshot_converged=false
        gradient_vjp_snapshot_residual=NaN
        gradient_vjp_snapshot_barrier=NaN
        gradient_vjp_same_physical_step=false
        # Keep the physical-step anchor so an independent relaxed VJP can be
        # solved from exactly the same state and primal/dual warm start as the
        # strict forward solve.
        physical_step_anchor=Dojo.restoration_point(m)
        active_before=nothing
        homotopy_records=NamedTuple[]
        warm_start_saved=hasproperty(opts,:warm_start) ? opts.warm_start : false
        adaptive_trust=hasproperty(opts,:action_trust_region_adaptive) && opts.action_trust_region_adaptive
        if adaptive_trust
            strict_trust=hasproperty(opts,:action_trust_region_strict) && opts.action_trust_region_strict
            strict_fractions = strict_trust ?
                [Float64(f) for f in opts.action_trust_region_anchor_fractions if isfinite(f) && f > 0] :
                Float64[]
            isempty(strict_fractions) && strict_trust &&
                throw(ArgumentError("strict action trust-region requires positive candidate fractions"))
            strict_zero_fallback = strict_trust && hasproperty(opts,:action_trust_region_zero_fallback) &&
                opts.action_trust_region_zero_fallback
            candidate_index=1
            zero_candidate=false
            η=strict_trust ? strict_fractions[1] :
                (hasproperty(opts,:action_trust_region_initial) ? opts.action_trust_region_initial : 0.1)
            ηmin=hasproperty(opts,:action_trust_region_min) ? opts.action_trust_region_min : 1e-3
            growth=hasproperty(opts,:action_trust_region_growth) ? opts.action_trust_region_growth : 1.5
            shrink=hasproperty(opts,:action_trust_region_shrink) ? opts.action_trust_region_shrink : 0.5
            max_attempts=strict_trust ? min(
                hasproperty(opts,:action_trust_region_max_attempts) ? opts.action_trust_region_max_attempts : 20,
                length(strict_fractions) + (strict_zero_fallback ? 1 : 0)) :
                (hasproperty(opts,:action_trust_region_max_attempts) ? opts.action_trust_region_max_attempts : 20)
            attempt=0
            accepted_this_substep=false
            substep_checkpoint=Dojo.restoration_point(m)
            while true
                attempt+=1
                if attempt>max_attempts && accepted_this_substep
                    # A feasible candidate was already found.  The attempt
                    # budget must never discard it merely because the growth
                    # schedule would request another trial.
                    action=copy(accepted_action)
                    partial_action_accepted=accepted_fraction < 1.0-1e-12
                    break
                end
                attempt>max_attempts && throw(AntSimulationError(k,:trust_region_exhausted,Inf,Inf,Inf))
                checkpoint=Dojo.restoration_point(m)
                stage_action=zero_candidate ? zeros(Float64,length(action)) :
                    previous_action .+ η .* (action.-previous_action)
                stage_u=[zeros(6);Float64.(ant_dflex_action(stage_action;cfg))]
                Dojo.set_maximal_state!(m,Dojo.minimal_to_maximal(m,current));Dojo.set_input!(m,stage_u)
                active_before===nothing && (active_before=ant_active_set_diagnostics(m))
                if opts.trace!==nothing
                    attempt==1 && empty!(opts.trace)
                    push!(opts.trace,(phase=:physical_substep,substep=k,homotopy_stage=attempt,
                        homotopy_fraction=η,warm_start=true))
                end
                ok=false; status=:failed; residual_h=Inf; bilinear_h=Inf; full_residual_h=Inf; full_comp_h=Inf; relaxed_barrier_h=Inf
                failure_type=:not_attempted; error_text=""
                trace_start = opts.trace === nothing ? 0 : length(opts.trace)
                try
                    old_warm=hasproperty(opts,:warm_start) ? opts.warm_start : false
                    hasproperty(opts,:warm_start) && (opts.warm_start=true)
                    hasproperty(opts,:continuation_snapshots) && opts.continuation_snapshots !== nothing &&
                        empty!(opts.continuation_snapshots)
                    status=Dojo.mehrotra!(m;opts)
                    hasproperty(opts,:warm_start) && (opts.warm_start=old_warm)
                    residual_h=Dojo.residual_violation(m);bilinear_h=Dojo.bilinear_violation(m)
                    full_residual_h,full_comp_h=ant_constraint_certificate(m)
                    relaxed_barrier_h=Dojo.barrier_violation(m)
                    certificate_barrier_h = strict_trust ? bilinear_h : relaxed_barrier_h
                    certificate_rtol_h = strict_trust ? opts.rtol : opts.fixed_barrier_rtol
                    certificate_btol_h = strict_trust ? opts.btol : opts.fixed_barrier_btol
                    ok=isfinite(residual_h+certificate_barrier_h+full_residual_h+full_comp_h) &&
                        residual_h<=certificate_rtol_h && certificate_barrier_h<=certificate_btol_h &&
                        full_residual_h<=certificate_rtol_h && full_comp_h<=certificate_btol_h
                    failure_type=ok ? :none :
                        !isfinite(residual_h+certificate_barrier_h+full_residual_h+full_comp_h) ? :nonfinite_certificate :
                        residual_h > certificate_rtol_h ? :residual_certificate :
                        certificate_barrier_h > certificate_btol_h ? (strict_trust ? :bilinear_certificate : :barrier_certificate) :
                        full_residual_h > certificate_rtol_h ? :full_residual_certificate :
                        full_comp_h > certificate_btol_h ? :full_complementarity_certificate :
                        :relaxed_certificate
                catch err
                    ok=false
                    failure_type=err isa LinearAlgebra.SingularException ? :singular_kkt :
                        err isa DomainError ? :domain_error : :solver_exception
                    error_text=sprint(showerror,err)
                end
                active_after_stage=try ant_active_set_diagnostics(m).signature catch; "unavailable" end
                active_after_diag=try ant_active_set_diagnostics(m) catch; nothing end
                newton_events = opts.trace === nothing ? Any[] :
                    copy(opts.trace[(trace_start + 1):end])
                newton_events = filter(e -> hasproperty(e, :phase) &&
                    e.phase in (:fixed_barrier_newton, :corrector, :restoration_newton,
                        :adaptive_newton), newton_events)
                newton_alphas = [e.α for e in newton_events if hasproperty(e, :α)]
                newton_backtracks = [e.backtracks for e in newton_events if hasproperty(e, :backtracks)]
                newton_merits = [e.merit for e in newton_events if hasproperty(e, :merit)]
                stored_newton_events = hasproperty(opts, :trace_store_newton_events) &&
                    opts.trace_store_newton_events ? newton_events : Any[]
                push!(trust_region_records,(substep=k,stage=attempt,fraction=η,
                    residual=residual_h,bilinear=bilinear_h,relaxed_barrier=relaxed_barrier_h,
                    full_residual=full_residual_h,full_comp=full_comp_h,
                    active_before=active_before===nothing ? "unavailable" : active_before.signature,
                    active_after=active_after_stage,
                    slack_before=active_before===nothing ? "unavailable" : active_before.slack_values,
                    dual_before=active_before===nothing ? "unavailable" : active_before.dual_values,
                    slack_after=active_after_diag===nothing ? "unavailable" : active_after_diag.slack_values,
                    dual_after=active_after_diag===nothing ? "unavailable" : active_after_diag.dual_values,
                    accepted=ok,failure_type,error=error_text,
                    action_delta_norm=norm(stage_action.-previous_action),
                    newton_events=stored_newton_events,newton_count=length(newton_events),
                    newton_last_alpha=isempty(newton_alphas) ? NaN : newton_alphas[end],
                    newton_max_backtracks=isempty(newton_backtracks) ? -1 : maximum(newton_backtracks),
                    newton_last_merit=isempty(newton_merits) ? NaN : newton_merits[end],
                    state_restoration=false,restoration_anchor=:none))
                push!(homotopy_records,(stage=attempt,fraction=η,status,residual=residual_h,
                    bilinear=bilinear_h,relaxed_barrier=relaxed_barrier_h,
                    full_residual=full_residual_h,full_comp=full_comp_h,
                    relaxed_ok=strict_trust ? ok : ok,strict_ok=strict_trust && ok))
                Dojo._solver_trace!(opts,(;phase=:action_trust_region,substep=k,stage=attempt,
                    fraction=η,μ=m.μ,residual=residual_h,bilinear=bilinear_h,
                    relaxed_barrier=relaxed_barrier_h,full_residual=full_residual_h,
                    full_comp=full_comp_h,active_before=active_before===nothing ? "unavailable" : active_before.signature,
                    active_after=active_after_stage,
                    slack_before=active_before===nothing ? "unavailable" : active_before.slack_values,
                    dual_before=active_before===nothing ? "unavailable" : active_before.dual_values,
                    slack_after=active_after_diag===nothing ? "unavailable" : active_after_diag.slack_values,
                    dual_after=active_after_diag===nothing ? "unavailable" : active_after_diag.dual_values,
                    accepted=ok,failure_type,
                    action_delta_norm=norm(stage_action.-previous_action));mechanism=m)
                if ok
                    accepted_action=copy(stage_action)
                    accepted_fraction=η
                    accepted_this_substep=true
                    if strict_trust || η >= 1.0-1e-12
                        break
                    end
                    η=min(1.0,η*growth)
                else
                    Dojo.restore_restoration_point!(m,checkpoint)
                    # Once the full requested action fails, the preceding
                    # certified candidate is the largest feasible action on
                    # this monotone continuation path. Commit it instead of
                    # repeatedly retrying the same rejected endpoint. The
                    # mechanism is already restored to that candidate by the
                    # checkpoint above, and `action` is updated so gradients,
                    # state advancement, and the returned action agree.
                    if accepted_this_substep
                        action=copy(accepted_action)
                        partial_action_accepted=accepted_fraction < 1.0-1e-12
                        break
                    end
                    if strict_trust
                        candidate_index += 1
                        if candidate_index > length(strict_fractions)
                            if strict_zero_fallback && !zero_candidate
                                zero_candidate=true
                                η=0.0
                                continue
                            end
                            throw(AntSimulationError(k,:trust_region_exhausted,
                                residual_h,bilinear_h,full_residual_h))
                        end
                        η=strict_fractions[candidate_index]
                        continue
                    end
                    η*=shrink
                    if η<ηmin
                        state_restore = !strict_trust && hasproperty(opts,:action_trust_region_state_restoration) &&
                            opts.action_trust_region_state_restoration
                        restored_anchor=false
                        if state_restore
                            # Restore the physical-step anchor before trying a
                            # safe action. This is deliberately certificate
                            # preserving: no action is committed unless the
                            # same relaxed certificate passes.
                            anchor_fractions = hasproperty(opts,:action_trust_region_anchor_fractions) ?
                                opts.action_trust_region_anchor_fractions : (1.0, 0.75, 0.5, 0.25, 0.125, 0.0)
                            all(isfinite, anchor_fractions) && all(f -> 0.0 <= f <= 1.0, anchor_fractions) ||
                                throw(ArgumentError("action trust-region anchor fractions must lie in [0,1]"))
                            anchor_actions=Tuple(previous_action .+
                                fraction .* (action .- previous_action) for fraction in anchor_fractions)
                            # Evaluate every anchor and commit the largest
                            # certified action.  The old implementation
                            # stopped at the first feasible anchor, which
                            # could select a zero-action fallback even when a
                            # larger motion was feasible later in the list.
                            best_anchor_fraction=-Inf
                            best_anchor_action=nothing
                            best_anchor_point=nothing
                            anchor_selection=hasproperty(opts,:action_trust_region_anchor_selection) ?
                                opts.action_trust_region_anchor_selection : :first_feasible
                            for (anchor_index,anchor_action) in enumerate(anchor_actions)
                                anchor_fraction=anchor_fractions[anchor_index]
                                Dojo.restore_restoration_point!(m,substep_checkpoint)
                                Dojo.set_maximal_state!(m,Dojo.minimal_to_maximal(m,current))
                                anchor_u=[zeros(6);Float64.(ant_dflex_action(anchor_action;cfg))]
                                Dojo.set_input!(m,anchor_u)
                                anchor_status=:failed; anchor_residual=Inf; anchor_bilinear=Inf
                                anchor_full_residual=Inf; anchor_full_comp=Inf; anchor_barrier=Inf
                                anchor_failure=:state_restoration_failed; anchor_error=""
                                anchor_ok=false
                                try
                                    anchor_status=Dojo.mehrotra!(m;opts)
                                    anchor_residual=Dojo.residual_violation(m)
                                    anchor_bilinear=Dojo.bilinear_violation(m)
                                    anchor_full_residual,anchor_full_comp=ant_constraint_certificate(m)
                                    anchor_barrier=Dojo.barrier_violation(m)
                                    anchor_ok=isfinite(anchor_residual+anchor_barrier+
                                        anchor_full_residual+anchor_full_comp) &&
                                        anchor_residual<=opts.fixed_barrier_rtol &&
                                        anchor_barrier<=opts.fixed_barrier_btol &&
                                        anchor_full_residual<=opts.fixed_barrier_rtol &&
                                        anchor_full_comp<=opts.fixed_barrier_btol
                                    anchor_failure=anchor_ok ? :none :
                                        anchor_residual>opts.fixed_barrier_rtol ? :residual_certificate :
                                        anchor_barrier>opts.fixed_barrier_btol ? :barrier_certificate :
                                        anchor_full_residual>opts.fixed_barrier_rtol ? :full_residual_certificate :
                                        :full_complementarity_certificate
                                catch err
                                    anchor_ok=false
                                    anchor_failure=err isa LinearAlgebra.SingularException ? :singular_kkt :
                                        err isa DomainError ? :domain_error : :solver_exception
                                    anchor_error=sprint(showerror,err)
                                end
                                anchor_active=try ant_active_set_diagnostics(m) catch; nothing end
                                anchor_label=anchor_fraction==0.0 ? :zero_action :
                                    anchor_fraction==1.0 ? :previous_action : :scaled_previous_action
                                push!(trust_region_records,(substep=k,stage=attempt+anchor_index,
                                    fraction=anchor_fraction,residual=anchor_residual,bilinear=anchor_bilinear,
                                    relaxed_barrier=anchor_barrier,full_residual=anchor_full_residual,
                                    full_comp=anchor_full_comp,
                                    active_before=active_before===nothing ? "unavailable" : active_before.signature,
                                    active_after=anchor_active===nothing ? "unavailable" : anchor_active.signature,
                                    slack_before=active_before===nothing ? "unavailable" : active_before.slack_values,
                                    dual_before=active_before===nothing ? "unavailable" : active_before.dual_values,
                                    slack_after=anchor_active===nothing ? "unavailable" : anchor_active.slack_values,
                                    dual_after=anchor_active===nothing ? "unavailable" : anchor_active.dual_values,
                                    accepted=anchor_ok,failure_type=anchor_failure,error=anchor_error,
                                    action_delta_norm=norm(anchor_action.-previous_action),
                                    newton_events=Any[],newton_count=0,newton_last_alpha=NaN,
                                    newton_max_backtracks=-1,newton_last_merit=NaN,
                                    state_restoration=true,
                                    restoration_anchor=anchor_label))
                                if anchor_ok
                                    # Fraction is measured along the
                                    # requested-action direction from the
                                    # previous executed action.  Maximizing it
                                    # preserves as much motion as the solver
                                    # can certify; zero action is therefore
                                    # selected only when no nonzero anchor
                                    # passes.
                                    if anchor_fraction > best_anchor_fraction
                                        best_anchor_fraction=anchor_fraction
                                        best_anchor_action=copy(anchor_action)
                                        best_anchor_point=Dojo.restoration_point(m)
                                    end
                                    if anchor_selection == :first_feasible
                                        # Keep the already solved first
                                        # feasible anchor in place for the
                                        # historical path; no extra restore is
                                        # needed and this avoids perturbing the
                                        # warm-start state by a deepcopy.
                                        action=copy(anchor_action)
                                        accepted_action=copy(anchor_action)
                                        accepted_fraction=anchor_fraction
                                        partial_action_accepted=accepted_fraction < 1.0-1e-12
                                        restored_anchor=true
                                        break
                                    end
                                end
                            end
                            if !restored_anchor && best_anchor_point !== nothing
                                Dojo.restore_restoration_point!(m,best_anchor_point)
                                action=copy(best_anchor_action)
                                accepted_action=copy(best_anchor_action)
                                accepted_fraction=best_anchor_fraction
                                partial_action_accepted=accepted_fraction < 1.0-1e-12
                                # restoration_point does not include the
                                # applied input; restore it to match the
                                # selected physical state before the final
                                # certificate and returned transition.
                                Dojo.set_input!(m,[zeros(6);Float64.(ant_dflex_action(action;cfg))])
                                restored_anchor=true
                            end
                        end
                        restored_anchor || throw(AntSimulationError(k,:trust_region_exhausted,
                            residual_h,bilinear_h,full_residual_h))
                        restored_anchor && break
                    end
                end
            end
        elseif homotopy_stages==1
            Dojo.set_maximal_state!(m,Dojo.minimal_to_maximal(m,current))
            Dojo.set_input!(m,u)
            active_before=ant_active_set_diagnostics(m)
            if opts.trace!==nothing
                empty!(opts.trace)
                push!(opts.trace,(phase=:physical_substep,substep=k,warm_start=opts.warm_start))
            end
            hasproperty(opts,:continuation_snapshots) && opts.continuation_snapshots !== nothing &&
                empty!(opts.continuation_snapshots)
            status=Dojo.mehrotra!(m;opts)
            residual_h=Dojo.residual_violation(m);bilinear_h=Dojo.bilinear_violation(m)
            full_residual_h,full_comp_h=ant_constraint_certificate(m)
            fixed_barrier_h=hasproperty(opts,:fixed_barrier) ? opts.fixed_barrier : 0.0
            fixed_mode_h=fixed_barrier_h>0
            relaxed_barrier_h=fixed_mode_h ? Dojo.barrier_violation(m) : bilinear_h
            relaxed_rtol_h=fixed_mode_h ? (hasproperty(opts,:fixed_barrier_rtol) ? opts.fixed_barrier_rtol : opts.rtol) : opts.rtol
            relaxed_btol_h=fixed_mode_h ? (hasproperty(opts,:fixed_barrier_btol) ? opts.fixed_barrier_btol : opts.btol) : opts.btol
            relaxed_ok_h=isfinite(residual_h+relaxed_barrier_h+full_residual_h+full_comp_h) &&
                residual_h<=relaxed_rtol_h && relaxed_barrier_h<=relaxed_btol_h &&
                full_residual_h<=relaxed_rtol_h && full_comp_h<=relaxed_btol_h
            strict_ok_h=isfinite(residual_h+bilinear_h+full_residual_h+full_comp_h) &&
                residual_h<=opts.rtol && bilinear_h<=opts.btol &&
                full_residual_h<=opts.rtol && full_comp_h<=opts.btol
            push!(homotopy_records,(stage=1,fraction=1.0,status,residual=residual_h,
                bilinear=bilinear_h,relaxed_barrier=relaxed_barrier_h,
                full_residual=full_residual_h,full_comp=full_comp_h,
                relaxed_ok=relaxed_ok_h,strict_ok=strict_ok_h))
            !relaxed_ok_h && throw(AntSimulationError(k,status,residual_h,bilinear_h,full_residual_h))
        end
        if homotopy_stages>1
        for (h,η) in enumerate(homotopy_fractions)
            stage_action=previous_action .+ η .* (Float64.(action).-previous_action)
            stage_u=[zeros(6);Float64.(ant_dflex_action(stage_action;cfg))]
            Dojo.set_maximal_state!(m,Dojo.minimal_to_maximal(m,current))
            Dojo.set_input!(m,stage_u)
            h==1 && (active_before=ant_active_set_diagnostics(m))
            # Reuse the previous homotopy stage's primal/dual solution. The
            # first stage respects the caller's setting; later stages need a
            # warm start even when the caller disabled cross-step warm starts.
            hasproperty(opts,:warm_start) && (opts.warm_start = h > 1 ? true : warm_start_saved)
            if opts.trace!==nothing
                h==1 && empty!(opts.trace) # retain only this substep, bounded across long training
                push!(opts.trace,(phase=:physical_substep,substep=k,homotopy_stage=h,
                    homotopy_fraction=η,warm_start=opts.warm_start))
            end
            hasproperty(opts,:continuation_snapshots) && opts.continuation_snapshots !== nothing &&
                empty!(opts.continuation_snapshots)
            status=Dojo.mehrotra!(m;opts)
            residual_h=Dojo.residual_violation(m);bilinear_h=Dojo.bilinear_violation(m)
            full_residual_h,full_comp_h=ant_constraint_certificate(m)
            fixed_barrier_h=hasproperty(opts,:fixed_barrier) ? opts.fixed_barrier : 0.0
            fixed_mode_h=fixed_barrier_h>0
            relaxed_barrier_h=fixed_mode_h ? Dojo.barrier_violation(m) : bilinear_h
            relaxed_rtol_h=fixed_mode_h ? (hasproperty(opts,:fixed_barrier_rtol) ? opts.fixed_barrier_rtol : opts.rtol) : opts.rtol
            relaxed_btol_h=fixed_mode_h ? (hasproperty(opts,:fixed_barrier_btol) ? opts.fixed_barrier_btol : opts.btol) : opts.btol
            relaxed_ok_h=isfinite(residual_h+relaxed_barrier_h+full_residual_h+full_comp_h) &&
                residual_h<=relaxed_rtol_h && relaxed_barrier_h<=relaxed_btol_h &&
                full_residual_h<=relaxed_rtol_h && full_comp_h<=relaxed_btol_h
            strict_ok_h=isfinite(residual_h+bilinear_h+full_residual_h+full_comp_h) &&
                residual_h<=opts.rtol && bilinear_h<=opts.btol &&
                full_residual_h<=opts.rtol && full_comp_h<=opts.btol
            push!(homotopy_records,(stage=h,fraction=η,status,residual=residual_h,
                bilinear=bilinear_h,relaxed_barrier=relaxed_barrier_h,
                full_residual=full_residual_h,full_comp=full_comp_h,
                relaxed_ok=relaxed_ok_h,strict_ok=strict_ok_h))
            Dojo._solver_trace!(opts,(;phase=:action_homotopy,substep=k,stage=h,
                fraction=η,μ=m.μ,residual=residual_h,bilinear=bilinear_h,
                relaxed_barrier=relaxed_barrier_h,full_residual=full_residual_h,
                full_comp=full_comp_h,relaxed_ok=relaxed_ok_h,strict_ok=strict_ok_h);
                mechanism=m)
            if !relaxed_ok_h
                throw(AntSimulationError(k,status,residual_h,bilinear_h,full_residual_h))
            end
        end
        end
        hasproperty(opts,:warm_start) && (opts.warm_start = warm_start_saved)
        # The last homotopy stage is the actual transition.  Intermediate
        # stages only prepare the primal/dual solution and do not advance time.
        u=[zeros(6);Float64.(ant_dflex_action(action;cfg))]
        status=homotopy_records[end].status
        residual=Dojo.residual_violation(m);bilinear=Dojo.bilinear_violation(m)
        full_residual,full_comp=ant_constraint_certificate(m)
        Dojo._solver_trace!(opts,(;phase=:certificate,μ=m.μ,residual,bilinear,
            full_residual,full_comp,status,merit=max(residual/opts.rtol,bilinear/opts.btol));mechanism=m)
        # mehrotra! checks success at the start of each iteration, so the final
        # allowed iteration can satisfy both tolerances while returning :failed.
        # The residual certificate is authoritative; do not relax either bound.
        fixed_barrier=hasproperty(opts,:fixed_barrier) ? opts.fixed_barrier : 0.0
        fixed_mode = fixed_barrier>0
        relaxed_barrier=fixed_mode ? Dojo.barrier_violation(m) : bilinear
        relaxed_rtol=fixed_mode ? (hasproperty(opts,:fixed_barrier_rtol) ? opts.fixed_barrier_rtol : opts.rtol) : opts.rtol
        relaxed_btol=fixed_mode ? (hasproperty(opts,:fixed_barrier_btol) ? opts.fixed_barrier_btol : opts.btol) : opts.btol
        relaxed_ok=isfinite(residual+relaxed_barrier+full_residual+full_comp) &&
            residual<=relaxed_rtol && relaxed_barrier<=relaxed_btol &&
            full_residual<=relaxed_rtol && full_comp<=relaxed_btol
        relaxed_certificate_all &= relaxed_ok
        strict_ok=isfinite(residual+bilinear+full_residual+full_comp) &&
                residual<=opts.rtol && bilinear<=opts.btol &&
                full_residual<=opts.rtol && full_comp<=opts.btol
        paper_ok=!fixed_mode && ant_forward_certificate_valid(status, residual,
            bilinear, full_residual, full_comp, opts)
        forward_ok=fixed_mode ? relaxed_ok :
            (hasproperty(opts,:forward_acceptance) && opts.forward_acceptance==:paper ? paper_ok : strict_ok)
        audit=ant_transition_audit()
        # Always emit diagnostics, including for rejected steps. A callback
        # returning true must not weaken the physical certificate.
        audit_ok=audit===nothing ? true : audit(m,opts,status,(residual,bilinear,full_residual,full_comp))
        if !forward_ok || !audit_ok
            throw(AntSimulationError(k,status,residual,bilinear,full_residual))
        end
        max_residual=max(max_residual,residual);max_bilinear=max(max_bilinear,bilinear)
        max_relaxed_barrier=max(max_relaxed_barrier,relaxed_barrier)
        max_strict_bilinear=max(max_strict_bilinear,bilinear)
        max_full_residual=max(max_full_residual,full_residual)
        max_full_comp=max(max_full_comp,full_comp)
        max_certificate_ratio=max(max_certificate_ratio,
            residual/relaxed_rtol,relaxed_barrier/relaxed_btol,
            full_residual/relaxed_rtol,full_comp/relaxed_btol)
        active_after=ant_active_set_diagnostics(m)
        active_set_changed=ant_active_set_changed(active_before,active_after)
        active_set_near_switch=active_before.near_switch || active_after.near_switch
        active_set_switch_count += active_set_changed
        active_set_near_switch_count += active_set_near_switch
        derivative_active_set_valid=fixed_mode ?
            (!active_before.near_switch && !active_after.near_switch) :
            (!active_before.near_switch && !active_after.near_switch && !active_set_changed)
        step_vjp_reason=:not_requested
        vjp_clamp_valid=true
        vjp_active_set_valid=derivative_active_set_valid
        if gradients
            A_before=copy(A);B_before=copy(B)
            contact_snapshot=nothing
            # Relaxed gradients must not depend on factorizing a possibly
            # singular strict endpoint. Strict comparisons are diagnostics only.
            Ak_strict=zeros(28,28);Bk_strict_full=zeros(28,14);Sk=nothing;Uk=nothing
            if gradient_vjp_source==:strict
                if opts.continuation_schedule==:paper
                    g=ant_implicit_gradients!(m,current,u)
                    Ak_strict,Bk_strict_full,Sk,Uk=g.A,g.B,g.state_solution,g.control_solution
                else
                    _,Bk_strict_full=Dojo.get_minimal_gradients!(m)
                    Ak_strict,Sk=ant_implicit_state_jacobian!(m,current,u;return_solution_jacobian=true)
                end
            end
            Ak=Ak_strict;Bk_full=Bk_strict_full
            if gradient_vjp_source==:relaxed
                snapshot=ant_select_continuation_snapshot(
                    hasproperty(opts,:continuation_snapshots) ? opts.continuation_snapshots : nothing,
                    gradient_vjp_mu;physical_state=Dojo.get_maximal_state(m),
                    inputs=[(j.translational.input,j.rotational.input) for j in m.joints],
                    applied_impulses=[(b.state.JF2,b.state.Jτ2) for b in m.bodies])
                refinement_failed=false
                if opts.gradient_snapshot_refine
                    refined=ant_refine_continuation_snapshot!(m,snapshot;opts,target_mu=gradient_vjp_mu,
                        tolerance=opts.gradient_snapshot_tolerance,max_iter=opts.gradient_snapshot_max_iter)
                    snapshot=refined.snapshot
                    refinement_failed=!refined.valid
                end
                if snapshot===nothing
                    derivative_active_set_valid=false;vjp_active_set_valid=false
                    step_vjp_reason=refinement_failed ? :relaxed_snapshot_refinement_failed : :no_converged_continuation_snapshot
                else
                    g=ant_implicit_state_jacobian_at_snapshot!(m,current,u,snapshot;return_all=true)
                    Ak_relaxed,Bk_relaxed_full=g.A,g.B
                    # A valid positive-barrier gradient must not depend on
                    # factorizing a possibly singular hard endpoint. Compare
                    # strict/relaxed VJPs in the offline comparison scripts.
                    gradient_vjp_relative_to_strict=NaN
                    gradient_vjp_snapshot_mu=snapshot.μ
                    gradient_vjp_snapshot_converged=snapshot.converged
                    gradient_vjp_snapshot_residual=hasproperty(snapshot,:residual) ? snapshot.residual : NaN
                    gradient_vjp_snapshot_barrier=hasproperty(snapshot,:barrier) ? snapshot.barrier : NaN
                    # The snapshot vector is cleared at the beginning of every
                    # physical substep, so a selected point is tied to this step.
                    gradient_vjp_same_physical_step=true
                    contact_snapshot=snapshot
                    # Positive κ removes the hard complementarity kink.  Its VJP
                    # remains admissible even when the strict endpoint's active
                    # set label changed or is near a switch.
                    derivative_active_set_valid=true
                    vjp_active_set_valid=true
                    step_vjp_reason=:relaxed_snapshot
                    Ak=Ak_relaxed;Bk_full=Bk_relaxed_full
                end
            elseif gradient_vjp_source==:independent_relaxed
                independent_relaxed_solve_count += 1
                independent=ant_independent_relaxed_vjp(env,current,action,cfg,opts,
                    physical_step_anchor)
                gradient_vjp_snapshot_mu=independent.mu
                gradient_vjp_snapshot_converged=independent.valid
                gradient_vjp_snapshot_residual=independent.residual
                gradient_vjp_snapshot_barrier=independent.barrier
                gradient_vjp_same_physical_step=independent.valid
                if independent.valid
                    contact_snapshot=independent.snapshot
                    Ak=independent.A;Bk_full=independent.B
                    # The positive-barrier KKT system has a smooth local
                    # branch even when the strict forward solve changes its
                    # active-set label.  The independent solve itself is the
                    # differentiability gate for this mode.
                    derivative_active_set_valid=true
                    vjp_active_set_valid=true
                    gradient_vjp_independent_valid &= true
                else
                    independent_relaxed_failures += 1
                    gradient_vjp_independent_valid=false
                    derivative_active_set_valid=false
                    vjp_active_set_valid=false
                    step_vjp_reason=:independent_relaxed_solve_failed
                    Ak=zeros(size(Ak_strict));Bk_full=zeros(size(Bk_strict_full))
                end
            end
            size(Ak)==(28,28) && size(Bk_full)==(28,14) ||
                throw(DimensionMismatch("simulator Jacobians must be full state/control matrices"))
            Bk=Bk_full[:,7:14].*reshape(ant_control_scale(action,cfg),1,:)
            all(isfinite,Ak) && all(isfinite,Bk) || throw(DomainError(k,"nonfinite simulator Jacobian"))
            if cfg.contact_reward_weight != 0 && gradient_vjp_source!=:strict && contact_snapshot===nothing
                contact_vjp_valid=false
            elseif cfg.contact_reward_weight != 0
                cv=contact_snapshot===nothing ? ant_contact_cost_vjp(env,action,cfg;
                    solution_state_jacobian=Sk,solution_control_jacobian=Uk,active_set_before=active_before) :
                    ant_contact_cost_vjp_at_snapshot(env,action,cfg,contact_snapshot,current,u)
                # `cv.state` is a column-vector gradient.  Contract it from
                # the left so the composed VJP remains a vector.
                contact_state_gradient=vec(cv.state' * A)
                contact_action_gradient=vec(cv.state' * B) .+ cv.action
                contact_vjp_valid &= cv.valid
                step_vjp_reason=cv.reason
                vjp_clamp_valid=cv.clamp_valid
                vjp_active_set_valid=cv.active_set_valid
            end
            B=Ak*B+Bk;A=Ak*A
        end
        if gradients && !derivative_active_set_valid && cfg.active_set_gradient_policy != :strict &&
                gradient_vjp_source == :strict
            if cfg.active_set_gradient_policy == :branch_or_skip
                left=ant_active_set_branch_vjp(env,current,action,cfg;
                    direction=:action,index=1,epsilon=cfg.active_set_branch_epsilon,
                    side=:minus,opts=opts)
                right=ant_active_set_branch_vjp(env,current,action,cfg;
                    direction=:action,index=1,epsilon=cfg.active_set_branch_epsilon,
                    side=:plus,opts=opts)
                if left.valid && right.valid
                    consistency=ant_branch_gradient_consistency(left.result,right.result;
                        tol=cfg.active_set_branch_consistency_tol)
                    branch_relative_error=consistency.relative_error
                    if consistency.consistent
                        chosen=cfg.active_set_branch_mode==:minus ? left.result :
                            cfg.active_set_branch_mode==:plus ? right.result : nothing
                        branchA=chosen===nothing ? (left.result.A+right.result.A)/2 : chosen.A
                        branchB=chosen===nothing ? (left.result.B+right.result.B)/2 : chosen.B
                        branch_cs=chosen===nothing ?
                            (left.result.contact_state_gradient+right.result.contact_state_gradient)/2 :
                            chosen.contact_state_gradient
                        branch_ca=chosen===nothing ?
                            (left.result.contact_action_gradient+right.result.contact_action_gradient)/2 :
                            chosen.contact_action_gradient
                        A=branchA*A_before
                        B=branchA*B_before+branchB
                        contact_state_gradient=vec(A_before' * branch_cs)
                        contact_action_gradient=vec(B_before' * branch_cs)+branch_ca
                        derivative_active_set_valid=true
                        contact_vjp_valid=true
                        vjp_clamp_valid=true
                        vjp_active_set_valid=true
                        branch_consistent=true
                        branch_side=cfg.active_set_branch_mode
                        step_vjp_reason=cfg.active_set_branch_mode==:average ?
                            :branch_average : Symbol(:branch_,cfg.active_set_branch_mode)
                    else
                        gradient_skipped_any=true
                        step_vjp_reason=:active_set_inconsistent
                    end
                else
                    gradient_skipped_any=true
                    step_vjp_reason=:active_set_branch_unavailable
                end
            elseif cfg.active_set_gradient_policy == :skip
                gradient_skipped_any=true
                step_vjp_reason=:active_set_switch
            end
        end

        if gradients && !derivative_active_set_valid && step_vjp_reason==:not_requested
            step_vjp_reason=:active_set_switch
        end
        pathwise_vjp_valid=!gradients ||
            (derivative_active_set_valid && contact_vjp_valid && vjp_clamp_valid)
        gradient_valid_all &= pathwise_vjp_valid
        gradient_skipped_any |= gradients && !pathwise_vjp_valid
        Dojo._solver_trace!(opts,(;phase=:vjp,substep=k,μ=m.μ,residual,bilinear,
            full_residual,full_comp,
            barrier_mode=fixed_mode ? :fixed_positive : :strict,
            barrier_mu=fixed_mode ? fixed_barrier : 0.0,
            relaxed_residual=residual,relaxed_barrier,
            strict_bilinear=bilinear,strict_full_comp=max(bilinear,full_comp),
            strict_certificate_valid=strict_ok,
            merit=max(residual/opts.rtol,bilinear/opts.btol,
                full_residual/opts.rtol,full_comp/opts.btol),
            active_set_before=active_before.signature,
            active_set_after=active_after.signature,
            slack_before=active_before.slack_values,
            dual_before=active_before.dual_values,
            slack_after=active_after.slack_values,
            dual_after=active_after.dual_values,
            active_set_changed,
            active_set_near_switch,
            vjp_valid=pathwise_vjp_valid,vjp_clamp_valid,vjp_active_set_valid,
            vjp_reason=step_vjp_reason,
            gradient_vjp_source,gradient_vjp_mu,gradient_vjp_snapshot_mu,
            gradient_vjp_snapshot_converged,gradient_vjp_snapshot_residual,
            gradient_vjp_snapshot_barrier,gradient_vjp_same_physical_step,
            gradient_vjp_relative_to_strict,
            gradient_skipped=!pathwise_vjp_valid,branch_consistent,branch_relative_error,
            branch_side);
            mechanism=m)
        if first_vjp_reason==:not_requested && step_vjp_reason != :not_requested
            first_vjp_reason=step_vjp_reason
        end
        if gradients && !pathwise_vjp_valid && cfg.active_set_gradient_policy==:strict
            message=step_vjp_reason==:active_set_switch ?
                "active-set switch is not differentiable" :
                step_vjp_reason==:no_converged_continuation_snapshot ?
                "no converged same-step continuation snapshot for relaxed VJP" :
                step_vjp_reason==:relaxed_snapshot_refinement_failed ?
                "positive-mu snapshot refinement did not meet its gradient certificate" :
                step_vjp_reason==:independent_relaxed_solve_failed ?
                "independent relaxed VJP solve failed" : "contact clamp kink is not differentiable"
            throw(DomainError(k,message))
        end
        for body in m.bodies
            Dojo.update_state!(body,m.timestep)
        end
        current=Float64.(DojoEnvironments.get_state(env)[1:28])
        all(isfinite,current) || throw(DomainError(k,"nonfinite simulator state"))
    end
        (;state=current,A,B,executed_action=action,requested_action,
        action_delta_clipped,action_delta_norm,
        action_trust_region_partial=partial_action_accepted,
        action_trust_region_fraction=accepted_fraction,
        active_set_before=active_before===nothing ? "unavailable" : active_before.signature,
        active_set_after=active_after===nothing ? "unavailable" : active_after.signature,
        active_set_slack_before=active_before===nothing ? "unavailable" : active_before.slack_values,
        active_set_dual_before=active_before===nothing ? "unavailable" : active_before.dual_values,
        active_set_slack_after=active_after===nothing ? "unavailable" : active_after.slack_values,
        active_set_dual_after=active_after===nothing ? "unavailable" : active_after.dual_values,
        action_trust_region_records=trust_region_records,
        max_residual,max_bilinear,max_full_residual,max_full_comp,max_certificate_ratio,
        max_relaxed_barrier,max_strict_bilinear,barrier_mode=(hasproperty(opts,:fixed_barrier) && opts.fixed_barrier>0 ? :fixed_positive : :strict),
        barrier_mu=(fixed_mode ? m.μ : 0.0),
        contact_state_gradient,contact_action_gradient,contact_vjp_valid,
        active_set_vjp_valid=gradient_valid_all,
        relaxed_certificate_valid=relaxed_certificate_all,
        strict_certificate_valid=(!fixed_mode && relaxed_certificate_all) ||
            (fixed_mode && max_strict_bilinear<=opts.btol &&
                max_full_residual<=opts.rtol && max_full_comp<=opts.btol),
        forward_certificate_valid=(!fixed_mode && hasproperty(opts,:forward_acceptance) &&
            opts.forward_acceptance==:paper) ?
            (max_residual<=opts.rtol && max_bilinear<=opts.continuation_kappa_tol &&
             max_full_residual<=opts.rtol && max_full_comp<=opts.continuation_kappa_tol) :
            ((!fixed_mode && max_residual<=opts.rtol && max_bilinear<=opts.btol &&
              max_full_residual<=opts.rtol && max_full_comp<=opts.btol) ||
             (fixed_mode && relaxed_certificate_all)),
        forward_acceptance=hasproperty(opts,:forward_acceptance) ? opts.forward_acceptance : :strict,
        vjp_reason=first_vjp_reason,
        gradient_skipped=gradient_skipped_any,branch_consistent,branch_relative_error,branch_side,
        gradient_vjp_source,gradient_vjp_mu,
        gradient_vjp_relative_to_strict,gradient_vjp_snapshot_mu,
        gradient_vjp_snapshot_converged,gradient_vjp_snapshot_residual,
        gradient_vjp_snapshot_barrier,gradient_vjp_same_physical_step,
        active_set_switch_count,active_set_near_switch_count,
        gradient_vjp_independent_valid,independent_relaxed_solve_count,
        independent_relaxed_failures)
end
function ant_dflex_step!(env,state,action;cfg::AntDFlexCompatConfig=AntDFlexCompatConfig(),k=1)
    ant_checked_transition!(env,state,action;cfg,gradients=false).state
end

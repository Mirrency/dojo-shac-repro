#= Offline gradient coverage. No training defaults or acceptance thresholds change.

Hard contact labels come from a separate strict solve. Positive-mu VJPs are
compared only with finite differences of the identical fixed-mu model.
=#
using Dojo, DojoEnvironments, LinearAlgebra, Random, TOML, ForwardDiff
isdefined(@__MODULE__,:AntDFlexCompatConfig) || include(joinpath(@__DIR__,"ant_dflex_compat.jl"))

coverage_config()=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
    dampers=50.,springs=25.,reward_mode="ars_velocity_balanced",contact_reward_weight=3.,
    height_reward_weight=.2,active_set_gradient_policy=:skip)
function coverage_options(mu)
    SolverOptions(rtol=1e-11,btol=1e-12,max_iter=1000,warm_start=true,
        restoration_mu_decay=.3,restoration_strategy=:legacy_then_adaptive,
        # Match the existing refinement's merit search for positive mu.
        # Paper Algorithm 2 remains the separate strict-forward path.
        continuation_schedule=mu>0 ? :legacy : :paper,continuation_kappa_tol=1e-12,
        fixed_barrier=mu,fixed_barrier_rtol=1e-11,fixed_barrier_btol=1e-11,
        gradient_vjp_source=:strict,trace=nothing)
end

function coverage_classification(base,minus,plus)
    all(s->s.ok,(base,minus,plus)) || return :solver_failure
    base.signature==minus.signature==plus.signature || return :crossing
    any(s->s.near_switch,(base,minus,plus)) && return :near_switch
    :within_active_set
end

function coverage_solve(env,x,a,cfg,mu;derivatives=false,anchor=nothing)
    e=deepcopy(env);m=e.mechanism;opts=coverage_options(mu)
    anchor===nothing || Dojo.restore_restoration_point!(m,anchor.point)
    u=[zeros(6);ant_dflex_action(a;cfg)]
    Dojo.set_maximal_state!(m,Dojo.minimal_to_maximal(m,x));Dojo.set_input!(m,u)
    try
        if anchor===nothing
            status=Dojo.mehrotra!(m;opts)
        else
            # Separate, explicitly root-seeded FD experiment. The same saved
            # numerical root initializes base and both perturbations; no
            # failed certificate is accepted and no production path changes.
            mu==anchor.mu && mu>0 || error("anchor must belong to the same positive-mu model")
            Dojo.set_solution!(m,anchor.solution);m.μ=mu;Dojo.set_entries!(m)
            # set_solution! only fills candidate slot [2]; line search starts
            # at slot [1]. set_maximal_state! has reset the body slots, so
            # synchronize them before a prepared Newton solve.
            Dojo.update!.(m.bodies);Dojo.update!.(m.joints);Dojo.update!.(m.contacts)
            status=Dojo._fixed_barrier_core!(m;opts,prepared=true)
        end
        r=Dojo.residual_violation(m);b=mu>0 ? Dojo.barrier_violation(m) : Dojo.bilinear_violation(m)
        eq,comp=ant_constraint_certificate(m)
        rt=mu>0 ? opts.fixed_barrier_rtol : opts.rtol
        bt=mu>0 ? opts.fixed_barrier_btol : opts.btol
        ok=isfinite(r+b+eq+comp) && r<=rt && b<=bt && eq<=rt && comp<=bt
        diag=ant_active_set_diagnostics(m)
        next=Dojo.maximal_to_minimal(m,Dojo.get_next_state(m))
        cost=ant_contact_cost(e)
        reward=ant_training_reward_terms(next,a;cfg,contact_cost=cost).total
        slip=0.
        for c in m.contacts
            c.impulses[2][1]>1e-6 || continue
            p=Dojo.get_body(m,c.parent_id);q=Dojo.get_body(m,c.child_id)
            xp,vp,qp,wp=Dojo.next_configuration_velocity(p.state,m.timestep)
            xc,vc,qc,wc=Dojo.next_configuration_velocity(q.state,m.timestep)
            vt=Dojo.relative_tangential_velocity(c.model,xp,qp,vp,wp,xc,qc,vc,wc)
            slip=max(slip,norm(vt))
        end
        reason=ok ? "" : "certificate_failed: status=$status residual=$r barrier=$b full_residual=$eq full_comp=$comp"
        base=(;ok,status,error=reason,env=e,state=next,cost,reward,residual=r,barrier=b,
            full_residual=eq,full_comp=comp,signature=diag.signature,near_switch=diag.near_switch,
            entries=diag.entries,slip,contact_count=count(s->s.kind==:contact && s.active,diag.entries),
            limit_count=count(s->s.kind==:joint && s.active,diag.entries))
        (!ok || !derivatives) && return base
        # Offline root derivative: the strict temporal training veto is NOT
        # overridden in production. Local hard-branch validity is classified
        # by the surrounding strict solves, never by this raw Jacobian alone.
        A,S=ant_implicit_state_jacobian!(m,x,u;return_solution_jacobian=true)
        _,Bfull=Dojo.get_minimal_gradients!(m)
        B=Bfull[:,7:14].*reshape(ant_control_scale(a,cfg),1,:)
        cv=ant_contact_cost_vjp(e,a,cfg;solution_state_jacobian=S,relaxed=mu>0)
        partials=ant_training_reward_partials(next,a;cfg,contact_cost=cost,contact_gradient_external=true)
        rx=A'*partials.state-cfg.contact_reward_weight*cv.state
        ra=B'*partials.state+partials.action-cfg.contact_reward_weight*cv.action
        merge(base,(;A,B,contact_state=cv.state,contact_action=cv.action,
            contact_valid=cv.valid,clamp_valid=cv.clamp_valid,reward_state=rx,reward_action=ra))
    catch err
        (err isa AntSimulationError || err isa DomainError || err isa LinearAlgebra.SingularException) || rethrow()
        (;ok=false,status=:failed,error=sprint(showerror,err),signature="",near_switch=false)
    end
end

coverage_csv(x)="\""*replace(string(x),'"'=>"\"\"")*"\""
function coverage_write_row(io,row)
    println(io,join(coverage_csv.(row),','));flush(io)
end

function generate_coverage_cases(out)
    mkpath(out);cfg=coverage_config();env=ant_dflex_make_environment(cfg)
    x=ant_dflex_reset!(env,cfg);initial=copy(x);a=zeros(8);samples=Dict{String,Any}[]
    function add(name,x,a;note="")
        r=coverage_solve(env,x,a,cfg,0.)
        println((;name,ok=r.ok,contacts=r.ok ? r.contact_count : -1,
            limits=r.ok ? r.limit_count : -1,near=r.near_switch,
            slip=r.ok ? r.slip : NaN));flush(stdout)
        push!(samples,Dict("name"=>name,"state"=>copy(x),"action"=>copy(a),"note"=>note))
        r
    end
    add("flight",x,a)
    landing=nothing
    for step in 1:15
        r=coverage_solve(env,x,a,cfg,0.)
        r.ok || error("fixture rollout failed at $step: $(r.error)")
        println((;step,height=x[3],contacts=r.contact_count,limits=r.limit_count));flush(stdout)
        landing===nothing && r.contact_count>0 && (landing=copy(x))
        x=r.state
    end
    landing===nothing && error("no landing observed")
    add("supported",x,a;note="ground supported, not assumed motionless")
    sliding=copy(x);sliding[7]=.5;sliding[8]=.15
    add("sliding",sliding,a;note="base lateral velocity; actual solved tangential slip is recorded")
    add("landing",landing,a)
    # Locate a genuine hard normal-contact boundary, independently of mu>0.
    function signed(h)
        y=copy(landing);y[3]=h;r=coverage_solve(env,y,a,cfg,0.)
        r.ok || error("contact boundary solve failed")
        contacts=filter(s->s.kind==:contact,r.entries)
        minimum(s.slack-s.dual for s in contacts)
    end
    lo=landing[3]-.05;hi=landing[3]+.1
    signed(lo)<0 && signed(hi)>0 || error("no boundary bracket")
    for _ in 1:36
        mid=(lo+hi)/2
        signed(mid)>0 ? (hi=mid) : (lo=mid)
    end
    height=(lo+hi)/2
    for (name,delta) in (("before_contact",1e-3),("contact_switch",0.),("after_contact",-1e-3))
        y=copy(landing);y[3]=height+delta
        add(name,y,a;note="normal-contact boundary located by strict slack-dual bisection")
    end
    # A supported pose with deliberately outward joint velocities tests
    # simultaneous limit activation without changing the joint-limit model.
    limits=copy(x)
    index=1
    for j in env.mechanism.joints
        n=length(Dojo.minimal_coordinates(env.mechanism,j))
        if Dojo.limits_length(j.rotational)>0
            limits[index]=only(j.rotational.joint_limits[2])-1e-4
            limits[index+n]=5.
        end
        index+=2n
    end
    add("multiple_limits",limits,a;note="upper joint bounds minus 1e-4, outward velocity 5 rad/s")
    open(joinpath(out,"cases.toml"),"w") do io
        TOML.print(string,io,Dict("cases"=>samples,"boundary_height"=>height,
            "config"=>Dict(string(k)=>getfield(cfg,k) for k in fieldnames(AntDFlexCompatConfig))))
    end
    samples
end

"""Predeclared local FD gate; hard switching neighborhoods are diagnostic only."""
function coverage_gate(mu,classification,root_ok,contact_valid,ad,fd,cad,cfd,rad,rfd)
    applicable=mu>0 || classification==:within_active_set
    relative_error=norm(ad-fd)/max(norm(ad),norm(fd),1e-12)
    absolute_error=norm(ad-fd,Inf)
    finite=all(isfinite,ad) && all(isfinite,fd) && all(isfinite,(cad,cfd,rad,rfd))
    state_pass=finite && (relative_error<=.005 || absolute_error<=1e-8)
    contact_pass=finite && isapprox(cad,cfd;rtol=.005,atol=1e-10)
    reward_pass=finite && isapprox(rad,rfd;rtol=.005,atol=1e-8)
    (;applicable,relative_error,absolute_error,state_pass,contact_pass,reward_pass,
        passed=applicable && root_ok && contact_valid && state_pass && contact_pass && reward_pass)
end

function coverage_directions()
    dirs=NamedTuple[]
    rng=MersenneTwister(42)
    for (name,ids) in (("position",1:3),("orientation",4:6),("linear_velocity",7:9),
            ("angular_velocity",10:12),("joint_position",13:2:27),("joint_velocity",14:2:28))
        d=zeros(28);d[ids]=randn(rng,length(ids));d/=norm(d)
        push!(dirs,(;name,kind=:state,seed=42,d))
    end
    push!(dirs,(name="height",kind=:state,seed=-1,d=[zeros(2);1.;zeros(25)]))
    for seed in (0,7,42),kind in (:state,:action)
        d=randn(MersenneTwister(seed),kind==:state ? 28 : 8);d/=norm(d)
        push!(dirs,(name=string(kind,"_dense_",seed),kind,seed,d))
    end
    dirs
end

coverage_perturb(x,a,d,h)=d.kind==:state ? (x+h*d.d,a) : (x,a+h*d.d)
function coverage_load(out)
    data=TOML.parsefile(joinpath(out,"cases.toml"))
    cfg=coverage_config();env=ant_dflex_make_environment(cfg);ant_dflex_reset!(env,cfg)
    env,cfg,data["cases"]
end

"""Persist scalar hard-model neighborhoods once; no relaxed labels classify hard switches."""
function coverage_strict_neighborhoods(out)
    env,cfg,cases=coverage_load(out);labels=Dict{String,Any}[]
    open(joinpath(out,"strict_neighborhoods.csv"),"w") do io
        coverage_write_row(io,("case","direction","epsilon","classification","side","ok",
            "residual","bilinear","near_switch","signature","slack_dual","error"))
        for c in cases
            x=Float64.(c["state"]);a=Float64.(c["action"])
            base=coverage_solve(env,x,a,cfg,0.)
            for d in coverage_directions(),h in (1e-4,1e-5,1e-6)
                p=coverage_solve(env,coverage_perturb(x,a,d,h)...,cfg,0.)
                n=coverage_solve(env,coverage_perturb(x,a,d,-h)...,cfg,0.)
                category=coverage_classification(base,n,p)
                push!(labels,Dict("case"=>c["name"],"direction"=>d.name,"epsilon"=>h,
                    "classification"=>string(category)))
                for (side,r) in (("base",base),("minus",n),("plus",p))
                    coverage_write_row(io,(c["name"],d.name,h,category,side,r.ok,
                        get(r,:residual,NaN),get(r,:barrier,NaN),r.near_switch,r.signature,
                        get(r,:entries,[]),r.error))
                end
            end
            println("strict neighborhoods: ",c["name"]);flush(stdout);GC.gc()
        end
    end
    open(joinpath(out,"strict_labels.toml"),"w") do io
        TOML.print(io,Dict("labels"=>labels))
    end
end

"""One process per mu; retain scalar rows only, including every failed certificate."""
function run_gradient_coverage(out,mu;case_names=nothing,anchor_provider=nothing,suffix="")
    env,cfg,cases=coverage_load(out)
    case_names===nothing || (cases=filter(c->c["name"] in case_names,cases))
    labels=Dict((r["case"],r["direction"],r["epsilon"])=>Symbol(r["classification"])
        for r in TOML.parsefile(joinpath(out,"strict_labels.toml"))["labels"])
    path=joinpath(out,"$(suffix)fd_mu_$(mu).csv")
    open(path,"w") do io
        coverage_write_row(io,("case","mu","direction","direction_seed","epsilon","hard_category",
            "solved","applicable","passed","state_pass","contact_pass","reward_pass","contact_valid",
            "relative_error","max_component_error","contact_ad","contact_fd","reward_ad","reward_fd",
            "state_vjp_ad","state_vjp_fd","max_residual","max_barrier","max_full_residual","max_full_comp",
            "base_error","minus_error","plus_error"))
        for c in cases
            x=Float64.(c["state"]);a=Float64.(c["action"])
            anchor=anchor_provider===nothing ? nothing : anchor_provider(env,x,a,cfg,mu)
            base=coverage_solve(env,x,a,cfg,mu;derivatives=true,anchor)
            for d in coverage_directions(),h in (1e-4,1e-5,1e-6)
                p=coverage_solve(env,coverage_perturb(x,a,d,h)...,cfg,mu;anchor)
                n=coverage_solve(env,coverage_perturb(x,a,d,-h)...,cfg,mu;anchor)
                solved=base.ok && p.ok && n.ok && hasproperty(base,:A)
                category=labels[(c["name"],d.name,h)]
                ad=fill(NaN,28);fd=fill(NaN,28);cad=cfd=rad=rfd=NaN
                if solved
                    ad=(d.kind==:state ? base.A : base.B)*d.d
                    fd=(p.state-n.state)/(2h)
                    cad=dot(d.kind==:state ? base.contact_state : base.contact_action,d.d)
                    cfd=(p.cost-n.cost)/(2h)
                    rad=dot(d.kind==:state ? base.reward_state : base.reward_action,d.d)
                    rfd=(p.reward-n.reward)/(2h)
                end
                valid=get(base,:contact_valid,false)
                gate=coverage_gate(mu,category,solved,valid,ad,fd,cad,cfd,rad,rfd)
                cot=normalize(collect(range(-.7,.4;length=28)))
                maximum_field(key)=maximum(get(r,key,Inf) for r in (base,n,p))
                coverage_write_row(io,(c["name"],mu,d.name,d.seed,h,category,solved,
                    gate.applicable,gate.passed,gate.state_pass,gate.contact_pass,gate.reward_pass,valid,
                    gate.relative_error,gate.absolute_error,cad,cfd,rad,rfd,dot(cot,ad),dot(cot,fd),
                    maximum_field(:residual),maximum_field(:barrier),maximum_field(:full_residual),
                    maximum_field(:full_comp),base.error,n.error,p.error))
            end
            println("FD: mu=",mu," case=",c["name"]," root_ok=",base.ok);flush(stdout);GC.gc()
        end
    end
    path
end

if abspath(PROGRAM_FILE)==@__FILE__
    out=isempty(ARGS) ? "results/paper_gradient_coverage_20261116" : ARGS[1]
    mode=length(ARGS)<2 ? "fixtures" : ARGS[2]
    if mode=="fixtures"
        generate_coverage_cases(out)
    elseif mode=="labels"
        coverage_strict_neighborhoods(out)
    elseif mode=="fd"
        run_gradient_coverage(out,parse(Float64,ARGS[3]))
    else
        error("expected fixtures, labels, or fd MU")
    end
end

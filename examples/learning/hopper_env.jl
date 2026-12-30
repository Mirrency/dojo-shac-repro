module HopperTask

using Dojo, DojoEnvironments, LinearAlgebra, Random
# The residual-AD, KKT, and continuation-refinement routines accept arbitrary
# joint and body counts. No Ant environment or training loop is constructed.
include("ant_dflex_compat.jl")

export HopperPhysicsError, hopper_env, hopper_step!, common_state, dojo_state,
    hopper_observation, hopper_reset, torso_position, read_hopper_starts, COMMON_FIELDS, hopper_geometry, reward_terms

const COMMON_FIELDS = split("x,height,pitch,thigh,leg,foot,vx,vz,omega,dthigh,dleg,dfoot", ',')
const OBSERVATION_DIM = 11
const TERMINATION_HEIGHT = -0.45
const TORSO_HEIGHT = 1.25
const TORQUE_SCALE = 200.0

struct HopperEnvironment{M}
    mechanism::M
    basis::Matrix{Float64}   # Δy_dojo = basis * Δx_common; orthogonal
    rest::Vector{Float64}
    opts::Dojo.SolverOptions{Float64}
    substeps::Int
    foot_contact_ids::Vector{Int}
end

struct HopperPhysicsError <: Exception
    phase::Symbol
    substep::Int
    detail::String
end
Base.showerror(io::IO, e::HopperPhysicsError) =
    print(io, e.phase, " at physics substep ", e.substep, " (", e.detail, ")")

function hopper_env(; hz=20, substeps=1)
    hz > 0 && substeps > 0 || throw(ArgumentError("positive Hz and substeps required"))
    dt = 1 / (hz * substeps)
    native = get_mechanism(:hopper; timestep=dt, input_scaling=dt, gravity=-9.81,
        parse_springs=false, springs=0., parse_dampers=false,
        dampers=[10.,12.,12.,12.], contact_body=false, contact_foot=false)
    planar_env(native,dt,substeps,(:thigh,:leg,:foot),(:foot,),-1.)
end

# Contact candidates and the minimal-coordinate map for a planar legged body.
function planar_env(native,dt,substeps,limbs,foot_names,axis_y)
    contacts = Dojo.ContactConstraint{Float64}[]
    for name in (:torso,limbs...)
        body = Dojo.get_body(native,name)
        radius, capsule_length = body.shape.shapes[1].rh
        for sign in (-1,1)
            c = Dojo.contact_constraint(body,[0.,0.,1.]; friction_coefficient=0.9,
                contact_origin=[0.,0.,sign*capsule_length/2], contact_radius=radius,
                name=Symbol(name,"_endpoint_",sign))
            push!(contacts,c)
        end
    end
    m = Dojo.Mechanism(native.origin,native.bodies,native.joints,contacts;
        timestep=dt,input_scaling=dt,gravity=-9.81)
    root = m.joints[1]
    @assert root.name == :floating_joint
    @assert Set(j.name for j in m.joints[2:end]) == Set(limbs)
    xz = Matrix(Dojo.nullspace_mask(root.translational))[:,[1,3]]
    pitch = only(Dojo.nullspace_mask(root.rotational) * [0.,1.,0.])
    nq = 3+length(limbs)
    U = zeros(2nq,2nq)
    U[1:2,1:2] = U[4:5,nq+1:nq+2] = xz
    U[3,3] = U[6,nq+3] = pitch
    for (k,j) in enumerate(m.joints[2:end])
        slot = findfirst(==(j.name),limbs)
        sign = only(Dojo.nullspace_mask(j.rotational) * [0.,axis_y,0.])
        U[5+2k,3+slot] = U[6+2k,nq+3+slot] = sign
    end
    @assert U'*U ≈ I
    rest = zeros(2nq)
    rest[1:2] = xz * [0.,TORSO_HEIGHT]
    feet = Int[]
    for name in foot_names
        id = Dojo.get_body(m,name).id
        append!(feet,findall(c -> c.parent_id == id, m.contacts))
    end
    @assert length(feet) == 2length(foot_names)
    opts = Dojo.SolverOptions(rtol=1e-9, btol=1e-6, max_iter=1000,
        continuation_schedule=:paper, continuation_snapshots=nothing,
        continuation_kappa_tol=1e-7, continuation_snapshot_limit=8, warm_start=false)
    HopperEnvironment(m,U,rest,opts,substeps,feet)
end

dojo_state(e, x) = e.rest + e.basis*x
common_state(e, y) = e.basis'*(y-e.rest)
hopper_observation(x) = x[2:12]
hopper_reset(rng) = 0.1 .* (rand(rng,12) .- 0.5)
function torso_position(e, x)
    Dojo.set_minimal_state!(e.mechanism, dojo_state(e, x))
    collect(Dojo.get_body(e.mechanism,:torso).state.x2)
end

function hopper_geometry(e,x)
    m = e.mechanism
    Dojo.set_minimal_state!(m,dojo_state(e,x))
    points = [Dojo.contact_location(m,c) for c in m.contacts]
    radii = [c.model.collision.contact_radius for c in m.contacts]
    foot_x = sum(points[i][1] for i in e.foot_contact_ids)/length(e.foot_contact_ids)
    foot_z = sum(points[i][3]+radii[i] for i in e.foot_contact_ids)/length(e.foot_contact_ids)
    (; foot_x, foot_z, min_gap=minimum(p[3] for p in points))
end

function reward_terms(vx, action, normal)
    progress = vx
    control = -0.005 * sum(abs2,action)
    contact = -0.0005 * sum(j -> clamp(j,-1,1)^2,normal)
    survive = 0.05
    (;progress,control,contact,survive,total=progress+control+contact+survive)
end

function read_hopper_starts(path,fields=COMMON_FIELDS)
    lines = readlines(path)
    split(first(lines), ',') == ["start"; fields] || error("invalid planar start CSV header")
    starts = map(lines[2:end]) do line
        row = split(line, ',')
        length(row) == length(fields)+1 || error("invalid planar start row")
        values = parse.(Float64,row[2:end])
        all(isfinite,values) || error("nonfinite planar start")
        (id=String(row[1]), state=values)
    end
    !isempty(starts) && allunique(s.id for s in starts) || error("missing or duplicate starts")
    starts
end

function physics_gradient(e, y, u, k)
    m, opts = e.mechanism, e.opts
    mu = opts.continuation_kappa_tol / 5
    near = ant_select_continuation_snapshot(opts.continuation_snapshots,mu)
    refined = ant_refine_continuation_snapshot!(m, near; opts, target_mu=mu)
    refined.valid || throw(HopperPhysicsError(:vjp, k, "positive-barrier refinement"))
    ant_implicit_state_jacobian_at_snapshot!(m, y, u, refined.snapshot; return_all=true)
end

function hopper_step!(e, x, action; gradients=false)
    length(x) == 12 && length(action) == 3 || throw(DimensionMismatch("Hopper state/action"))
    planar_step!(e,x,action,TORQUE_SCALE,x->x[2]<TERMINATION_HEIGHT;gradients)
end

function planar_step!(e,x,action,torque_scale,fallen;gradients=false)
    nx = length(e.rest)
    nq = nx ÷ 2
    na = nq - 3
    length(x)==nx && length(action)==na || throw(DimensionMismatch("planar state/action"))
    all(isfinite,x) && all(isfinite,action) || throw(DomainError("nonfinite state/action"))
    a = clamp.(Float64.(action),-1,1)
    D = torque_scale .* e.basis[7:2:end,4:nq]
    u = [zeros(3); D*a]
    y = dojo_state(e,x)
    A = Matrix{Float64}(I,nx,nx)
    B = zeros(nx,na)
    m, opts = e.mechanism, e.opts
    normal = zeros(length(m.contacts))
    contact_state = zeros(nx)
    contact_action = zeros(na)
    opts.continuation_snapshots = gradients ? Any[] : nothing
    for k in 1:e.substeps
        try
            Dojo.set_minimal_state!(m,y)
            Dojo.set_input!(m,u)
            gradients && empty!(opts.continuation_snapshots)
            status = Dojo.mehrotra!(m; opts)
            residual, bilinear = Dojo.residual_violation(m), Dojo.bilinear_violation(m)
            if !(status in (:success,:failed) && residual <= opts.rtol && bilinear <= opts.btol)
                throw(HopperPhysicsError(:forward,k,"status=$status residual=$residual bilinear=$bilinear"))
            end
            ynext = Dojo.maximal_to_minimal(m, Dojo.get_next_state(m))
            all(isfinite,ynext) || throw(HopperPhysicsError(:forward,k,"nonfinite state"))
            if k == e.substeps
                normal .= [c.impulses[2][1] for c in m.contacts]
            end
            if gradients
                g = try
                    physics_gradient(e, y, u, k)
                catch err
                    err isa Union{DomainError,SingularException,PosDefException} || rethrow()
                    throw(HopperPhysicsError(:vjp,k,sprint(showerror,err)))
                end
                Du = D .* (abs.(action) .< 1)'
                if k == e.substeps
                    # KKT unknowns are joints, bodies, then each contact's [dual; impulse].
                    offset = sum(length,m.joints) + 6length(m.bodies)
                    local_state = zeros(nx)
                    local_control = zeros(nq)
                    for (i,c) in pairs(m.contacts)
                        width = length(c.impulses[2])
                        row = offset + width + 1  # first impulse is the normal
                        derivative, smooth = ant_contact_cost_normal_derivative(normal[i])
                        smooth || throw(HopperPhysicsError(:vjp,k,"contact clamp boundary"))
                        local_state .-= derivative .* g.state_solution[row,:]
                        local_control .-= derivative .* g.control_solution[row,:]
                        offset += 2width
                    end
                    contact_state = e.basis' * A' * local_state
                    contact_action = B' * local_state + Du' * local_control[4:nq]
                end
                B = g.A*B + g.B[:,4:nq]*Du
                A = g.A*A
            end
            y = ynext
        catch err
            err isa Union{DomainError,SingularException,PosDefException} || rethrow()
            throw(HopperPhysicsError(:forward,k,sprint(showerror,err)))
        end
    end
    state = common_state(e,y)
    # Cleared after each control step. Only the final physics substep enters ARS.
    terms = reward_terms(state[nq+1],a,normal)
    # At finite barrier even flight has a small positive impulse. A point
    # supports the body only when also within 1 mm of the plane.
    gaps = zeros(length(m.contacts))
    active = falses(length(gaps))
    slip = zeros(length(e.foot_contact_ids))
    for (i,c) in enumerate(m.contacts)
        body = Dojo.get_body(m,c.parent_id)
        p,v,q,omega = Dojo.next_configuration_velocity(body.state,m.timestep)
        point = Dojo.contact_location(c,p,q)
        gaps[i] = point[3]
        active[i] = normal[i]>1e-8 && gaps[i]<1e-3
        foot_id = findfirst(==(i),e.foot_contact_ids)
        if active[i] && foot_id!==nothing
            point_velocity = v+cross(Dojo.vector_rotate(omega,q),point-p)
            slip[foot_id] = hypot(point_velocity[1],point_velocity[2])
        end
    end
    support_points = count(active[e.foot_contact_ids])
    (; state, reward=terms.total, terms, terminated=fallen(state), foot_active=active[e.foot_contact_ids],
       A=e.basis'*A*e.basis, B=e.basis'*B, normal_impulses=copy(normal),
       contact_cost=-terms.contact, contact_state, contact_action,
       any_contact=any(active), foot_contact=support_points>0, foot_gap=minimum(gaps[e.foot_contact_ids]),
       foot_impulse=sum(normal[e.foot_contact_ids]), foot_slip=sum(slip)/max(1,support_points))
end
end

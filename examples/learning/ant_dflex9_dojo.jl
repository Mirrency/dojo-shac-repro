# DFlex Ant rigid-body model on top of Dojo's hard-contact solver.
#
# This adapter keeps Dojo's contact constraints and Mehrotra solver. It only
# changes the Ant mechanism to the nine-link DFlex topology and copies DFlex's
# body-level masses, inertias, and joint limits. DFlex armature and compliant
# contact parameters are intentionally not emulated here.
using Dojo, DojoEnvironments
isdefined(@__MODULE__, :AntDFlexCompatConfig) ||
    include(joinpath(@__DIR__, "ant_dflex_compat.jl"))

const DFLEX9_MASS = Dict(
    :torso => 96.77604993256071,
    :front_left_leg => 7.831550745693342,
    :aux_1 => 13.518440906536052,
    :front_right_leg => 7.831550745693342,
    :aux_2 => 13.518440906536052,
    :left_back_leg => 7.831550745693342,
    :aux_3 => 13.518440906536052,
    :right_back_leg => 7.831550745693342,
    :aux_4 => 13.518440906536052,
)

const DFLEX9_INERTIA = Dict(
    :torso => [1.99688 0.08521 0.0; 0.08521 2.17669 0.0; 0.0 0.0 2.71714],
    :front_left_leg => [0.01184 0.0 0.0; 0.0 0.05680 0.0; 0.0 0.0 0.11359],
    :aux_1 => [0.02094 0.0 0.0; 0.0 0.26748 0.0; 0.0 0.0 0.53496],
    :front_right_leg => [0.01184 0.0 0.0; 0.0 0.05680 0.0; 0.0 0.0 0.11359],
    :aux_2 => [0.02094 0.0 0.0; 0.0 0.26748 0.0; 0.0 0.0 0.53496],
    :left_back_leg => [0.01184 0.0 0.0; 0.0 0.05680 0.0; 0.0 0.0 0.11359],
    :aux_3 => [0.02094 0.0 0.0; 0.0 0.26748 0.0; 0.0 0.0 0.53496],
    :right_back_leg => [0.01184 0.0 0.0; 0.0 0.05680 0.0; 0.0 0.0 0.11359],
    :aux_4 => [0.02094 0.0 0.0; 0.0 0.26748 0.0; 0.0 0.0 0.53496],
)

const DFLEX9_LIMITS = Dict(
    :hip_1 => [-40.0, 40.0] .* pi / 180,
    :ankle_1 => [30.0, 100.0] .* pi / 180,
    :hip_2 => [-40.0, 40.0] .* pi / 180,
    :ankle_2 => [-100.0, -30.0] .* pi / 180,
    :hip_3 => [-40.0, 40.0] .* pi / 180,
    :ankle_3 => [-100.0, -30.0] .* pi / 180,
    :hip_4 => [-40.0, 40.0] .* pi / 180,
    :ankle_4 => [30.0, 100.0] .* pi / 180,
)

function _dflex9_copy_inertial_data!(bodies; mass_scale=1.0)
    mass_scale > 0 || throw(ArgumentError("mass_scale must be positive"))
    for body in bodies
        name = body.name
        haskey(DFLEX9_MASS, name) || continue
        body.mass = mass_scale * DFLEX9_MASS[name]
        body.inertia = Dojo.SMatrix{3,3,Float64,9}(mass_scale .* DFLEX9_INERTIA[name])
    end
    return bodies
end

function _dflex9_set_limits!(joints)
    for joint in joints
        name = joint.name
        haskey(DFLEX9_LIMITS, name) || continue
        lo, hi = DFLEX9_LIMITS[name]
        joint.rotational.joint_limits = [Dojo.SVector{1,Float64}(lo), Dojo.SVector{1,Float64}(hi)]
    end
    return joints
end

function _dflex9_contacts(m)
    # Dojo's existing hard-contact approximation uses spherical contact points
    # for the DFlex capsule endpoints.  The body topology and solver remain
    # unchanged; only the owning links now match the DFlex nine-link model.
    feet = [Dojo.get_body(m, Symbol("aux_$(i)")) for i in 1:4]
    foot_origins = [[0.2, 0.2, 0.0], [-0.2, 0.2, 0.0],
                    [-0.2, -0.2, 0.0], [0.2, -0.2, 0.0]]
    normal = [0.0, 0.0, 1.0]
    contacts = Dojo.contact_constraint(feet, fill(normal, 4);
        friction_coefficients=fill(0.5, 4), contact_origins=foot_origins,
        contact_radii=fill(0.08, 4))

    torso = Dojo.get_body(m, :torso)
    push!(contacts, Dojo.contact_constraint(torso, normal;
        friction_coefficient=0.5, contact_origin=[0.0, 0.0, 0.0],
        contact_radius=0.25))

    aux_origins = [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0],
                   [0.1, 0.1, 0.0], [-0.1, 0.1, 0.0]]
    aux = [Dojo.get_body(m, Symbol("aux_$(i)")) for i in 1:4]
    append!(contacts, Dojo.contact_constraint(aux, fill(normal, 4);
        friction_coefficients=fill(0.5, 4), contact_origins=aux_origins,
        contact_radii=fill(0.08, 4)))
    return contacts
end

function ant_dflex9_make_environment(cfg::AntDFlexCompatConfig=AntDFlexCompatConfig())
    dt = cfg.timestep / cfg.physics_substeps
    # Start from Dojo's parsed Ant, but remove fixed joints so the mechanism
    # has the same nine-link / eight-actuator topology as DFlex.
    env = get_environment(:ant_ars; horizon=cfg.episode_length, timestep=dt,
        input_scaling=dt, gravity=cfg.gravity, dampers=cfg.dampers,
        springs=cfg.springs, friction_coefficient=cfg.friction_coefficient,
        contact_feet=false, contact_body=false, keep_fixed_joints=false)
    base = env.mechanism
    _dflex9_copy_inertial_data!(base.bodies; mass_scale=cfg.mass_scale)
    _dflex9_set_limits!(base.joints)

    # Assign IDs before constructing contact constraints, then rebuild the
    # mechanism once more with the contacts attached.
    m0 = Dojo.Mechanism(base.origin, base.bodies, base.joints;
        timestep=dt, input_scaling=dt, gravity=cfg.gravity)
    contacts = _dflex9_contacts(m0)
    env.mechanism = Dojo.Mechanism(m0.origin, m0.bodies, m0.joints, contacts;
        timestep=dt, input_scaling=dt, gravity=cfg.gravity)
    return env
end

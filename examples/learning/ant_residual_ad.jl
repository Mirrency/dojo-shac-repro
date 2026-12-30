# Residual-only workspace: preserve physical parameters and topology, omit
# visual meshes. Never assemble/factorize the shared Float64 graph on this copy.
struct AntResidualShape{T} <: Dojo.Shape{T} end

_ant_scalar_copy(::Type{T}, x::Real) where T = T(x)
_ant_scalar_copy(::Type{T}, x::Symbol) where T = x
_ant_scalar_copy(::Type{T}, x::Tuple) where T = map(v->_ant_scalar_copy(T,v),x)
_ant_scalar_copy(::Type{T}, x::AbstractArray) where T = map(v->_ant_scalar_copy(T,v),x)
_ant_scalar_copy(::Type{T}, x::Adjoint) where T = _ant_scalar_copy(T,parent(x))'
_ant_scalar_copy(::Type{T}, x::Quaternion) where T = Quaternion{T}(Dojo.vector(x)...)

function _ant_state_copy(::Type{T}, state) where T
    out=Dojo.State{T}()
    for name in fieldnames(typeof(state))
        setproperty!(out,name,_ant_scalar_copy(T,getproperty(state,name)))
    end
    out
end
function _ant_joint_copy(::Type{T}, j::J) where {T,J<:Union{Dojo.Translational,Dojo.Rotational}}
    JT=Core.apply_type(Base.typename(J).wrapper,T,J.parameters[2:end]...)
    JT((_ant_scalar_copy(T,getfield(j,f)) for f in fieldnames(J))...)
end
function _ant_collision_copy(::Type{T}, c::Dojo.SphereHalfSpaceCollision) where T
    Dojo.SphereHalfSpaceCollision((_ant_scalar_copy(T,getfield(c,f)) for f in fieldnames(typeof(c)))...)
end
_ant_collision_copy(T,c)=throw(ArgumentError("AD residual workspace does not support $(typeof(c))"))

function ant_residual_workspace(m::Dojo.Mechanism{S,Nn,Ne,Nb,Ni},::Type{T}) where {S,Nn,Ne,Nb,Ni,T}
    origin=Dojo.Origin{T}(;name=m.origin.name,state=_ant_state_copy(T,m.origin.state),shape=AntResidualShape{T}())
    origin.id=m.origin.id
    bodies=Dojo.Body{T}[]
    for b in m.bodies
        out=Dojo.Body(T(b.mass),T.(b.inertia);name=b.name,shape=AntResidualShape{T}())
        out.id=b.id;out.state=_ant_state_copy(T,b.state);push!(bodies,out)
    end
    joints=Dojo.JointConstraint{T}[]
    for j in m.joints
        out=Dojo.JointConstraint(((_ant_joint_copy(T,j.translational),j.parent_id,j.child_id),
            (_ant_joint_copy(T,j.rotational),j.parent_id,j.child_id));name=j.name)
        out.id=j.id;out.spring=j.spring;out.damper=j.damper
        out.impulses=_ant_scalar_copy(T,j.impulses);push!(joints,out)
    end
    contacts=Dojo.ContactConstraint{T}[]
    for c in m.contacts
        c.model isa Dojo.NonlinearContact || throw(ArgumentError("AD residual requires nonlinear contacts"))
        model=Dojo.NonlinearContact{T,8}(T(c.model.friction_coefficient),
            T.(c.model.friction_parameterization),_ant_collision_copy(T,c.model.collision))
        out=Dojo.ContactConstraint((model,c.parent_id,c.child_id);name=c.name)
        out.id=c.id;out.impulses=_ant_scalar_copy(T,c.impulses)
        out.impulses_dual=_ant_scalar_copy(T,c.impulses_dual);push!(contacts,out)
    end
    Dojo.Mechanism{T,Nn,Ne,Nb,Ni}(origin,joints,bodies,contacts,m.system,
        m.residual_entries,m.data_matrix,m.root_to_leaves,T(m.timestep),
        T(m.input_scaling),T.(m.gravity),T(m.μ))
end

"""Exact data partials of -r and next-state output at FIXED solution (no solver AD).

Columns correspond to minimal state followed by joint input. All physical
parameters are copied from the actual mechanism, including limits and offsets.
The original forward state, impulses, and factorization are never modified.
"""
function ant_residual_partials_ad(m,y,u)
    w=Dojo.get_solution(m);ny=length(y);nw=length(w)
    function data_map(p)
        scratch=ant_residual_workspace(m,eltype(p))
        Dojo.set_maximal_state!(scratch,ant_kinematic_maximal!(scratch,p[1:ny]))
        Dojo.set_input!(scratch,p[ny+1:end]);Dojo.set_solution!(scratch,w)
        vcat(ant_negative_residual(scratch),Dojo.maximal_to_minimal(scratch,Dojo.get_next_state(scratch)))
    end
    D=ForwardDiff.jacobian(data_map,vcat(y,u))
    D[1:nw,:],D[nw+1:end,:]
end

"""Build the residual Jacobian, without Newton-only diagonal regularizers.

The Newton solver keeps its historical regularization. This separate gradient
system differentiates the actual residual in paper Eq. (29), at the same root.
"""
function ant_exact_gradient_entries!(m)
    Dojo.set_entries!(m)
    for b in m.bodies
        e=m.system.matrix_entries[b.id,b.id]
        e.value=Dojo.constraint_jacobian_configuration(m,b;reg=0.)
    end
    for j in m.joints
        t=Dojo.constraint_jacobian(j.translational,j.impulses[2][Dojo.joint_impulse_index(j,1)];reg=0.)
        r=Dojo.constraint_jacobian(j.rotational,j.impulses[2][Dojo.joint_impulse_index(j,2)];reg=0.)
        m.system.matrix_entries[j.id,j.id].value=Dojo.diagonal_cat(t,r)
    end
    for c in m.contacts
        c.model isa Dojo.NonlinearContact || throw(ArgumentError("exact Ant gradient requires nonlinear contacts"))
        e=m.system.matrix_entries[c.id,c.id]
        shift=zeros(size(e.value));shift[1:4,1:4].=Dojo.REG.*Matrix{Float64}(I,4,4)
        shift[1:4,5:8].=Dojo.REG.*Matrix{Float64}(I,4,4)
        e.value=e.value-convert(typeof(e.value),shift)
    end
    m
end

"""Solve K*S=D with one graph LDU factorization and block right-hand sides.

Only D/S are dense; the global KKT matrix is never materialized. Restore the
forward solver entries even on failure; a singular system is not regularized
or silently accepted by this gradient path.
"""
function ant_structured_sensitivity(m,D;exact=true)
    try
        exact ? ant_exact_gradient_entries!(m) : Dojo.set_entries!(m)
        Dojo.ldu_factorization!(m.system)
        offsets=cumsum(vcat(0,m.system.dims));S=similar(D)
        for j in axes(D,2)
            for i in eachindex(m.system.dims)
                e=m.system.vector_entries[i];rows=offsets[i]+1:offsets[i+1]
                e.value=convert(typeof(e.value),D[rows,j])
            end
            Dojo.ldu_backsubstitution!(m.system)
            for i in eachindex(m.system.dims)
                S[offsets[i]+1:offsets[i+1],j]=m.system.vector_entries[i].value
            end
        end
        all(isfinite,S) || throw(DomainError(:nonfinite_sensitivity,"nonfinite implicit sensitivity"))
        S
    finally
        Dojo.set_entries!(m)
    end
end

"""
    CapsuleCapsuleCollision{T,O,I,OI}

Two swept spheres with body-local center origins, local orientation offsets,
nonnegative radii, and centerline heights. Each centerline runs along local z
from -height/2 to height/2 (the same convention as Capsule shapes).

Distance is signed: closest centerline distance minus both radii. Points are
on the facing surfaces, including during penetration. Parallel overlapping
centerlines have nonunique closest points: values use a deterministic minimizer,
but Jacobians raise DomainError. Coincident closest centerline points have a
well-defined distance but no unique normal or surface contact points.
"""
mutable struct CapsuleCapsuleCollision{T,O,I,OI} <: Collision{T,O,I,OI}
    origin_parent::SVector{I,T}
    origin_child::SVector{I,T}
    orientation_parent::Quaternion{T}
    orientation_child::Quaternion{T}
    radius_parent::T
    radius_child::T
    height_parent::T
    height_child::T
end

function _capsule_side(side)
    side in (:parent, :child) || throw(ArgumentError("side must be :parent or :child"))
    return side
end

function _capsule_validate(c, xp, qp, xc, qc)
    for x in (xp, xc, c.origin_parent, c.origin_child)
        length(x) == 3 && all(isfinite, x) || throw(ArgumentError("capsule vectors must be finite 3-vectors"))
    end
    for q in (qp, qc, c.orientation_parent, c.orientation_child)
        all(isfinite, vector(q)) && isfinite(norm(q)) && norm(q) > 0 ||
            throw(ArgumentError("capsule quaternions must be finite and nonzero"))
    end
    for x in (c.radius_parent, c.radius_child, c.height_parent, c.height_child)
        isfinite(x) && x >= 0 || throw(ArgumentError("capsule radii and heights must be finite and nonnegative"))
    end
end

# Exact derivative of q*(0,p)*inv(q) with respect to all four raw scalar-first
# quaternion components. Unlike the unit-quaternion polynomial derivative, this
# includes the norm-squared denominator, including for nonunit inputs.
function _capsule_rotate_jacobian(p, q)
    qv = vector(q)
    n2 = dot(qv, qv)
    y = vector_rotate(p, q)
    return (∂rotation_matrix∂q(q, p) - 2*y*qv') / n2
end

function _capsule_endpoints(x, q, origin, orientation, height)
    a = vector_rotate(SVector(0., 0., height/2), orientation)
    return contact_point_origin(x, q, origin-a), contact_point_origin(x, q, origin+a)
end

# Enumerate the four edges and the stationary interior of [0,1]^2. Clamping
# the infinite-line solution independently is not a segment-distance algorithm.
function _capsule_closest(a, b, c, d)
    u, v, w = b-a, d-c, a-c
    aa, bb, cc, dd, ee = dot(u,u), dot(u,v), dot(v,v), dot(u,w), dot(v,w)
    candidates = Tuple{typeof(aa),typeof(aa)}[]
    if aa == 0 && cc == 0
        push!(candidates, (zero(aa),zero(aa)))
    elseif aa == 0
        push!(candidates, (zero(aa),clamp(ee/cc,0,1)))
    elseif cc == 0
        push!(candidates, (clamp(-dd/aa,0,1),zero(aa)))
    else
        push!(candidates, (0,clamp(ee/cc,0,1)), (1,clamp((ee+bb)/cc,0,1)),
              (clamp(-dd/aa,0,1),0), (clamp((bb-dd)/aa,0,1),1))
        crossuv = cross(u,v)
        det = dot(crossuv,crossuv)
        if det > 0
            s = dot(cross(v,w),crossuv)/det
            t = dot(cross(u,w),crossuv)/det
            if 0 < s < 1 && 0 < t < 1
                push!(candidates,(s,t))
            end
        end
    end
    costs = [sum(abs2,w+s*u-t*v) for (s,t) in candidates]
    index = argmin(costs)
    s,t = candidates[index]
    p,r = a+s*u,c+t*v
    # Distinct minimizers with equal objective imply no unique contact-point
    # derivative. Numerical tie detection is relative to geometry scale.
    scale = max(aa,cc,costs[index],eps(Float64))
    tie = any(abs(costs[k]-costs[index]) <= 64*eps(Float64)*scale &&
              (norm(a+candidates[k][1]*u-p) > 1e-10*sqrt(scale) ||
               norm(c+candidates[k][2]*v-r) > 1e-10*sqrt(scale)) for k in eachindex(costs))
    return (;p,r,s,t,u,v,aa,cc,tie)
end

function _capsule_geometry(c, xp, qp, xc, qc)
    _capsule_validate(c,xp,qp,xc,qc)
    a,b = _capsule_endpoints(xp,qp,c.origin_parent,c.orientation_parent,c.height_parent)
    d,e = _capsule_endpoints(xc,qc,c.origin_child,c.orientation_child,c.height_child)
    return _capsule_closest(a,b,d,e)
end

function _capsule_normal(g)
    delta = g.p-g.r
    mag = norm(delta)
    mag > 0 || throw(DomainError(mag,"coincident capsule centerline points: normal is undefined"))
    return delta/mag
end

function distance(c::CapsuleCapsuleCollision,xp,qp,xc,qc)
    g = _capsule_geometry(c,xp,qp,xc,qc)
    return norm(g.p-g.r)-c.radius_parent-c.radius_child
end
function contact_point(side::Symbol,c::CapsuleCapsuleCollision,xp,qp,xc,qc)
    _capsule_side(side)
    g = _capsule_geometry(c,xp,qp,xc,qc)
    n = _capsule_normal(g)
    return side == :parent ? g.p-c.radius_parent*n : g.r+c.radius_child*n
end
function contact_normal(c::CapsuleCapsuleCollision,xp,qp,xc,qc)
    return _capsule_normal(_capsule_geometry(c,xp,qp,xc,qc))'
end

# Columns: xp(3),qp(4),xc(3),qc(4),origin_parent(3),origin_child(3),
# orientation_parent(4),orientation_child(4),radius_parent,radius_child,
# height_parent,height_child. Poses and orientations use raw scalar-first q.
function _capsule_endpoint_jacobian(q,o,a,h,side,sign)
    J = zeros(promote_type(eltype(o),typeof(h)),3,32)
    local_axis = SVector(0.,0.,sign*h/2)
    axis = vector_rotate(local_axis,a)
    R = rotation_matrix(q)/dot(vector(q),vector(q))
    pos,ori,orig,offset,height = side == :parent ? (1:3,4:7,15:17,21:24,31) : (8:10,11:14,18:20,25:28,32)
    J[:,pos] = Matrix{eltype(J)}(I,3,3)
    J[:,ori] = _capsule_rotate_jacobian(o+axis,q)
    J[:,orig] = R
    J[:,offset] = R*_capsule_rotate_jacobian(local_axis,a)
    J[:,height] = R*vector_rotate(SVector(0.,0.,sign/2),a)
    return J
end

function _capsule_jacobians(c,xp,qp,xc,qc)
    g = _capsule_geometry(c,xp,qp,xc,qc)
    g.tie && throw(DomainError((g.s,g.t),"nonunique capsule closest points: Jacobian is undefined"))
    n = _capsule_normal(g)
    A = _capsule_endpoint_jacobian(qp,c.origin_parent,c.orientation_parent,c.height_parent,:parent,-1.)
    B = _capsule_endpoint_jacobian(qp,c.origin_parent,c.orientation_parent,c.height_parent,:parent,1.)
    C = _capsule_endpoint_jacobian(qc,c.origin_child,c.orientation_child,c.height_child,:child,-1.)
    D = _capsule_endpoint_jacobian(qc,c.origin_child,c.orientation_child,c.height_child,:child,1.)
    U,V = B-A,D-C
    W = A+g.s*U-C-g.t*V
    delta = g.p-g.r
    fs,ft = 0 < g.s < 1, 0 < g.t < 1
    # At an endpoint where the KKT multiplier vanishes, the closest-point map
    # changes active set. Report nondifferentiability instead of a fake slope.
    tol = 64*eps(Float64)*max(g.aa,g.cc,norm(delta)^2,eps(Float64))
    (!fs && g.aa > 0 && abs(dot(g.u,delta)) <= tol ||
     !ft && g.cc > 0 && abs(dot(g.v,delta)) <= tol) &&
        throw(DomainError((g.s,g.t),"capsule closest-point active-set boundary: Jacobian is undefined"))
    ds,dt = zeros(1,32),zeros(1,32)
    rhs_s = -(g.u'*W + delta'*U)
    rhs_t = g.v'*W + delta'*V
    if fs && ft
        H = [g.aa -dot(g.u,g.v); -dot(g.u,g.v) g.cc]
        sol = H \ vcat(rhs_s,rhs_t)
        ds,dt = sol[1:1,:],sol[2:2,:]
    elseif fs
        ds = rhs_s/g.aa
    elseif ft
        dt = rhs_t/g.cc
    end
    P,Q = A+g.s*U+g.u*ds, C+g.t*V+g.v*dt
    N = (Matrix{eltype(P)}(I,3,3)-n*n')/norm(delta)*(P-Q)
    gap = n'*(P-Q)
    gap[29] -= 1; gap[30] -= 1
    parent,child = P-c.radius_parent*N,Q+c.radius_child*N
    parent[:,29] -= n; child[:,30] += n
    return (;distance=gap,parent,child,normal=N)
end

"""Analytic geometry Jacobians in 32 pose/data columns (see source ordering).
Data derivatives require positive heights; height=0 is a boundary of the data
parameter domain. Pose derivatives of zero-height capsules remain available
through the standard ∂distance/∂contact_point APIs.
"""
function capsule_geometry_jacobian(c::CapsuleCapsuleCollision,xp,qp,xc,qc)
    c.height_parent > 0 && c.height_child > 0 || throw(DomainError((c.height_parent,c.height_child),"height data derivatives require positive heights"))
    return _capsule_jacobians(c,xp,qp,xc,qc)
end

function _capsule_columns(side,orientation)
    _capsule_side(side)
    return side == :parent ? (orientation ? (4:7) : (1:3)) : (orientation ? (11:14) : (8:10))
end
for (name,key) in ((:∂distance∂x,:distance),(:∂distance∂q,:distance),
                   (:∂contact_normal_transpose∂x,:normal),(:∂contact_normal_transpose∂q,:normal))
    orientation = endswith(string(name),"q")
    @eval function $name(side::Symbol,c::CapsuleCapsuleCollision,xp,qp,xc,qc)
        cols = _capsule_columns(side,$orientation)
        return getproperty(_capsule_jacobians(c,xp,qp,xc,qc),$(QuoteNode(key)))[:,cols]
    end
end
for name in (:∂contact_point∂x,:∂contact_point∂q)
    orientation = endswith(string(name),"q")
    @eval function $name(relative::Symbol,side::Symbol,c::CapsuleCapsuleCollision,xp,qp,xc,qc)
        _capsule_side(relative)
        cols = _capsule_columns(side,$orientation)
        return getproperty(_capsule_jacobians(c,xp,qp,xc,qc),relative)[:,cols]
    end
end

# Preserve Dojo's unnormalized tangent convention and its value branch at 1e-6.
# Specialize both tangent derivatives: the generic q derivative uses skew(t1)
# instead of skew(w), which is not the derivative of w × n.
function _capsule_tangent_jacobian(c,xp,qp,xc,qc,two)
    n = vec(contact_normal(c,xp,qp,xc,qc))
    w = SVector(1.,0.,0.)
    norm(cross(w,n)) > 1e-6 || (w=SVector(0.,1.,0.))
    t1 = cross(w,n)
    N = _capsule_jacobians(c,xp,qp,xc,qc).normal
    J1 = skew(w)*N
    return two ? skew(t1)*N-skew(n)*J1 : J1
end
for (name,two,orientation) in ((:∂contact_tangent_one_transpose∂x,false,false),(:∂contact_tangent_one_transpose∂q,false,true),
                                (:∂contact_tangent_two_transpose∂x,true,false),(:∂contact_tangent_two_transpose∂q,true,true))
    @eval function $name(side::Symbol,c::CapsuleCapsuleCollision,xp,qp,xc,qc)
        cols = _capsule_columns(side,$orientation)
        return _capsule_tangent_jacobian(c,xp,qp,xc,qc,$two)[:,cols]
    end
end

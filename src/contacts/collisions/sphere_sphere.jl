"""
    SphereSphereCollision 

    collision between two spheres

    origin_parent: position of contact on parent body relative to center of mass 
    origin_child: position of contact on parent body relative to center of mass 
    radius_parent: radius of contact for parent body 
    radius_child: radius of contact for child body
"""
mutable struct SphereSphereCollision{T,O,I,OI} <: Collision{T,O,I,OI}
    origin_parent::SVector{I,T}
    origin_child::SVector{I,T}
    radius_parent::T
    radius_child::T
end 

# function Base.show(io::IO, mime::MIME{Symbol("text/plain")}, collision::SphereSphereCollision)
#     summary(io, collision)
#     println(io, "")
#     println(io, "origin_parent: "*string(collision.origin_parent))
#     println(io, "origin_child:  "*string(collision.origin_child))
#     println(io, "radius_parent:  "*string(collision.radius_parent))
#     println(io, "radius_child:  "*string(collision.radius_child))
# end

# distance
function distance(collision::SphereSphereCollision, xp, qp, xc, qc)
    # contact origin points
    cop = contact_point_origin(xp, qp, collision.origin_parent) 
    coc = contact_point_origin(xc, qc, collision.origin_child)

    # distance between contact origins
    d = norm(cop - coc, 2)

    # minimum distance between spheres
    return d - (collision.radius_parent + collision.radius_child)
end

function ∂distance∂x(gradient::Symbol, collision::SphereSphereCollision, xp, qp, xc, qc)
    # contact origin points
    cop = contact_point_origin(xp, qp, collision.origin_parent) 
    coc = contact_point_origin(xc, qc, collision.origin_child)

    # distance between contact origins
    d = norm(cop - coc, 2)
    ∂norm∂d = ∂norm∂x(cop - coc)

    if gradient == :parent
        D = ∂norm∂d *  1.0 * ∂contact_point_origin∂x(xp, qp, collision.origin_parent)
    elseif gradient == :child 
        D = ∂norm∂d * -1.0 * ∂contact_point_origin∂x(xc, qc, collision.origin_child)
    end

    if gradient == :parent 
        FD = FiniteDiff.finite_difference_jacobian(x -> distance(collision, x, qp, xc, qc), xp)
    elseif gradient == :child 
        FD = FiniteDiff.finite_difference_jacobian(x -> distance(collision, xp, qp, x, qc), xc)
    end

    return FD

    # @assert norm(D - FD, Inf) < 1.0e-5

    return D
end

function ∂distance∂q(gradient::Symbol, collision::SphereSphereCollision, xp, qp, xc, qc)
    # contact origin points
    cop = contact_point_origin(xp, qp, collision.origin_parent) 
    coc = contact_point_origin(xc, qc, collision.origin_child)

    # distance between contact origins
    d = norm(cop - coc, 2)
    ∂norm∂d = ∂norm∂x(cop - coc)
    
    if gradient == :parent
        D = ∂norm∂d *  1.0 * ∂contact_point_origin∂q(xp, qp, collision.origin_parent)
    elseif gradient == :child 
        D = ∂norm∂d * -1.0 * ∂contact_point_origin∂q(xc, qc, collision.origin_child)
    end

    if gradient == :parent 
        FD = FiniteDiff.finite_difference_jacobian(q -> distance(collision, xp, Quaternion(q...), xc, qc), vector(qp))
    elseif gradient == :child 
        FD = FiniteDiff.finite_difference_jacobian(q -> distance(collision, xp, qp, xc, Quaternion(q...)), vector(qc))
    end

    return FD
    # @assert norm(D - FD, Inf) < 1.0e-5

    return D
end

# contact point in world frame
function contact_point(relative::Symbol, collision::SphereSphereCollision, xp, qp, xc, qc) 
    # contact origin points
    cop = contact_point_origin(xp, qp, collision.origin_parent) 
    coc = contact_point_origin(xc, qc, collision.origin_child)

    # direction of minimum distance (child to parent)
    d = cop - coc 
    dir = normalize(d)

    # contact point
    if relative == :parent
        return cop - collision.radius_parent * dir
    elseif relative == :child 
        return coc + collision.radius_child * dir
    end
end

function ∂contact_point∂x(relative::Symbol, jacobian::Symbol, collision::SphereSphereCollision, xp, qp, xc, qc)
    # contact origin points
    cop = contact_point_origin(xp, qp, collision.origin_parent) 
    coc = contact_point_origin(xc, qc, collision.origin_child)

    # direction of minimum distance (child to parent)
    d = cop - coc 
    dir = normalize(d)

    if relative == :parent 
        # cop - collision.radius_parent * dir
        if jacobian == :parent 
            ∂c∂x = ∂contact_point_origin∂x(xp, qp, collision.origin_parent)
            X = ∂c∂x 
            X -= collision.radius_parent * ∂normalize∂x(d) * ∂c∂x
        elseif jacobian == :child 
            X = -1.0 * collision.radius_parent * ∂normalize∂x(d) * -1.0 * ∂contact_point_origin∂x(xc, qc, collision.origin_child)
        end
    elseif relative == :child 
        # coc + collision.radius_child * dir
        if jacobian == :parent 
            X = 1.0 * collision.radius_child * ∂normalize∂x(d) * ∂contact_point_origin∂x(xp, qp, collision.origin_parent)
        elseif jacobian == :child 
            ∂c∂x = ∂contact_point_origin∂x(xc, qc, collision.origin_child)
            X = ∂c∂x 
            X += collision.radius_child * ∂normalize∂x(d) * -1.0 * ∂c∂x
        end
    end

    if jacobian == :parent
        FD =  FiniteDiff.finite_difference_jacobian(x -> contact_point(relative, collision, x, qp, xc, qc), xp)
    elseif jacobian == :child 
        FD = FiniteDiff.finite_difference_jacobian(x -> contact_point(relative, collision, xp, qp, x, qc), xc)
    end

    return FD
    # @assert norm(X - FD, Inf) < 1.0e-5

    return X
end

function ∂contact_point∂q(relative::Symbol, jacobian::Symbol, collision::SphereSphereCollision, xp, qp, xc, qc)
    # contact origin points
    cop = contact_point_origin(xp, qp, collision.origin_parent) 
    coc = contact_point_origin(xc, qc, collision.origin_child)

    # direction of minimum distance (child to parent)
    d = cop - coc 
    dir = normalize(d)

    if relative == :parent 
        # cop - collision.radius_parent * dir
        if jacobian == :parent 
            ∂c∂q = ∂contact_point_origin∂q(xp, qp, collision.origin_parent)
            Q = ∂c∂q 
            Q -= collision.radius_parent * ∂normalize∂x(d) * ∂c∂q
        elseif jacobian == :child 
            Q = -1.0 * collision.radius_parent * ∂normalize∂x(d) * -1.0 * ∂contact_point_origin∂q(xc, qc, collision.origin_child)
        end
    elseif relative == :child 
        # coc + collision.radius_child * dir
        if jacobian == :parent 
            Q = 1.0 * collision.radius_child * ∂normalize∂x(d) * ∂contact_point_origin∂q(xp, qp, collision.origin_parent)
        elseif jacobian == :child 
            ∂c∂q = ∂contact_point_origin∂q(xc, qc, collision.origin_child)
            Q = ∂c∂q 
            Q += collision.radius_child * ∂normalize∂x(d) * -1.0 * ∂c∂q
        end
    end

    if jacobian == :parent
        FD = FiniteDiff.finite_difference_jacobian(q -> contact_point(relative, collision, xp, Quaternion(q...), xc, qc), vector(qp))
    elseif jacobian == :child 
        FD = FiniteDiff.finite_difference_jacobian(q -> contact_point(relative, collision, xp, qp, xc, Quaternion(q...)), vector(qc))
    end

    return FD

    # @assert norm(Q - FD, Inf) < 1.0e-5

    return Q
end


# The normal is determined by the centers even when the two surface points
# coincide. Normalizing their difference loses precision as the gap approaches
# zero and is undefined at exact contact, despite a unique center direction.
function sphere_sphere_center_direction(c::SphereSphereCollision, xp, qp, xc, qc)
    d = contact_point_origin(xp, qp, c.origin_parent) -
        contact_point_origin(xc, qc, c.origin_child)
    length = norm(d)
    isfinite(length) && length > 0 || throw(DomainError(d, "sphere-sphere center direction is undefined"))
    return d, length
end

function contact_normal(c::SphereSphereCollision, xp, qp, xc, qc)
    d, length = sphere_sphere_center_direction(c, xp, qp, xc, qc)
    return (d / length)'
end

function ∂contact_normal_transpose∂x(side::Symbol, c::SphereSphereCollision, xp, qp, xc, qc)
    d, length = sphere_sphere_center_direction(c, xp, qp, xc, qc)
    n = d / length
    D = (sI(3) - n * n') / length
    side == :parent && return D
    side == :child && return -D
    throw(ArgumentError("contact side must be :parent or :child"))
end

function sphere_origin_raw_quaternion_jacobian(origin, q)
    # vector_rotate divides its homogeneous quaternion rotation by norm(q)^2.
    # Include the radial chain term, also for non-unit raw quaternions.
    u = vector(q)
    norm2 = dot(u, u)
    isfinite(norm2) && norm2 > 0 || throw(DomainError(u, "quaternion must be finite and nonzero"))
    rotated = vector_rotate(origin, q)
    return (∂rotation_matrix∂q(q, origin) - 2 * rotated * u') / norm2
end

function ∂contact_normal_transpose∂q(side::Symbol, c::SphereSphereCollision, xp, qp, xc, qc)
    D = ∂contact_normal_transpose∂x(side, c, xp, qp, xc, qc)
    side == :parent && return D * sphere_origin_raw_quaternion_jacobian(c.origin_parent, qp)
    return D * sphere_origin_raw_quaternion_jacobian(c.origin_child, qc)
end

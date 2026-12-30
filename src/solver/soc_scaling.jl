"""Local second-order-cone algebra used by the optional NT diagnostics.

The Lorentz cone L₃ is represented by the Jordan isomorphism

    (x₀,x₁,x₂) ↦ [x₀+x₁  x₂; x₂  x₀-x₁].

All operations here are local to one 3-vector contact block.  No global
scaling matrix is constructed.
"""

function soc_eigenvalues(x::SVector{3,T}) where T
    r = norm(x[SUnitRange(2,3)])
    SVector(x[1] + r, x[1] - r)
end

function soc_eigenvalues(x::AbstractVector{T}) where T
    length(x) == 3 || throw(DimensionMismatch("SOC block must have length 3"))
    soc_eigenvalues(SVector{3,T}(x))
end

function soc_is_interior(x::SVector{3,T}; margin::T=zero(T)) where T
    isfinite(margin) && margin >= zero(T) || return false
    all(isfinite, x) || return false
    λ = soc_eigenvalues(x)
    λ[1] > margin && λ[2] > margin
end

function soc_is_interior(x::AbstractVector{T}; margin=zero(T)) where T
    soc_is_interior(SVector{3,T}(x); margin=convert(T, margin))
end

function _soc_matrix(x::SVector{3,T}) where T
    @SMatrix [x[1] + x[2] x[3]; x[3] x[1] - x[2]]
end

function _soc_vector(X::AbstractMatrix{T}) where T
    @SVector [(X[1,1] + X[2,2]) / 2,
              (X[1,1] - X[2,2]) / 2,
              (X[1,2] + X[2,1]) / 2]
end

function _soc_spd_power(X::AbstractMatrix{T}, p::Real) where T
    F = eigen(Symmetric(Matrix{T}(X)))
    minimum(F.values) > zero(T) || throw(DomainError(F.values, "SOC scaling matrix is not positive definite"))
    U = F.vectors
    U * Diagonal(F.values .^ p) * U'
end

function _soc_operator_from_congruence(G::AbstractMatrix{T}) where T
    cols = ntuple(9) do k
        j = (k - 1) ÷ 3 + 1
        i = (k - 1) % 3 + 1
        e = SVector{3,T}(ntuple(q -> q == j ? one(T) : zero(T), 3))
        _soc_vector(G * _soc_matrix(e) * G)[i]
    end
    SMatrix{3,3,T,9}(cols)
end

function _soc_identity(::Type{T}) where T
    SMatrix{3,3,T,9}(
        one(T), zero(T), zero(T),
        zero(T), one(T), zero(T),
        zero(T), zero(T), one(T))
end

function _soc_invalid(::Type{T}, reason) where T
    I3 = _soc_identity(T)
    (; valid=false, reason, W=I3, W_inv=I3,
       primal_eigenvalues=SVector{2,T}(NaN,NaN),
       dual_eigenvalues=SVector{2,T}(NaN,NaN),
       scaled_primal=SVector{3,T}(NaN,NaN,NaN),
       scaled_dual=SVector{3,T}(NaN,NaN,NaN),
       condition_estimate=T(Inf))
end

"""Compute a local Nesterov–Todd scaling for two interior SOC points.

`W` is the self-adjoint local operator satisfying `W*W*s == γ` up to
roundoff.  Consequently `W*s == W_inv*γ`, the common scaled point used by
primal-dual predictor/corrector methods.
"""
function soc_nt_scaling(s::SVector{3,T}, γ::SVector{3,T}; margin::T=zero(T)) where T
    soc_is_interior(s; margin) || return _soc_invalid(T, :primal_not_interior)
    soc_is_interior(γ; margin) || return _soc_invalid(T, :dual_not_interior)
    try
        S = _soc_matrix(s); Z = _soc_matrix(γ)
        S_invhalf = _soc_spd_power(S, -0.5)
        S_half = _soc_spd_power(S, 0.5)
        G = S_invhalf * _soc_spd_power(S_half * Z * S_half, 0.5) * S_invhalf
        H = _soc_spd_power(G, 0.5)
        H_inv = _soc_spd_power(H, -1.0)
        W = _soc_operator_from_congruence(H)
        W_inv = _soc_operator_from_congruence(H_inv)
        scaled_s = W * s
        scaled_γ = W_inv * γ
        cond = opnorm(H) * opnorm(H_inv)
        (; valid=true, reason=:ok, W, W_inv,
           primal_eigenvalues=soc_eigenvalues(s),
           dual_eigenvalues=soc_eigenvalues(γ),
           scaled_primal=scaled_s, scaled_dual=scaled_γ,
           condition_estimate=cond)
    catch err
        reason = err isa DomainError ? :scaling_not_spd : :scaling_failure
        _soc_invalid(T, reason)
    end
end

function soc_nt_scaling(s::AbstractVector{T}, γ::AbstractVector{T}; margin=zero(T)) where T
    soc_nt_scaling(SVector{3,T}(s), SVector{3,T}(γ); margin=convert(T, margin))
end

soc_apply_scaling(W::SMatrix{3,3,T,9}, x::SVector{3,T}) where T = W * x
soc_apply_scaling_transpose(W::SMatrix{3,3,T,9}, x::SVector{3,T}) where T = W' * x

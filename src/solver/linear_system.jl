"""Add a controlled diagonal shift to every Newton/KKT diagonal block.

The shift is applied after `set_entries!` and before LDU factorization.  It
only changes the search direction; the next `set_entries!` rebuilds the
unshifted physical Jacobian and the certificate is always evaluated on that
unshifted system.  This is intentionally a separate opt-in helper so a
regularized direction cannot silently become a relaxed forward solve.
"""
function _regularize_kkt_diagonal!(system, λ)
    isfinite(λ) && λ >= 0 || throw(ArgumentError("KKT regularization must be finite and nonnegative"))
    iszero(λ) && return system
    for i in axes(system.matrix_entries, 1)
        entry = system.matrix_entries[i, i]
        entry.value = entry.value + λ * I
        entry.isinverted = false
    end
    system
end

function _next_kkt_regularization(current, growth, maximum; stalled)
    isfinite(current) && current >= 0 || throw(ArgumentError("invalid KKT regularization"))
    isfinite(growth) && growth >= 1 || throw(ArgumentError("KKT growth must be >= 1"))
    isfinite(maximum) && maximum >= 0 || throw(ArgumentError("invalid KKT regularization maximum"))
    iszero(current) && return zero(current)
    stalled ? min(maximum, current * growth) : current / growth
end

function _factorize_kkt!(mechanism, opts; regularization=nothing)
    λ = something(regularization,
        _solver_opt(opts, :kkt_regularization, zero(eltype(mechanism.system.matrix_entries[1, 1].value))))
    _regularize_kkt_diagonal!(mechanism.system, λ)
    ldu_factorization!(mechanism.system)
    ldu_backsubstitution!(mechanism.system)
    λ
end

function set_entries!(mechanism::Mechanism)
    system = mechanism.system

    for id in reverse(system.dfs_list)
        for child_id in system.cyclic_children[id]
            zero_LU!(get_entry(system, id, child_id), get_entry(system, child_id, id))
        end

        node = get_node(mechanism, id)
        set_matrix_vector_entries!(mechanism, get_entry(system, id, id), get_entry(system, id), node)

        for child_id in children(system,id)
            set_LU!(mechanism, get_entry(system, id, child_id), get_entry(system, child_id, id), node, get_node(mechanism, child_id))
        end
    end
    return
end

function _nt_node_transform(contact::ContactConstraint{T,N,Nc,Cs,N½}) where
        {T,N,Nc,Cs<:NonlinearContact{T,N},N½}
    s = contact.impulses_dual[2][SA[2,3,4]]
    γ = contact.impulses[2][SA[2,3,4]]
    nt = soc_nt_scaling(s, γ)
    nt.valid || return nothing
    dim = 2N½
    D = Matrix{T}(I, dim, dim)
    D[SA[2,3,4],SA[2,3,4]] .= Matrix(nt.W_inv)
    γidx = N½ .+ SA[2,3,4]
    D[γidx,γidx] .= Matrix(nt.W)
    (;D, nt)
end

_nt_node_transform(contact) = nothing

function _apply_nt_scaling!(mechanism)
    system = mechanism.system
    transforms = Dict{Int,Matrix}()
    for contact in mechanism.contacts
        tr = _nt_node_transform(contact)
        tr === nothing || (transforms[contact.id] = tr.D)
    end
    isempty(transforms) && return transforms
    Irows, Jcols, entries = findnz(system.matrix_entries)
    for k in eachindex(entries)
        left = get(transforms, Irows[k], nothing)
        right = get(transforms, Jcols[k], nothing)
        (left === nothing && right === nothing) && continue
        A = entries[k].value
        l = left === nothing ? Matrix{eltype(A)}(I, size(A,1), size(A,1)) : left
        r = right === nothing ? Matrix{eltype(A)}(I, size(A,2), size(A,2)) : right
        entries[k].value = convert(typeof(A), l * Matrix(A) * r)
        entries[k].isinverted = false
    end
    for (id,D) in transforms
        v = system.vector_entries[id]
        v.value = convert(typeof(v.value), D * v.value)
    end
    transforms
end

function _restore_nt_direction!(mechanism, transforms)
    isempty(transforms) && return nothing
    for (id,D) in transforms
        v = mechanism.system.vector_entries[id]
        v.value = convert(typeof(v.value), D * v.value)
    end
    nothing
end

function set_LU!(mechanism::Mechanism, matrix_entry_L::Entry, matrix_entry_U::Entry, nodea::Node, nodeb::Node)
    L, U = off_diagonal_jacobians(mechanism, nodea, nodeb)
    matrix_entry_L.value = L
    matrix_entry_U.value = U
    return
end

function zero_LU!(matrix_entry_L::Entry, matrix_entry_U::Entry)
    matrix_entry_L.value *= 0
    matrix_entry_U.value *= 0
    return
end

function pull_residual!(mechanism::Mechanism)
	for i in eachindex(mechanism.residual_entries)
        pull_residual!(mechanism.residual_entries[i], mechanism.system.vector_entries[i])
	end
	return
end

function pull_residual!(residual_entry, vector_entry)
    residual_entry.value = vector_entry.value
end

function push_residual!(mechanism::Mechanism)
	for i in eachindex(mechanism.residual_entries)
        push_residual!(mechanism.system.vector_entries[i], mechanism.residual_entries[i])
	end
	return
end

function push_residual!(vector_entry, residual_entry)
    vector_entry.value = residual_entry.value
end

function update!(body::Body)
    body.state.vsol[1] = body.state.vsol[2]
    body.state.ωsol[1] = body.state.ωsol[2]
    return
end

function update!(joint::JointConstraint)
    joint.impulses[1] = joint.impulses[2]
    return
end

function update!(contact::ContactConstraint)
    contact.impulses_dual[1] = contact.impulses_dual[2]
    contact.impulses[1] = contact.impulses[2]
    return
end



function get_contact_gradients(mechanism::Mechanism{T,Nn,Ne,Nb,Ni}) where {T,Nn,Ne,Nb,Ni}
	timestep= mechanism.timestep
	nc = sum(Dojo.data_dim.(mechanism.contacts))

	for entry in mechanism.data_matrix.nzval # reset matrix
		entry.value .= 0.0
	end
	jacobian_data!(mechanism.data_matrix, mechanism)
	nodes = [mechanism.joints; mechanism.bodies; mechanism.contacts]
	dimrow = length.(nodes)
	dimcol = data_dim.(nodes)
	index_row = [1+sum(dimrow[1:i-1]):sum(dimrow[1:i]) for i in 1:length(dimrow)]
	index_col = [1+sum(dimcol[1:i-1]):sum(dimcol[1:i]) for i in 1:length(dimcol)]

	index_state = [index_col[body.id][[14:16; 8:10; 17:19; 11:13]] for body in mechanism.bodies] # ∂ x2 v15 q2 ω15
	# index_control = [index_col[joint.id][1:input_dimension(joint)] for joint in mechanism.joints] # ∂ u
	index_contact = [index_col[contact.id][1:data_dim(contact)] for contact in mechanism.contacts] # ∂ θ

	datamat = full_matrix(mechanism.data_matrix, false, dimrow, dimcol)
	solmat = full_matrix(mechanism.system)

	# data Jacobian
	data_jacobian = solmat \ datamat #TODO: use pre-factorization

	# Jacobian
	jacobian_state = zeros(12Nb,12Nb)
	# jacobian_control = zeros(12Nb,nu)
	jacobian_contact = zeros(12Nb,nc)
	for (i, body) in enumerate(mechanism.bodies)
		id = body.id
		# Fill in gradients of v25, ω25
		jacobian_state[12*(i-1) .+ [4:6; 10:12],:] += data_jacobian[index_row[id], vcat(index_state...)]
		# jacobian_control[12*(i-1) .+ [4:6; 10:12],:] += data_jacobian[index_row[id], vcat(index_control...)]
		jacobian_contact[12*(i-1) .+ [4:6; 10:12],:] += data_jacobian[index_row[id], vcat(index_contact...)]

		# Fill in gradients of x3, q3
		x2 = body.state.x2
		q2 = body.state.q2
		v25 = body.state.vsol[2]
		ω25 = body.state.ωsol[2]
		q3 = next_orientation(q2, ω25, timestep)
		jacobian_state[12*(i-1) .+ (1:3), :] += linear_integrator_jacobian_velocity(x2, v25, timestep) * data_jacobian[index_row[id][1:3], vcat(index_state...)]
		jacobian_state[12*(i-1) .+ (1:3), 12*(i-1) .+ (1:3)] += linear_integrator_jacobian_position(x2, v25, timestep)
		jacobian_state[12*(i-1) .+ (7:9), :] += LVᵀmat(q3)' * rotational_integrator_jacobian_velocity(q2, ω25, timestep) * data_jacobian[index_row[id][4:6], vcat(index_state...)]
		jacobian_state[12*(i-1) .+ (7:9), 12*(i-1) .+ (7:9)] += LVᵀmat(q3)' * rotational_integrator_jacobian_orientation(q2, ω25, timestep, attjac=true)

		# jacobian_control[12*(i-1) .+ (1:3),:] += linear_integrator_jacobian_velocity(x2, v25, timestep) * data_jacobian[index_row[id][1:3], vcat(index_control...)]
		# jacobian_control[12*(i-1) .+ (7:9),:] += LVᵀmat(q3)' * rotational_integrator_jacobian_velocity(q2, ω25, timestep) * data_jacobian[index_row[id][4:6], vcat(index_control...)]

		jacobian_contact[12*(i-1) .+ (1:3),:] += linear_integrator_jacobian_velocity(x2, v25, timestep) * data_jacobian[index_row[id][1:3], vcat(index_contact...)]
		jacobian_contact[12*(i-1) .+ (7:9),:] += LVᵀmat(q3)' * rotational_integrator_jacobian_velocity(q2, ω25, timestep) * data_jacobian[index_row[id][4:6], vcat(index_contact...)]
	end

	return jacobian_state, jacobian_contact
end

"""
    get_contact_impulse_jacobians(mechanism)

Return the Jacobian of the solved contact impulse vector with respect to the
current minimal state and joint input.  The returned `gamma` rows contain the
normal/tangential impulse ordering used by each contact, while `state` and
`control` are derivatives of those rows with respect to the complete minimal
state and joint input vectors.

This uses the same implicit KKT linearization as the ordinary Dojo state and
control Jacobians.  It is valid only for the converged Newton branch currently
stored in `mechanism`; callers must reject active-set changes or non-finite
certificates before using the result for optimization.
"""
function get_contact_impulse_jacobians(mechanism::Mechanism{T,Nn,Ne,Nb,Ni}) where {T,Nn,Ne,Nb,Ni}
    nodes = [mechanism.joints; mechanism.bodies; mechanism.contacts]
    dimrow = length.(nodes)
    dimcol = data_dim.(nodes)
    index_row = [1 + sum(dimrow[1:i-1]):sum(dimrow[1:i]) for i in eachindex(nodes)]
    index_col = [1 + sum(dimcol[1:i-1]):sum(dimcol[1:i]) for i in eachindex(nodes)]

    # Rebuild the residual DATA Jacobian at the already converged solution.
    for entry in mechanism.data_matrix.nzval
        entry.value .= 0.0
    end
    jacobian_data!(mechanism.data_matrix, mechanism)
    datamat = full_matrix(mechanism.data_matrix, false, dimrow, dimcol)
    solmat = full_matrix(mechanism.system)
    data_jacobian = solmat \ datamat

    state_cols = isempty(mechanism.bodies) ? Int[] :
        vcat((index_col[body.id][[14:16; 8:10; 17:19; 11:13]] for body in mechanism.bodies)...)
    control_cols = isempty(mechanism.joints) ? Int[] :
        vcat((index_col[joint.id][1:input_dimension(joint)] for joint in mechanism.joints)...)
    current_minimal = maximal_to_minimal(mechanism, get_maximal_state(mechanism))
    min_to_max = minimal_to_maximal_jacobian(mechanism, current_minimal)

    gamma_rows = Int[]
    for contact in mechanism.contacts
        nhalf = Int(length(contact) / 2)
        append!(gamma_rows, collect(index_row[contact.id][nhalf + 1:2nhalf]))
    end
    nγ = length(gamma_rows)
    state_data = isempty(state_cols) ? zeros(T, nγ, 0) : data_jacobian[gamma_rows, state_cols]
    control = isempty(control_cols) ? zeros(T, nγ, 0) : data_jacobian[gamma_rows, control_cols]
    state = state_data * min_to_max
    (;state, control, gamma_rows, nγ)
end

"""
    contact_impulse_vjp(mechanism, cotangent)

Contract the solved contact-impulse Jacobian against a cotangent.  This is the
VJP used by differentiable reward terms; it intentionally exposes no solver
fallback and leaves active-set validity to the caller.  A caller may provide
an independently assembled fixed-solution state sensitivity (for example, a
coordinate-specific implicit residual linearization) through
`solution_state_jacobian`; the contact selector is then applied directly to
that KKT sensitivity.
"""
function contact_impulse_vjp(mechanism::Mechanism, cotangent::AbstractVector;
        solution_state_jacobian=nothing)
    jac = get_contact_impulse_jacobians(mechanism)
    length(cotangent) == jac.nγ || throw(DimensionMismatch("contact impulse cotangent length"))
    state = if solution_state_jacobian === nothing
        jac.state' * cotangent
    else
        S = solution_state_jacobian
        size(S, 1) >= maximum(jac.gamma_rows) ||
            throw(DimensionMismatch("solution state Jacobian row count"))
        vec(S[jac.gamma_rows, :]' * cotangent)
    end
    (;state=vec(state), control=vec(jac.control' * cotangent))
end

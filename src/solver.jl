"""
Sets up the Perturbed Utility Route Choice problem on graph `g` between source `src` and destination `dst` as a `JuMP`
model.

Returns the model.
"""
function setup_problem(g, src, dst; solver=Ipopt.Optimizer, init_flow=zeros(Float64, size(g.incidence_matrix, 2)))
    num_verts, num_edges = size(g.incidence_matrix)
    b = spzeros(num_verts)
    b[src] = -1.0
    b[dst] = 1.0

    model = Model(solver)
    set_silent(model)
    @variable(model, 1 >= x[i=1:num_edges] >= 0, start = init_flow[i])
    @constraint(model, flow_conservation(x, g) .<= b)
    @constraint(model, flow_conservation(x, g) .>= b)
    @objective(model, Max, utility(x, g))

    return model
end

"""
Solves the Perturbed Utility Route Choice problem and checks for convergence.

Returns a vector of flows.
"""
function solve_problem!(model)
    optimize!(model)
    @assert (termination_status(model) == LOCALLY_SOLVED) "$(termination_status(model))"
    # @assert (termination_status(model) == ALMOST_LOCALLY_SOLVED) "$(termination_status(model))"
    return value.(model[:x])
end

"""
Calculates the flows along the edges of graph `g` for the given trip `trip`.

Returns a tuple of vectors with the unit flows and the flows weighted by the number of users of the given trip `trip`.
"""
function get_od_flow(g, trip; tol=1e-4)
    prob = setup_problem(g, trip.origin, trip.destination)
    sol = solve_problem!(prob)   

    unit_flow = sparse(sol)
    droptol!(unit_flow, tol)

    flow  = unit_flow .* trip.number_of_users

    return unit_flow, flow 
end
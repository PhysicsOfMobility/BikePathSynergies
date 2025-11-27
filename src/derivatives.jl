# MARK: Derivatives basics
"""
Struct collecting the flow graph with edges `e` where `flow[e] ∈ (0,1)`,
the matrix mapping the non-extreme cycles to edges in the reduced graph,
the non-extreme flows and a vector associating the indices of the new edges with
the indices of the old graph with extreme flows.
"""
struct ReducedCycles
    "Matrix mapping cycles of the cycle basis to edges in the reduced graph:
    `B[n,i] == 1` or `B[n,i] == -1` means that the edge `n` is contained in cycle `i`.
    The value is positive, if the directed edge points along the arbitrarily choosen
    direction of the cycle, otherwise, it is negative."
    B::Matrix{Float64}
    "The reduced flow graph, containing only edges with flow in `(0,1)`"
    g::FlowGraph
    "The flows associated with the edges in the reduced flow graph"
    flows::Vector{Float64}
    "Mapping of new edge ids to old edge ids: `new2old[i] == j` means that edge `i`
    the reduced flow graph corresponds to edge `j` in the original graph"
    new2old::Vector{Int}
end

"""
Calculates the oriented cycle matrix used to map between cycles of non-zero flow
and edges of non zero flow.

Returns an instance of [`ReducedCycles`](@ref).
"""
function oriented_cycle_matrix(g, flows; tol=1e-4)
    # find cycles of g with edges where flows is non-zero or non-one
    new2old = findall(tol .< abs.(flows) .< (1 - tol))

    # mapping between old and new edge ids
    id2edge = Dict(v => k for (k, v) in g.edge2id)
    new_edge_ids = Dict{Tuple{Int,Int},Int}(id2edge[i_old] => i_new for (i_new, i_old) in enumerate(new2old))

    # build new, reduced graph
    non_zero_graph = FlowGraph(g.lengths[new2old], g.utility_rates[new2old], g.utility_rates_change[new2old], g.incidence_matrix[:, new2old], new_edge_ids)

    # find cycle basis of UNDIRECTED graph
    cb = cycle_basis(UndirectedFlowGraph(non_zero_graph))

    # build cycle matrix, respecting the direction of the edges in the reduced graph
    B = zeros(Float64, length(new2old), length(cb))
    for (i, cycle) in enumerate(cb)
        for (s, d) in partition([cycle; cycle[1]], 2, 1)
            e_id = findfirst(eachcol(non_zero_graph.incidence_matrix)) do c
                c[s] != 0 && c[d] != 0
            end
            e = non_zero_graph.incidence_matrix[:, e_id]
            B[e_id, i] = e[s] == -1 ? 1 : -1
        end
    end
    return ReducedCycles(B, non_zero_graph, flows[new2old], new2old)
end

# MARK: Calculate derivatives
"""
Given a [`ReducedCycles`](@ref) instance, calculates the first order, partial derivatives
of the flows with respect to changes in the utility-rates: ``\\frac{\\partial x_n}{\\partial u_m}``.

Returns an matrix `C` where `C[n,m]` is the value of the partial derivative of the flow on edge `n`
with respect to a change in utility rate on edge `m`. The edge-indices correspond to the indices
in the reduced graph in `reduced_cycles.g`. To expand the resulting matrix such, that the indices
correspond to the indices in the original graph, use [`pad_derivatives_to_original_size`](@ref).
"""
function edge_derivatives(reduced_cycles::ReducedCycles)
    g = reduced_cycles.g
    B = reduced_cycles.B
    flows = reduced_cycles.flows

    # Vectorized computation of A
    inv_flows = 1 .+ flows
    scaled_lengths = g.lengths ./ inv_flows
    A = B' * Diagonal(scaled_lengths) * B

    # Compute y efficiently
    y = B' .* g.lengths'

    # Solve the system efficiently, using LU factorization
    C = B * (lu(A) \ y)

    return C
end

"""
Exact implementation of partial, second order derivatives of flows with respect to utility rates on edge `m` in the 
reduced flow graph and all other edges. Takes the `reduced_cycles` object produced by [`oriented_cycle_matrix`](@ref) 
and the first order derivatives from [`edge_derivatives`](@ref).
"""
function second_edge_derivatives(reduced_cycles::ReducedCycles, C, m)
    g = reduced_cycles.g
    B = reduced_cycles.B
    flows = reduced_cycles.flows

    # Precompute terms
    inv_flows = 1 .+ flows
    inv_flows_sq = inv_flows .^ 2
    scaled_lengths = g.lengths ./ inv_flows

    # Compute A efficiently
    A = B' * Diagonal(scaled_lengths) * B

    # Extract column m from C
    C_m = C[:, m]

    # Compute element-wise scaling before matrix operations
    scaled_values = (g.lengths .* C_m .* C) ./ inv_flows_sq

    # Sum over edges
    y = B' * scaled_values

    # Solve the system efficiently, using LU factorization
    return B * (lu(A) \ y)
end

"""
Takes the derivatives indexed by edges in the reduced flow graph `derivatives`, the original flow graph `original_fg`
and the `reduced_cycles` and returns a matrix with the derivatives indexed by the edges in the original flow graph.
Every row and column not present in the reduced flow graph is set to zero.
"""
function pad_derivatives_to_original_size(derivatives, original_fg, reduced_cycles::ReducedCycles)
    num_edges_original = size(original_fg.incidence_matrix, 2)
    I = Int[]
    J = Int[]
    V = Float64[]

    new2old = reduced_cycles.new2old
    for (id_new, id_old) in enumerate(new2old)
        for (j_new, j_old) in enumerate(new2old)
            push!(I, id_old)
            push!(J, j_old)
            push!(V, derivatives[id_new, j_new])
        end
    end

    return sparse(I, J, V, num_edges_original, num_edges_original)
end

"""
Total first order derivative of the cost (the linear part of the utility, without the perturbation)
with respect to a change of utility rate on the edges. Returns a vector, indexed by the
edges in `g`. The resulting values can be negative. Building a bike path on this street
will reduce traffic on "better" streets, thus decreasing the overall performance of the
system when measured without the utility-perturbation.

Multiplying the derivative on each edge by the change in utility-rate `Δu_e` we receive
a first order approximation for how much an edge will improve when building a bike path
here.
"""
function total_cost_fo_derivative(g, flows, derivs)
    (g.lengths .* flows) + ((g.lengths .* g.utility_rates)' * derivs)'
end

"""
Total first order derivative of the perturbed utility with respect to a change of utility rate on the edges.
Returns a vector, indexed by the edges in `g`. Multiplied by the change in utility rate on each edge,
`Δu_e`, this gives a linear approximation for the improvement of an edge when building a bike path on this edge.
"""
function total_utility_fo_derivative(g, flows, derivs)
    (g.lengths .* flows) + ((g.lengths .* g.utility_rates)' * derivs)' - ((g.lengths .* log.(1 .+ flows))' * derivs)'
end

"""
Total second order derivative of the cost (the linear part of the utility, without the perturbation)
with respect to a change of utility rate on the given edge `m`and all edges. Returns a vector, indexed by the
edges in `g`. The resulting values can be negative. Building a bike path on this street
will reduce traffic on "better" streets, thus decreasing the overall performance of the
system when measured without the utility-perturbation.

Multiplied by the change in utility rate on edge `m`and each edge, `Δu_m` and `Δu_e`, this gives a second order approximation for the improvement of edge `m` and an edge when building a bike path on these edges.
"""
function total_cost_so_derivative(g, fo_derivs, so_derivs, m)
    @. (g.lengths[m] * @view(fo_derivs[m, :])) +
    (g.lengths * @view(fo_derivs[:, m])) +
    $((g.lengths .* g.utility_rates)' * so_derivs)'
end

"""
Total second order derivative of the perturbed utility with respect to a change of utility rate on edge `m` and all edges of `g`.
Returns a vector, indexed by the edges in `g`. Multiplied by the change in utility rate on edge `m`and each edge,
`Δu_m` and `Δu_e`, this gives a second order approximation for the improvement of edge `m` and an edge when building a bike path on these edges.
"""
function total_utility_so_derivative(g, flows, fo_derivs, so_derivs, m)
    @. (g.lengths[m] * @view(fo_derivs[m, :])) + (g.lengths * @view(fo_derivs[:, m])) -
    $(@.((g.lengths * (1 / (1 + flows)) * @view(fo_derivs[:, m])))' * fo_derivs)' +
    $(@.((g.lengths * (g.utility_rates - log(1 + flows))))' * so_derivs)'
end

function flow_est_boundary(flow, fo_deriv, util_rate_change)
    alpha = flow ./ (fo_deriv .* util_rate_change)
    alpha = minimum(alpha[alpha .> 0])
    return flow + fo_deriv .* (alpha * util_rate_change)
end

function full_trip_utility_derivative_boundary(g, rc::ReducedCycles, flow, trip; tol_flow=1e-4, tol_util_change=1e-6)
    fo_der = edge_derivatives(rc)
    fo_der_padded = pad_derivatives_to_original_size(fo_der, g, rc)

    for edge_rc in 1:ne(rc.g)
        edge = rc.new2old[edge_rc]
        flow_est = flow + fo_der_padded[:, edge] .* g.utility_rates_change[edge]
        droptol!(flow_est, tol_flow)
        
        while !(all(>=(0), flow_est))
            flow_est_edge = flow_est_boundary(flow, fo_der_padded[:, edge], g.utility_rates_change[edge])
            rc_est = oriented_cycle_matrix(g, flow_est, tol=tol_flow)

            fo_der = edge_derivatives(rc_est)
            fo_der_padded = pad_derivatives_to_original_size(fo_der, g, rc_est)

            flow_est = flow + fo_der_padded[:, edge] .* g.utility_rates_change[edge]
        end
    end

    util_change_fo = total_utility_fo_derivative(g, flow, fo_der_padded) .* g.utility_rates_change * trip.number_of_users
    droptol!(util_change_fo, tol_util_change)

    util_change_so = so_trip_utility_derivative(g, rc, flow, trip, fo_der, fo_der_padded; tol_util_change=tol_util_change)

    return util_change_fo, util_change_so
end

"""
Total first and second order estimation of the change in the perturbed utility with respect to a change of utility rate on all edges of `g` for a single trip `trip`.
Returns a tuple (vector, vector, matrix) of the first order contributions, second order contributions for upgradeing a single edge, and the synergies when upgrading two edges.
They are indexed by the edges in `g`.
"""
function full_trip_utility_derivative(g, rc::ReducedCycles, flow, trip; tol_util_change=1e-6)

    util_change_fo, fo_der, fo_der_padded = fo_trip_utility_derivative(g, rc, flow, trip; tol_util_change=tol_util_change)

    util_change_so = so_trip_utility_derivative(g, rc, flow, trip, fo_der, fo_der_padded; tol_util_change=tol_util_change)

    return util_change_fo, util_change_so
end

"""
Total first order estimation of the change in the perturbed utility with respect to a change of utility rate on all edges of `g` for a single trip `trip`.
Returns a tuple (vector, vector, matrix) of the first order contributions indexed by the edges in `g`, first order derivative in the reduced graph of the cycle basis `rc`, and first order derivative in the complete graph `g`.
"""
function fo_trip_utility_derivative(g, rc::ReducedCycles, flow, trip; tol_util_change=1e-6)
    fo_der = edge_derivatives(rc)
    fo_der_padded = pad_derivatives_to_original_size(fo_der, g, rc)

    util_change_fo = total_utility_fo_derivative(g, flow, fo_der_padded) .* g.utility_rates_change * trip.number_of_users
    droptol!(util_change_fo, tol_util_change)

    return util_change_fo, fo_der, fo_der_padded
end

"""
Total second order estimation of the change in the perturbed utility with respect to a change of utility rate on all edges of `g` for a single trip `trip`.
Returns a tuple (vector, matrix) for the second order contributions for upgrading a single edge, the synergies when upgrading two edges, both indexed by the edges in `g`.
"""
function so_trip_utility_derivative(g, rc::ReducedCycles, flow, trip, fo_der, fo_der_padded; tol_util_change=1e-6)
    # setup arrays for this trip
    util_change_so = spzeros((ne(g), ne(g)))

    # calculate estimated additon by second order derivative and synergy for all edges of the reduced flow graph
    for edge_rc in 1:ne(rc.g)
        # get edge id in the complete graph
        edge = rc.new2old[edge_rc]
        
        # calculate second order derivative for reduced graph and pad it to complete graph
        so_der = second_edge_derivatives(rc, fo_der, edge_rc)
        so_der_padded = pad_derivatives_to_original_size(so_der, g, rc)
        
        # calculate total utility 
        so_util = sparse(total_utility_so_derivative(g, flow, fo_der_padded, so_der_padded, edge) * g.utility_rates_change[edge] .* g.utility_rates_change * trip.number_of_users)
        droptol!(so_util, tol_util_change)

        # add contirbution of this edge
        util_change_so[:, edge] += 0.5 * so_util
    end
    
    return util_change_so
end
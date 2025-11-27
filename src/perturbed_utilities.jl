"Perturbation function for PURC `(1+x) * ln(1+x) - x`."
f(x) = ((1 + x) * log(1 + x)) - x

"Total perturbed utility of the graph `g` for the flow vector `x`."
utility(x, g::FlowGraph) = g.lengths' * (g.utility_rates .* x) - g.lengths' * f.(x)

utility_gradient(x, g::FlowGraph) = g.lengths .* g.utility_rates - g.lengths .* log.(1 .+ x)
utility_hessian(x, g::FlowGraph) = spdiagm(- g.lengths ./ (1 .+ x))

"LHS of the flow conservation constraint on each node. If the constraint is met,
the returned vector should be -1 at the source-node of the flow, 1 at the destination node 
and 0 everywhere else."
flow_conservation(x, g::FlowGraph) = g.incidence_matrix * x

"""
Early attempt at somehow mapping the fitted utility rates from
[Bikeability and the induced demand for cycling](https://www.pnas.org/doi/full/10.1073/pnas.2220515120)
To the edges of the Dresden network.
(Note: Most edges will still have very similar utility rates as we do not have many of the parameters
that have been fitted in the paper. Also, there is something strange going on with the signs
of all of these numbers. We flipped them here.)
"""
function utility_rate(
    edge, 
    base_utility_rate=-0.456,
    st_utility_rate=(primary=-0.05, secondary=-0.005, tertiary=-0.005, residential=0.0, bike_path=0.089),
    bp_modifiers=(primary=0.154, secondary=0.101, tertiary=0.101, residential=0.065, bike_path=0.0),
    bp_utility_change=(primary=0.154, secondary=0.101, tertiary=0.101, residential=0.065, bike_path=0.0),
    slope_utility_rate=(slope=0.035, rate=-7.559),
    )
    edge_utility_rate = base_utility_rate

    edge_utility_rate += st_utility_rate[Symbol(edge.street_type)]

    if edge.bike_path
        edge_utility_rate += bp_modifiers[Symbol(edge.street_type)]
        edge_utility_rate_change = 0.0
    else
        edge_utility_rate_change = bp_utility_change[Symbol(edge.street_type)]
    end

    if edge.slope > slope_utility_rate[:slope]
        edge_utility_rate += slope_utility_rate[:rate]
    end

    return edge_utility_rate, edge_utility_rate_change
end
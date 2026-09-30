# MARK: CalculationResult
"""
Result of running [`flows_and_derivatives`](@ref).
"""
struct CompleteCalculationResult
    "combined user weighted flows along the edges"
    flows::Vector{Float64}
    "unit flows as columns for each trip, columns indexed by trip id"
    unit_flows::Matrix{Float64}
    "first order derivatives in flow C[n, m] indexed by derivative of the flow on edge `n`
    with respect to a change in utility rate on edge `m`"
    flows_fo_der::Matrix{Float64}
    "estimated second order self synergy change in utility indexed by edge id"
    flows_so_der::Array{Float64}
    "combined utility of all trips"
    utility::Float64
    "estimated first order change in utility indexed by edge id"
    utility_fo_estimation::Vector{Float64}
    "estimated second order self synergy change in utility indexed by edge id"
    utility_so_self_syn_estimation::Vector{Float64}
    "estimated second order cross synergy change in utility indexed by edge ids"
    utility_so_cross_syn_estimation::Matrix{Float64}
    "mapping from edge id to edge tuple"
    id2edge::Dict{Int64, Tuple{Int64, Int64}}
end

"""
Result of running [`flows`](@ref).
"""
struct FlowCalculationResult
    "combined user weighted flows along the edges"
    flows::Vector{Float64}
    "unit flows as columns for each trip, columns indexed by trip id"
    unit_flows::Matrix{Float64}
    "combined utility of all trips"
    utility::Float64
    "mapping from edge id to edge tuple"
    id2edge::Dict{Int64, Tuple{Int64, Int64}}
end

"""
Result of running [`flows_and_utility_derivatives`](@ref).
"""
struct FlowAndUtilityDerivativeCalculationResult
    "combined user weighted flows along the edges"
    flows::Vector{Float64}
    "unit flows as columns for each trip, columns indexed by trip id"
    unit_flows::Matrix{Float64}
    "combined utility of all trips"
    utility::Float64
    "estimated first order change in utility indexed by edge id"
    utility_fo_estimation::Vector{Float64}
    "estimated second order self synergy change in utility indexed by edge id"
    utility_so_self_syn_estimation::Vector{Float64}
    "estimated second order cross synergy change in utility indexed by edge ids"
    utility_so_cross_syn_estimation::Matrix{Float64}
    "mapping from edge id to edge tuple"
    id2edge::Dict{Int64, Tuple{Int64, Int64}}
end

"""
Result of running [`utility_derivatives`](@ref).
"""
struct UtilityDerivativeCalculationResult
    "estimated first order change in utility indexed by edge id"
    utility_fo_estimation::Vector{Float64}
    "estimated second order self synergy change in utility indexed by edge id"
    utility_so_self_syn_estimation::Vector{Float64}
    "estimated second order cross synergy change in utility indexed by edge ids"
    utility_so_cross_syn_estimation::Matrix{Float64}
    "mapping from edge id to edge tuple"
    id2edge::Dict{Int64, Tuple{Int64, Int64}}
end

"""
Result of running [`flow_derivatives`](@ref).
"""
struct FlowDerivativeCalculationResult
    "first order derivatives in flow C[n, m] indexed by derivative of the flow on edge `n`
    with respect to a change in utility rate on edge `m`"
    flows_fo_der::Matrix{Float64}
    "estimated second order self synergy change in utility indexed by edge id"
    flows_so_der::Array{Float64}
    "mapping from edge id to edge tuple"
    id2edge::Dict{Int64, Tuple{Int64, Int64}}
end

"""
Calculation of flows, flow derivatives, perturbed utility and estimated first order, second order and synergy change in the perturbed utility with respect to a change of utility rate on all edges of `g` given all trips in `trips`.

It returns a [`CompleteCalculationResult`](@ref).
"""
function flows_and_derivatives(g, trips; tol_flow=1e-4, tol_der=1e-6, starttime=now())
    nbr_of_trips = length(trips)

    channel_length = Threads.nthreads()

    unit_flows_channel = Channel(nbr_of_trips)
    flows_channel = Channel{Vector{Float64}}(channel_length)
    flow_derivatives_fo_channel = Channel{Matrix{Float64}}(channel_length)
    flow_derivatives_so_channel = Channel{Array{Float64}}(channel_length)
    utility_channel = Channel{Float64}(nbr_of_trips)
    utilities_fo_channel = Channel{Vector{Float64}}(channel_length)
    utilities_so_channel = Channel{Matrix{Float64}}(channel_length)
    for _ in 1:channel_length
        put!(flows_channel, zeros(ne(g)))
        put!(flow_derivatives_fo_channel, zeros(ne(g), ne(g)))
        put!(flow_derivatives_so_channel, zeros((ne(g), ne(g), ne(g))))
        put!(utilities_fo_channel, zeros(ne(g)))
        put!(utilities_so_channel, zeros((ne(g), ne(g))))
    end

    log_at_channel = Channel{Float64}(1)
    put!(log_at_channel, 0.1)
    prog_at_channel = Channel{Bool}(nbr_of_trips)

    @info "Starting calculation of flows and derivatives for all trips."
    Threads.@threads :greedy for trip in trips
        trip_id = trip.id

        unit_flow, flow = get_od_flow(g, trip, tol=tol_flow)
        put!(unit_flows_channel, (trip_id, unit_flow))
        flows = take!(flows_channel)
        flows += flow
        put!(flows_channel, flows)

        trip_util = utility(unit_flow, g) * trip.number_of_users
        put!(utility_channel, trip_util)

        rc = oriented_cycle_matrix(g, unit_flow, tol=tol_flow)

        fo_der = edge_derivatives(rc)
        fo_der_padded = pad_derivatives_to_original_size(fo_der, g, rc)
        droptol!(fo_der_padded, tol_der)

        flow_derivatives_fo = take!(flow_derivatives_fo_channel)
        flow_derivatives_fo += fo_der_padded
        put!(flow_derivatives_fo_channel, flow_derivatives_fo)

        for edge_rc in 1:ne(rc.g)
            # get edge id in the complete graph
            edge = rc.new2old[edge_rc]
            
            # calculate second order derivative for reduced graph and pad it to complete graph
            so_der = second_edge_derivatives(rc, fo_der, edge_rc)
            so_der_padded = pad_derivatives_to_original_size(so_der, g, rc)
            droptol!(so_der_padded, tol_der)

            # second order derivatives of flows D[n, m, k] on edge n with respect to utility change on current `edge` m and all edges k.
            flow_derivatives_so = take!(flow_derivatives_so_channel)
            flow_derivatives_so[:, edge, :] += so_der_padded
            put!(flow_derivatives_so_channel, flow_derivatives_so)
        end
        
        utilities_change_fo, utilities_change_so = full_trip_utility_derivative(g, rc, unit_flow, trip; tol_util_change=tol_der)

        utilities_fo = take!(utilities_fo_channel)
        utilities_fo += utilities_change_fo
        put!(utilities_fo_channel, utilities_fo)

        utilities_so = take!(utilities_so_channel)
        utilities_so += utilities_change_so
        put!(utilities_so_channel, utilities_so)

        put!(prog_at_channel, true)
        prog_at = length(prog_at_channel.data) / nbr_of_trips
        log_at = take!(log_at_channel)
        if prog_at > log_at
            put!(log_at_channel, log_at+0.1)
            @info "Calculated flows and derivatives for $(round(Int, prog_at*100))% of all trips in $(canonicalize(round(now()-starttime, Dates.Second(1))))."
            GC.gc()
        else
            put!(log_at_channel, log_at)
        end
    end
    close(unit_flows_channel)
    close(flows_channel)
    close(flow_derivatives_fo_channel)
    close(flow_derivatives_so_channel)
    close(utility_channel)
    close(utilities_fo_channel)
    close(utilities_so_channel)

    close(log_at_channel)
    close(prog_at_channel)

    @info "Combining result batches into a single result."

    unit_flows = zeros(ne(g), nbr_of_trips)
    for (i, unit_flow) in unit_flows_channel
        unit_flows[:, i] = unit_flow
    end
    flows = sum(collect(flows_channel))
    flow_derivatives_fo = sum(collect(flow_derivatives_fo_channel))
    flow_derivatives_so = sum(collect(flow_derivatives_so_channel))
    utility_base = sum(collect(utility_channel))
    utilities_fo = sum(collect(utilities_fo_channel))
    utilities_so = sum(collect(utilities_so_channel))
    utilities_self_syn = utilities_so[diagind(utilities_so)]
    utilities_cross_syn = utilities_so
    utilities_cross_syn[diagind(utilities_cross_syn)] .= 0.0

    @info "Calculation of flows and derivatives for all trips finished after $(canonicalize(round(now()-starttime, Dates.Second(1))))."

    return CompleteCalculationResult(flows, unit_flows,flow_derivatives_fo, flow_derivatives_so, utility_base, utilities_fo, utilities_self_syn, utilities_cross_syn, Dict(v => k for (k, v) in g.edge2id))
end

"""
Calculation of flows, perturbed utility and estimated first order, second order and synergy change in the perturbed utility with respect to a change of utility rate on all edges of `g` given all trips in `trips`.

It returns a [`FlowAndUtilityDerivativeCalculationResult`](@ref).
"""
function flows_and_utility_derivatives(g, trips; tol_flow=1e-4, tol_der=1e-6, starttime=now())
    nbr_of_trips = length(trips)

    channel_length = Threads.nthreads()

    unit_flows_channel = Channel(nbr_of_trips)
    flows_channel = Channel{Vector{Float64}}(channel_length)
    utility_channel = Channel{Float64}(nbr_of_trips)
    utilities_fo_channel = Channel{Vector{Float64}}(channel_length)
    utilities_so_channel = Channel{Matrix{Float64}}(channel_length)
    for _ in 1:channel_length
        put!(flows_channel, zeros(ne(g)))
        put!(utilities_fo_channel, zeros(ne(g)))
        put!(utilities_so_channel, zeros((ne(g), ne(g))))
    end

    log_at_channel = Channel{Float64}(1)
    put!(log_at_channel, 0.1)
    prog_at_channel = Channel{Bool}(nbr_of_trips)

    @info "Starting calculation of flows and utility derivatives for all trips."
    Threads.@threads :greedy for trip in trips
        trip_id = trip.id

        unit_flow, flow = get_od_flow(g, trip, tol=tol_flow)
        put!(unit_flows_channel, (trip_id, unit_flow))
        flows = take!(flows_channel)
        flows += flow
        put!(flows_channel, flows)

        trip_util = utility(unit_flow, g) * trip.number_of_users
        put!(utility_channel, trip_util)

        rc = oriented_cycle_matrix(g, unit_flow, tol=tol_flow)
        
        utilities_change_fo, utilities_change_so = full_trip_utility_derivative(g, rc, unit_flow, trip; tol_util_change=tol_der)

        utilities_fo = take!(utilities_fo_channel)
        utilities_fo += utilities_change_fo
        put!(utilities_fo_channel, utilities_fo)

        utilities_so = take!(utilities_so_channel)
        utilities_so += utilities_change_so
        put!(utilities_so_channel, utilities_so)

        put!(prog_at_channel, true)
        prog_at = length(prog_at_channel.data) / nbr_of_trips
        log_at = take!(log_at_channel)
        if prog_at > log_at
            put!(log_at_channel, log_at+0.1)
            @info "Calculated flows and utility derivatives for $(round(Int, prog_at*100))% of all trips in $(canonicalize(round(now()-starttime, Dates.Second(1))))."
            GC.gc()
        else
            put!(log_at_channel, log_at)
        end
    end
    close(unit_flows_channel)
    close(flows_channel)
    close(utility_channel)
    close(utilities_fo_channel)
    close(utilities_so_channel)

    close(log_at_channel)
    close(prog_at_channel)

    @info "Combining result batches into a single result."

    unit_flows = zeros(ne(g), nbr_of_trips)
    for (i, unit_flow) in unit_flows_channel
        unit_flows[:, i] = unit_flow
    end
    flows = sum(collect(flows_channel))
    utility_base = sum(collect(utility_channel))
    utilities_fo = sum(collect(utilities_fo_channel))
    utilities_so = sum(collect(utilities_so_channel))
    utilities_self_syn = utilities_so[diagind(utilities_so)]
    utilities_cross_syn = utilities_so
    utilities_cross_syn[diagind(utilities_cross_syn)] .= 0.0

    @info "Calculation of flows and utility derivatives for all trips finished after $(canonicalize(round(now()-starttime, Dates.Second(1))))."

    return FlowAndUtilityDerivativeCalculationResult(flows, unit_flows, utility_base, utilities_fo, utilities_self_syn, utilities_cross_syn, Dict(v => k for (k, v) in g.edge2id))
end

"""
Calculation of flows on all edges of `g` and the total utility given all trips in `trips`.

It returns a [`FlowCalculationResult`](@ref).
"""
function flows(g, trips; tol_flow=1e-4, starttime=now())
    nbr_of_trips = length(trips)

    unit_flows_channel = Channel(nbr_of_trips)
    flows_channel = Channel{SparseVector{Float64, Int64}}(nbr_of_trips)
    utility_channel = Channel{Float64}(nbr_of_trips)

    log_at_channel = Channel{Float64}(1)
    put!(log_at_channel, 0.1)
    prog_at_channel = Channel{Bool}(nbr_of_trips)

    @info "Starting calculation of flows for all trips."
    Threads.@threads :greedy for trip in trips
        trip_id = trip.id

        unit_flow, flow = get_od_flow(g, trip, tol=tol_flow)
        put!(unit_flows_channel, (trip_id, unit_flow))
        put!(flows_channel, flow)

        trip_util = utility(unit_flow, g) * trip.number_of_users
        put!(utility_channel, trip_util)

        put!(prog_at_channel, true)
        prog_at = length(prog_at_channel.data) / nbr_of_trips
        log_at = take!(log_at_channel)
        if prog_at > log_at
            put!(log_at_channel, log_at+0.1)
            @info "Calculated flows for $(round(Int, prog_at*100))% of all trips in $(canonicalize(round(now()-starttime, Dates.Second(1))))."
            GC.gc()
        else
            put!(log_at_channel, log_at)
        end
    end
    close(flows_channel)
    close(unit_flows_channel)
    close(utility_channel)

    close(log_at_channel)
    close(prog_at_channel)

    @info "Combining result batches into a single result."

    unit_flows = zeros(ne(g), nbr_of_trips)
    for (i, unit_flow) in unit_flows_channel
        unit_flows[:, i] = unit_flow
    end
    flows = sum(collect(flows_channel))
    utility_base = sum(collect(utility_channel))

    @info "Calculation of flows for all trips finished after $(canonicalize(round(now()-starttime, Dates.Second(1))))."

    return FlowCalculationResult(flows, unit_flows, utility_base, Dict(v => k for (k, v) in g.edge2id))
end

"""
Calculation of estimated first order, second order and synergy change in the perturbed utility with respect to a change of utility rate on all edges of `g` given all trips in `trips`.

It returns a [`DerivativeCalculationResult`](@ref).
"""
function utility_derivatives(g, trips, unit_flows; tol_flow=1e-4, tol_der=1e-6, starttime=now())
    nbr_of_trips = length(trips)

    channel_length = Threads.nthreads()

    utilities_fo_channel = Channel{Vector{Float64}}(channel_length)
    utilities_so_channel = Channel{Matrix{Float64}}(channel_length)
    for _ in 1:channel_length
        put!(utilities_fo_channel, zeros(ne(g)))
        put!(utilities_so_channel, zeros((ne(g), ne(g))))
    end

    log_at_channel = Channel{Float64}(1)
    put!(log_at_channel, 0.1)
    prog_at_channel = Channel{Bool}(nbr_of_trips)

    @info "Starting calculation of utility derivatives for all trips."
    Threads.@threads :greedy for trip in trips
        trip_id = trip.id

        unit_flow = unit_flows[:, trip_id]

        rc = oriented_cycle_matrix(g, unit_flow, tol=tol_flow)
        
        utilities_change_fo, utilities_change_so = full_trip_utility_derivative(g, rc, unit_flow, trip; tol_util_change=tol_der)

        utilities_fo = take!(utilities_fo_channel)
        utilities_fo += utilities_change_fo
        put!(utilities_fo_channel, utilities_fo)

        utilities_so = take!(utilities_so_channel)
        utilities_so += utilities_change_so
        put!(utilities_so_channel, utilities_so)

        put!(prog_at_channel, true)
        prog_at = length(prog_at_channel.data) / nbr_of_trips
        log_at = take!(log_at_channel)
        if prog_at > log_at
            put!(log_at_channel, log_at+0.1)
            @info "Calculated utility derivatives for $(round(Int, prog_at*100))% of all trips in $(canonicalize(round(now()-starttime, Dates.Second(1))))."
            GC.gc()
        else
            put!(log_at_channel, log_at)
        end
    end
    close(utilities_fo_channel)
    close(utilities_so_channel)

    close(log_at_channel)
    close(prog_at_channel)

    @info "Combining result batches into a single result."

    utilities_fo = sum(collect(utilities_fo_channel))
    utilities_so = sum(collect(utilities_so_channel))
    utilities_self_syn = utilities_so[diagind(utilities_so)]
    utilities_cross_syn = utilities_so
    utilities_cross_syn[diagind(utilities_cross_syn)] .= 0.0

    @info "Calculation of utility derivatives for all trips finished after $(canonicalize(round(now()-starttime, Dates.Second(1))))."

    return DerivativeCalculationResult(utilities_fo, utilities_self_syn, utilities_cross_syn, Dict(v => k for (k, v) in g.edge2id))
end

function flows_and_utility_derivatives_series(g, trips; tol_flow=1e-4, tol_der=1e-6, starttime=now())
    nbr_of_trips = length(trips)

    unit_flows = zeros(ne(g), nbr_of_trips)
    flows = zeros(ne(g))
    utility_base = 0.0
    utilities_fo = zeros(ne(g))
    utilities_so = zeros((ne(g), ne(g)))

    cycle_matrices = Vector{Matrix{Float64}}()

    log_at = 0.1
    prog_at = 0.0

    @info "Starting calculation of flows and utility derivatives for all trips."
    for (prog, trip) in enumerate(trips)
        trip_id = trip.id

        unit_flow, flow = get_od_flow(g, trip, tol=tol_flow)
        unit_flows[:, trip_id] = unit_flow

        flows += flow

        utility_base += utility(unit_flow, g) * trip.number_of_users

        rc = oriented_cycle_matrix(g, unit_flow, tol=tol_flow)
        push!(cycle_matrices, pad_cyclebasis_to_original_size(g, rc))
        
        utilities_change_fo, utilities_change_so = full_trip_utility_derivative(g, rc, unit_flow, trip; tol_util_change=tol_der)

        utilities_fo += utilities_change_fo

        utilities_so += utilities_change_so

        prog_at = prog / nbr_of_trips
        if prog_at > log_at
            log_at += 0.1
            @info "Calculated flows and utility derivatives for $(round(Int, prog_at*100))% of all trips in $(canonicalize(round(now()-starttime, Dates.Second(1))))."
        end
    end

    @info "Combining result batches into a single result."

    utilities_self_syn = utilities_so[diagind(utilities_so)]
    utilities_cross_syn = utilities_so
    utilities_cross_syn[diagind(utilities_cross_syn)] .= 0.0

    @info "Calculation of flows and utility derivatives for all trips finished after $(canonicalize(round(now()-starttime, Dates.Second(1))))."

    return FlowAndUtilityDerivativeCalculationResult(flows, unit_flows, utility_base, utilities_fo, utilities_self_syn, utilities_cross_syn, Dict(v => k for (k, v) in g.edge2id)), cycle_matrices
end

function flow_derivatives(g, trips, unit_flows; tol_flow=1e-4, tol_der=1e-6, starttime=now())
    nbr_of_trips = length(trips)

    channel_length = Threads.nthreads()

    flow_derivatives_fo_channel = Channel{Matrix{Float64}}(channel_length)
    flow_derivatives_so_channel = Channel{Array{Float64}}(channel_length)
    for _ in 1:channel_length
        put!(flow_derivatives_fo_channel, zeros(ne(g), ne(g)))
        put!(flow_derivatives_so_channel, zeros((ne(g), ne(g), ne(g))))
    end

    log_at_channel = Channel{Float64}(1)
    put!(log_at_channel, 0.1)
    prog_at_channel = Channel{Bool}(nbr_of_trips)

    @info "Starting calculation of flows and flow derivatives for all trips."
    Threads.@threads :greedy for (prog, trip) in enumerate(trips)
        trip_id = trip.id

        unit_flow = unit_flows[:, trip_id]

        rc = oriented_cycle_matrix(g, unit_flow, tol=tol_flow)
        
        fo_der = edge_derivatives(rc)
        fo_der_padded = pad_derivatives_to_original_size(fo_der, g, rc)
        droptol!(fo_der_padded, tol_der)

        flow_derivatives_fo = take!(flow_derivatives_fo_channel)
        flow_derivatives_fo += fo_der_padded
        put!(flow_derivatives_fo_channel, flow_derivatives_fo)

        for edge_rc in 1:ne(rc.g)
            # get edge id in the complete graph
            edge = rc.new2old[edge_rc]
            
            # calculate second order derivative for reduced graph and pad it to complete graph
            so_der = second_edge_derivatives(rc, fo_der, edge_rc)
            so_der_padded = pad_derivatives_to_original_size(so_der, g, rc)
            droptol!(so_der_padded, tol_der)

            # second order derivatives of flows D[n, m, k] on edge n with respect to utility change on current `edge` m and all edges k.
            flow_derivatives_so = take!(flow_derivatives_so_channel)
            flow_derivatives_so[:, edge, :] += so_der_padded
            put!(flow_derivatives_so_channel, flow_derivatives_so)
        end

        put!(prog_at_channel, true)
        prog_at = length(prog_at_channel.data) / nbr_of_trips
        log_at = take!(log_at_channel)
        if prog_at > log_at
            put!(log_at_channel, log_at+0.1)
            @info "Calculated flows and flow derivatives for $(round(Int, prog_at*100))% of all trips in $(canonicalize(round(now()-starttime, Dates.Second(1))))."
            GC.gc()
        else
            put!(log_at_channel, log_at)
        end
    end

    close(flow_derivatives_fo_channel)
    close(flow_derivatives_so_channel)

    close(log_at_channel)
    close(prog_at_channel)

    @info "Combining result batches into a single result."

    flow_derivatives_fo = sum(collect(flow_derivatives_fo_channel))
    flow_derivatives_so = sum(collect(flow_derivatives_so_channel))

    @info "Calculation of flows and flow derivatives for all trips finished after $(canonicalize(round(now()-starttime, Dates.Second(1))))."

    return FlowDerivativeCalculationResult(flow_derivatives_fo, flow_derivatives_so, Dict(v => k for (k, v) in g.edge2id))
end

function pad_cyclebasis_to_original_size(original_fg, reduced_cycles::ReducedCycles)
    num_edges_original = size(original_fg.incidence_matrix, 2)
    num_cycles = size(reduced_cycles.B, 2)
    I = Int[]
    J = Int[]
    V = Int[]

    new2old = reduced_cycles.new2old
    for (id_new, id_old) in enumerate(new2old)
        for cycle_id in 1:num_cycles
            push!(I, id_old)
            push!(J, cycle_id)
            push!(V, reduced_cycles.B[id_new, cycle_id])
        end
    end
    
    return sparse(I, J, V, num_edges_original, num_cycles)
end
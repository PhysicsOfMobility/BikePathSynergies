"""
Converts a `BikePathNet.AbstractGraph` `g` into the corresponding `FlowGraph`.
the `edge2id` field maps the tuple of edges in `g` to the corresponding columns
of the incidence matrix. All utility rates will be initialised with at a constant
value of `-1.0`. Use [`set_utility_rates!`](@ref) to set the utility rates for a given
`BikePathNet.AbstractGraph` and cyclist.
"""
function bpn2flow(g)
    fg = FlowGraph([], [], [], spzeros(Int, length(BikePathNet.nodes(g)), length(BikePathNet.edges(g))), Dict())
    for (i, (k, e)) in enumerate(BikePathNet.edges(g))
        push!(fg.lengths, e.length)
        push!(fg.utility_rates, -1.0)
        push!(fg.utility_rates_change, 0.0)

        fg.incidence_matrix[k[1], i] = -1
        fg.incidence_matrix[k[2], i] = 1

        fg.edge2id[k] = i
    end
    return fg
end

"""
Sets the correct utility rates of the edges in `fg`, based on the state of `g` and
the cyclists preferences in `cyclist`.
"""
function set_utility_rates!(fg, g, cyclist)
    for (k, i) in fg.edge2id
        e = g.edges[k]
        time_ps = BikePathNet.time_penalties(e, g.nodes[k[2]], cyclist)
        speed_p = BikePathNet.speed_penalty(e, cyclist)
        util = BikePathNet.felt_edge_length(e, speed_p, sum(Tuple(time_ps)), cyclist)
        fg.utility_rates[i] = -util / e.length
    end
    fg
end

"""
Sets the correct utility rates of the edges in `fg`, based only on the state of `g`.
"""
function set_utility_rates!(fg, g, base_utility, st_utility_rates, bp_modifiers, bp_utility_change, slope_utility_rate)
    for (k, i) in fg.edge2id
        u_rate, u_rate_change = utility_rate(g.edges[k], base_utility, st_utility_rates, bp_modifiers, bp_utility_change, slope_utility_rate)
        fg.utility_rates[i] = u_rate
        fg.utility_rates_change[i] = u_rate_change
    end
    fg
end

"""
Creates experiment file that includes all relevant data file paths and cyclists with their utility rates.
"""
function create_experiment_file(save, city, graph_file::Vector{String}, trips_file::Vector{String}, output_file::Vector{String}, log_file::Vector{String}, mode::String, base_utility_rate::Float64, st_utility_rates::Dict{Symbol,Float64}, bp_modifiers::Dict{Symbol,Float64}, bp_utility_change::Dict{Symbol,Float64}, slope_utility_rate::Dict{Symbol,Float64})
    if mode == "opt"
        buildup = false
        exinf = true
        bike_highways = true
    elseif mode == "now"
        buildup = true
        exinf = true
        bike_highways = false
    else
        buildup = true
        exinf = false
        bike_highways = false
    end

    algo_config = BikePathNet.AlgorithmConfig(
        buildup=buildup,
        use_existing_infrastructure=exinf,
        use_blocked_streets=false,
        add_blocked_streets=[(-1, -1)],
        use_bike_highways=bike_highways,
        save_edge_loads=false,
        undirected=false,
        minmode=BikePathNet.PureCyclists(),
        beta=0.0,
    )

    cyclists = [BikePathNet.Cyclist(
        id=1,
        speed=base_utility_rate,
        car_penalty=st_utility_rates,
        slope_penalty=Dict(get(slope_utility_rate, :slope, 0.0) => get(slope_utility_rate, :rate, 0.0)),
        intersection_penalty=bp_utility_change,
        edge_time_penalty=bp_modifiers,
        turn_penalty=Dict(:large => 0, :medium => 0, :small => 0),
        bikepath_end_penalty=Dict(:primary => Dict(1 => 0), :secondary => Dict(1 => 0), :tertiary => Dict(1 => 0), :residential => Dict(1 => 0), :bike_path => Dict(1 => 0)),
        value_hb=1.0
        )]
    
    experiment = BikePathNet.Experiment(
        save=save,
        city_name=city,
        algorithm_config=algo_config,
        cyclists=cyclists,
        trip_type=BikePathNet.Trip,
        graph_type=BikePathNet.Graph,
        graph_file=graph_file,
        trips_file=trips_file,
        output_file=output_file,
        log_file=log_file,
    )

    return experiment
end
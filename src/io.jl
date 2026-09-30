"""
Loads and sets up graph and trips from the location in the given BikePathNet experiment file `file`.
Transforms this data into format used by the BikePathSynergies package.

Returns flow graph and vector of trips.
"""
function load_and_transform_bpn_data(file)
    experiment_config = BikePathNet.load_experiment(file)

    if !isnothing(BikePathNet.log_file(experiment_config))
        mkpath(dirname(BikePathNet.log_file(experiment_config)))
        setup_logger(BikePathNet.log_file(experiment_config), experiment_config.save)
    else
        setup_logger(experiment_config.save)
    end

    setup_logger(BikePathNet.log_file(experiment_config), experiment_config.save)

    g_bpn = BikePathNet.load_graph(experiment_config)
    if experiment_config.algorithm_config.use_bike_highways
        for ((origin, destination), edge) in g_bpn.edges
            edge.street_type = :superhighway
        end
    end

    cyclist = experiment_config.cyclists[1]
    base_utility_rate = cyclist.speed
    st_utility_rates = cyclist.car_penalty
    bp_modifiers = cyclist.edge_time_penalty
    bp_utility_change = cyclist.intersection_penalty
    slope_utility_rate = (slope=collect(keys(cyclist.slope_penalty))[1], rate=get(cyclist.slope_penalty, collect(keys(cyclist.slope_penalty))[1], 0.0))

    fg = bpn2flow(g_bpn)
    fg = set_utility_rates!(fg, g_bpn, base_utility_rate, st_utility_rates, bp_modifiers, bp_utility_change, slope_utility_rate)
    @info "Loaded graph with $(nv(fg)) nodes and $(ne(fg)) edges."

    trips = BikePathNet.load_trips(experiment_config)
    trips = vcat([trip_v for (_, trip_v) in trips]...)
    @info "Loaded $(length(trips)) unique trips between $(length(unique([station for trip in trips for station in [trip.origin, trip.destination]]))) stations."

    return fg, trips, g_bpn
end

"""
Loads the unit flow matrix in file `file` turns it into a sparse matrix by default.

Returns a (sparse) matrix.
"""
function load_unit_flows(file; sparse_matrix=true)
    data = CSV.read(file, CSV.Tables.matrix; header=false, types=Float64, buffer_in_memory=true)
    if sparse_matrix
        unit_flows = sparse(data)
        dropzeros!(unit_flows)
    else
        unit_flows = data
    end
    return unit_flows
end

"""
Saves the data in `result` to the given folder `folder`.
"""
function save_result(result::CompleteCalculationResult, experiment, mode)
    @info "Saving results ..."

    folder = output_folder(experiment)
    save_name = experiment.save

    mkpath(folder)

    util_so_cross_syn_edge = sum(result.utility_so_cross_syn_estimation, dims=2)

    open(joinpath(folder, "$(save_name)_edge_mapping_$(mode).json"), "w") do f
        JSON.print(f, result.id2edge)
    end

    open(joinpath(folder, "$(save_name)_flows_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.flows[k] for (k, v) in result.id2edge if result.flows[k] > 0.0))
    end
    CSV.write(joinpath(folder, "$(save_name)_unit_flows_$(mode).csv.gz"), DataFrame(result.unit_flows, :auto), header=false, compress=true)
    CSV.write(joinpath(folder, "$(save_name)_flow_deriv_fo_$(mode).csv.gz"), DataFrame(result.flows_fo_der, :auto), header=false, compress=true)
    inds_so = findall(abs.(result.flows_so_der) .> 0)
    open(joinpath(folder, "$(save_name)_flow_deriv_so_$(mode).json"), "w") do f
        JSON.print(f, Dict(Tuple(idx) => result.flows_so_der[idx] for idx in inds_so))
    end

    open(joinpath(folder, "$(save_name)_utility_$(mode).json"), "w") do f
        JSON.print(f, Dict("utility" => result.utility, "utility_gain_fo" => sum(result.utility_fo_estimation), "utility_gain_so_self_syn" => sum(result.utility_so_self_syn_estimation), "utility_gain_so_cross_syn" => sum(util_so_cross_syn_edge)))
    end
    open(joinpath(folder, "$(save_name)_util_change_fo_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.utility_fo_estimation[k] for (k, v) in result.id2edge if abs(result.utility_fo_estimation[k]) > 0.0))
    end
    open(joinpath(folder, "$(save_name)_util_change_so_self_syn_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.utility_so_self_syn_estimation[k] for (k, v) in result.id2edge if abs(result.utility_so_self_syn_estimation[k]) > 0.0))
    end
    CSV.write(joinpath(folder, "$(save_name)_util_change_so_cross_syn_$(mode).csv.gz"), DataFrame(result.utility_so_cross_syn_estimation, :auto), header=false, compress=true)
    open(joinpath(folder, "$(save_name)_util_change_so_cross_syn_edge_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => util_so_cross_syn_edge[k] for (k, v) in result.id2edge if abs(util_so_cross_syn_edge[k]) > 0.0))
    end
    @info "Results saved to '$(folder)'."
end

function save_result(result::FlowAndUtilityDerivativeCalculationResult, experiment, mode)
    @info "Saving results ..."

    folder = output_folder(experiment)
    save_name = experiment.save

    mkpath(folder)

    util_so_cross_syn_edge = sum(result.utility_so_cross_syn_estimation, dims=2)

    open(joinpath(folder, "$(save_name)_edge_mapping_$(mode).json"), "w") do f
        JSON.print(f, result.id2edge)
    end

    open(joinpath(folder, "$(save_name)_flows_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.flows[k] for (k, v) in result.id2edge if result.flows[k] > 0.0))
    end
    CSV.write(joinpath(folder, "$(save_name)_unit_flows_$(mode).csv.gz"), DataFrame(result.unit_flows, :auto), header=false, compress=true)
    
    open(joinpath(folder, "$(save_name)_utility_$(mode).json"), "w") do f
        JSON.print(f, Dict("utility" => result.utility, "utility_gain_fo" => sum(result.utility_fo_estimation), "utility_gain_so_self_syn" => sum(result.utility_so_self_syn_estimation), "utility_gain_so_cross_syn" => sum(util_so_cross_syn_edge)))
    end
    open(joinpath(folder, "$(save_name)_util_change_fo_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.utility_fo_estimation[k] for (k, v) in result.id2edge if abs(result.utility_fo_estimation[k]) > 0.0))
    end
    open(joinpath(folder, "$(save_name)_util_change_so_self_syn_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.utility_so_self_syn_estimation[k] for (k, v) in result.id2edge if abs(result.utility_so_self_syn_estimation[k]) > 0.0))
    end
    CSV.write(joinpath(folder, "$(save_name)_util_change_so_cross_syn_$(mode).csv.gz"), DataFrame(result.utility_so_cross_syn_estimation, :auto), header=false, compress=true)
    open(joinpath(folder, "$(save_name)_util_change_so_cross_syn_edge_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => util_so_cross_syn_edge[k] for (k, v) in result.id2edge if abs(util_so_cross_syn_edge[k]) > 0.0))
    end
    @info "Results saved to '$(folder)'."
end

function save_result(result::FlowCalculationResult, experiment, mode)
    @info "Saving results ..."

    folder = output_folder(experiment)
    save_name = experiment.save

    mkpath(folder)

    open(joinpath(folder, "$(save_name)_edge_mapping_flow_$(mode).json"), "w") do f
        JSON.print(f, result.id2edge)
    end
    open(joinpath(folder, "$(save_name)_flows_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.flows[k] for (k, v) in result.id2edge if result.flows[k] > 0.0))
    end
    CSV.write(joinpath(folder, "$(save_name)_unit_flows_$(mode).csv.gz"), DataFrame(result.unit_flows, :auto), header=false, compress=true)
    open(joinpath(folder, "$(save_name)_utility_$(mode).json"), "w") do f
        JSON.print(f, Dict("utility" => result.utility))
    end
    @info "Results saved to '$(folder)'."
end

function save_result(result::UtilityDerivativeCalculationResult, experiment, mode)
    @info "Saving results ..."

    folder = output_folder(experiment)
    save_name = experiment.save

    mkpath(folder)

    util_so_cross_syn_edge = sum(result.utility_so_cross_syn_estimation, dims=2)

    open(joinpath(folder, "$(save_name)_edge_mapping_utility_deriv_$(mode).json"), "w") do f
        JSON.print(f, result.id2edge)
    end
    open(joinpath(folder, "$(save_name)_util_change_fo_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.utility_fo_estimation[k] for (k, v) in result.id2edge if abs(result.utility_fo_estimation[k]) > 0.0))
    end
    open(joinpath(folder, "$(save_name)_util_change_so_self_syn_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => result.utility_so_self_syn_estimation[k] for (k, v) in result.id2edge if abs(result.utility_so_self_syn_estimation[k]) > 0.0))
    end
    CSV.write(joinpath(folder, "$(save_name)_util_change_so_cross_syn_$(mode).csv.gz"), DataFrame(result.utility_so_cross_syn_estimation, :auto), header=false, compress=true)
    open(joinpath(folder, "$(save_name)_util_change_so_cross_syn_edge_$(mode).json"), "w") do f
        JSON.print(f, Dict(v => util_so_cross_syn_edge[k] for (k, v) in result.id2edge if abs(util_so_cross_syn_edge[k]) > 0.0))
    end
    @info "Results saved to '$(folder)'."
end

function save_result(result::FlowDerivativeCalculationResult, experiment, mode)
    @info "Saving results ..."

    folder = output_folder(experiment)
    save_name = experiment.save

    mkpath(folder)

    open(joinpath(folder, "$(save_name)_edge_mapping_flow_deriv_$(mode).json"), "w") do f
        JSON.print(f, result.id2edge)
    end
    CSV.write(joinpath(folder, "$(save_name)_flow_deriv_fo_$(mode).csv.gz"), DataFrame(result.flows_fo_der, :auto), header=false, compress=true)
    inds_so = findall(abs.(result.flows_so_der) .> 0)
    open(joinpath(folder, "$(save_name)_flow_deriv_so_$(mode).json"), "w") do f
        JSON.print(f, Dict(Tuple(idx) => result.flows_so_der[idx] for idx in inds_so))
    end
    @info "Results saved to '$(folder)'."
end

output_folder(experiment::BikePathNet.Experiment) = datadir(experiment.output_file[1:end-1]...)
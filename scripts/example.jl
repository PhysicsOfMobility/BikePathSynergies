using DrWatson
@quickactivate :BikePathSynergies
using BikePathNet
using Dates
using Setfield
using LinearAlgebra
BLAS.set_num_threads(1)
using JSON

city = "Example"
load_name = "example"
save_name = "example"

modes = ["base", "now"]

indir = datadir("input", load_name)

cut_off_flow = 1e-4
cut_off_der = 1e-6

for mode in modes
    GC.gc()

    base_utility_rate = -2.0
    st_utility_rate = Dict(:primary=>-0.05, :secondary=>-0.005, :tertiary=>-0.005, :residential=>0.0, :bike_path=>0.089, :superhighway=>0.146)
    bp_modifiers = Dict(:primary=>0.154, :secondary=>0.101, :tertiary=>0.101, :residential=>0.065, :bike_path=>0.0, :superhighway=>0.0)
    bp_utility_change = 0.0
    bp_utility_changes = Dict(:primary=>0.154+bp_utility_change, :secondary=>0.101+bp_utility_change, :tertiary=>0.101+bp_utility_change, :residential=>0.065+bp_utility_change, :bike_path=>0.0+bp_utility_change, :superhighway=>0.0)
    slope_utility_rate = Dict(:slope=>0.0, :rate=>0.0)
    
    experiment_file = joinpath(indir, "$(save_name)_algorithm_params_$(mode).json")
    experiment = create_experiment_file(
        save_name, 
        city,
        ["input", load_name, "$(load_name).graphml"],
        ["input", load_name, "$(load_name)_demand.json"],
        ["output", save_name, mode],
        ["logs", "$(save_name)_$(mode).log"],
        mode,
        base_utility_rate,
        st_utility_rate,
        bp_modifiers,
        bp_utility_changes,
        slope_utility_rate
        )
    BikePathNet.save_experiment(experiment_file, experiment)

    fg, trips, g = load_and_transform_bpn_data(experiment_file)

    start_time = now()
    @info "Flow and derivative calculation started using $(Threads.nthreads()) threads for mode $mode."

    result = flows_and_derivatives(fg, trips; tol_flow=cut_off_flow, tol_der=cut_off_der, starttime=start_time)
    result, cycle_matrices = flows_and_derivatives_series(fg, trips; tol_flow=cut_off_flow, tol_der=cut_off_der, starttime=start_time)
    save_result(result, experiment, mode)

    @info "Flow and derivative calculation finisehd after $(canonicalize(round(now()-start_time, Dates.Second(1)))) for mode $mode."
end

delta_u_range = 2.2:0.05:1.95

for (idx, du) in enumerate(delta_u_range)
    save_name_idx = "$(load_name)_$(idx)"

    for mode_idx in modes
        GC.gc()

        base_utility_rate = -2.0
        st_utility_rate = Dict(:primary=>-0.05, :secondary=>-0.005, :tertiary=>-0.005, :residential=>0.0, :bike_path=>0.089, :superhighway=>0.146)
        bp_modifiers = Dict(:primary=>0.154, :secondary=>du, :tertiary=>0.101, :residential=>0.065, :bike_path=>0.0, :superhighway=>0.0)
        bp_utility_change = 0.0
        bp_utility_changes = Dict(:primary=>0.154+bp_utility_change, :secondary=>du, :tertiary=>0.101+bp_utility_change, :residential=>0.065+bp_utility_change, :bike_path=>0.0+bp_utility_change, :superhighway=>0.0)
        slope_utility_rate = Dict(:slope=>0.0, :rate=>0.0)
        
        experiment_file_idx = joinpath(indir, "$(save_name_idx)_algorithm_params_$(mode_idx).json")
        experiment_idx = create_experiment_file(
            save_name_idx, 
            city,
            ["input", load_name, "$(load_name).graphml"],
            ["input", load_name, "$(load_name)_demand.json"],
            ["output", save_name_idx, mode_idx],
            ["logs", "$(save_name_idx)_$(mode_idx).log"],
            mode_idx,
            base_utility_rate,
            st_utility_rate,
            bp_modifiers,
            bp_utility_changes,
            slope_utility_rate
            )
        BikePathNet.save_experiment(experiment_file_idx, experiment_idx)

        fg_idx, trips_idx, _ = load_and_transform_bpn_data(experiment_file_idx)

        start_time = now()
        @info "Flow and derivative calculation started using $(Threads.nthreads()) threads for mode $mode_idx."

        result_idx = flows_and_derivatives(fg_idx, trips_idx; tol_flow=cut_off_flow, tol_der=cut_off_der, starttime=start_time)
        save_result(result_idx, experiment_idx, mode_idx)

        @info "Flow and derivative calculation finisehd after $(canonicalize(round(now()-start_time, Dates.Second(1)))) for mode $mode_idx."
    end
end
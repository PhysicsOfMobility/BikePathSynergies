using DrWatson
@quickactivate :BikePathSynergies
using Dates
using Graphs
using Setfield
using LinearAlgebra
BLAS.set_num_threads(1)

load_name = "ny"
save_name = "ny"

mode = "base" # "base" "now" "opt"

indir = datadir("input", load_name)

cut_off_flow = 1e-4
cut_off_der = 1e-6

base_utility_rate = -0.456
st_utility_rate = Dict(:primary=>-0.05, :secondary=>-0.005, :tertiary=>-0.005, :residential=>0.0, :bike_path=>0.089)
bp_modifiers = Dict(:primary=>0.154, :secondary=>0.101, :tertiary=>0.101, :residential=>0.065, :bike_path=>0.0)

bp_utility_changes = Dict(
    :primary=>1.0,
    :secondary=>1.0,
    :tertiary=>1.0,
    :residential=>1.0,
    :bike_path=>1.0,
    :superhighway=>1.0,
    )
slope_utility_rate = Dict(:slope=>0.0, :rate=>0.0)

experiment_file = joinpath(indir, "$(save_name)_algorithm_params_$(mode).json")
experiment = Experiment(
    save_name,
    ["input", load_name, "$(load_name).graphml"],
    ["input", load_name, "$(load_name)_demand.json"],
    ["output", save_name, mode],
    ["logs", "$(save_name)_$(mode).log"],
    cut_off_flow,
    cut_off_der,
    mode,
    base_utility_rate,
    st_utility_rate,
    bp_modifiers,
    slope_utility_rate,
    bp_utility_changes,
    )
save_experiment(experiment_file, experiment)

fg, trips, g = load_and_transform_bpn_data(experiment_file)

start_time = now()
@info "Flow and derivative calculation started using $(Threads.nthreads()) threads for mode $mode."
result = flows_and_utility_derivatives(fg, trips; tol_flow=cut_off_flow, tol_der=cut_off_der, starttime=start_time)
save_result(result, experiment, mode)
@info "Flow and derivative calculation finisehd after $(canonicalize(round(now()-start_time, Dates.Second(1)))) for mode $mode."
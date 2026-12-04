"""
Full description of an experiment.
"""
@kwdef struct Experiment
    "name of experiment for logging"
    save::String
    "path to the graph file, relative to `datadir(...)`."
    graph_file::Vector{String}
    "path to the trips file, relative to `datadir(...)`."
    trips_file::Vector{String}
    "path to the output file, relative to `datadir(...)`."
    output_file::Vector{String}
    "path to the log file, relative to `datadir(...)`. Empty vector if no log file is used."
    log_file::Vector{String}
    "cut off value for the flow calculation, all flows below the value will be dropped."
    cut_off_flow::Float64
    "cut off value for the derivative calculation, all derivatives below the value will be dropped."
    cut_off_der::Float64
    "`base` if no edges should have bike paths, `now` only edges with existing infrastructure, 
    `opt` all edges should have bike paths."
    mode::String
    "base utility rate for all edges"
    base_utility_rate::Float64
    "ulitilty modifiers depending on the underlying street type"
    utility_modifiers_street_type::Dict{Symbol,Float64}
    "ulitilty modifiers if the street has a bike path."
    utility_modifiers_bike_path::Dict{Symbol,Float64}
    "ulitilty modifiers depending on the slope of the street"
    utility_modifiers_slope::Dict{Symbol,Float64}
    "potential utility improvement if a bike path is built along the edge"
    bike_path_utility_changes::Dict{Symbol,Float64}
end

function Base.show(io::IO, ::MIME"text/plain", experiment::T) where {T<:Experiment}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(experiment, field))
    end
end

#### saving and loading ####
"""
Write an [`Experiment`](@ref) to the `json` file at `file`.
"""
function save_experiment(file, experiment::Experiment)
    mkpath(dirname(file))
    open(file, "w") do io
        print(io, to_pretty_json(experiment))
    end
end

"""
Load the `json` file at `file` into an [`Experiment`](@ref).
"""
function load_experiment(file)
    data = JSON.parsefile(file)
    return Serde.deser(Experiment, data)
end


"Get the location of the graph file from an [`Experiment`](@ref)."
graph_file(experiment) = datadir(experiment.graph_file...)
"Get the location of the trips file from an [`Experiment`](@ref)."
trips_file(experiment) = datadir(experiment.trips_file...)
"Get the location of the output file from an [`Experiment`](@ref)."
output_file(experiment) = datadir(experiment.output_file...)
"Get the location of the log file from an [`Experiment`](@ref). Returns `nothing` if no log file is used."
log_file(experiment) = length(experiment.log_file) > 0 ? datadir(experiment.log_file...) : nothing

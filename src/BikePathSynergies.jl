module BikePathSynergies

using DocStringExtensions
include("docstrings.jl")

using DrWatson
using Graphs, SimpleWeightedGraphs
using SparseArrays
using JuMP
using Ipopt
using BikePathNet
using IterTools
using LinearAlgebra
using LoggingExtras
using Dates
using CSV
using JSON
using DataFrames

include("logging.jl")
export setup_logger

include("types.jl")
export FlowGraph, UndirectedFlowGraph

include("perturbed_utilities.jl")
export utility, flow_conservation, utility_rate

include("toy_graph.jl")
export toy_graph, toy_graph_var1, toy_graph_var2, grid_flow_graph, braess_flow_graph, to_flowgraph
export malte_ex1, malte_ex2, malte_ex3, malte_ex4
export two_loop_graph, three_edge_graph, synergy_graph

include("solver.jl")
export setup_problem, solve_problem!, get_od_flow

include("bpn_integration.jl")
export bpn2flow, set_utility_rates!, create_experiment_file

include("derivatives.jl")
export oriented_cycle_matrix, edge_derivatives, second_edge_derivatives, pad_derivatives_to_original_size
export total_cost_fo_derivative, total_utility_fo_derivative, total_cost_so_derivative, total_utility_so_derivative, full_trip_utility_derivative

include("combined_calculations.jl")
export CalculationResult
export flows, flow_derivatives, utility_derivatives, flows_and_utility_derivatives, flows_and_derivatives

include("io.jl")
export load_and_transform_bpn_data, load_unit_flows, save_result

end

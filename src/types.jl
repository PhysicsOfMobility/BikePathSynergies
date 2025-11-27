# MARK: Flow Graph
"""
Data type representing a directed graph for which we want to solve the PURC.
"""
mutable struct FlowGraph <: AbstractGraph{Int}
    "Lengths of the streets"
    lengths::Vector{Float64}
    "Rates (utility per length) of utility on each edge (should be non-positive)"
    utility_rates::Vector{Float64}
    "Change in rates (utility per length) of utility on each edge"
    utility_rates_change::Vector{Float64}
    "Incidence matrix `A` with `nodes` rows and `edges` columns. If the directed edge `i`
    connects nodes `n` and `m` we have `A[n, i] == -1` and `A[m, i] == 1`, and all other nodes `A[k,i] == 0`"
    incidence_matrix::SparseMatrixCSC{Int,Int}
    "Maps edges given as tuples `(origin, destination)` to their column in the `incidence_matrix`
    (used when converting a `BikePathNet` graph to a `FlowGraph`)"
    edge2id::Dict{Tuple{Int,Int},Int}
end

FlowGraph(lengths, utility_rates, utility_rates_change, incidence_matrix) = FlowGraph(lengths, utility_rates, utility_rates_change, incidence_matrix, Dict())
FlowGraph(lengths, utility_rates, incidence_matrix) = FlowGraph(lengths, utility_rates, [], incidence_matrix, Dict())

Graphs.nv(g::FlowGraph) = size(g.incidence_matrix, 1)
Graphs.ne(g::FlowGraph) = size(g.incidence_matrix, 2)

Graphs.is_directed(::Type{<:FlowGraph}) = true
Graphs.is_directed(g::FlowGraph) = true

function Graphs.has_edge(g::FlowGraph, src, dst)
    for c in eachcol(g.incidence_matrix)
        if c[src] == -1 && c[dst] == 1
            return true
        end
    end
    return false
end

function Graphs.inneighbors(g::FlowGraph, v)
    inbound_edges = findall(g.incidence_matrix[v, :] .== 1)
    neighs = Int64[]
    for e in inbound_edges
        src = findfirst(g.incidence_matrix[:, e] .== -1)
        if !(src in neighs)
            push!(neighs, src)
        end
    end
    return neighs
end

function Graphs.outneighbors(g::FlowGraph, v)
    outbound_edges = findall(g.incidence_matrix[v, :] .== -1)
    neighs = Int64[]
    for e in outbound_edges
        dst = findfirst(g.incidence_matrix[:, e] .== 1)
        if !(dst in neighs)
            push!(neighs, dst)
        end
    end
    return neighs
end

function Graphs.edges(g::FlowGraph)
    edges = Graphs.Edge[]
    for c in eachcol(g.incidence_matrix)
        src = findfirst(c .== -1)
        dst = findfirst(c .== 1)
        push!(edges, Graphs.Edge(src, dst))
    end
    return edges
end

Graphs.vertices(g::FlowGraph) = 1:nv(g)

# MARK: Undirected Flow Graph
"""
Undirected version of a directed [`FlowGraph`](@ref).
"""
struct UndirectedFlowGraph <: AbstractGraph{Int}
    "Wrapped directed `FlowGraph`"
    g::FlowGraph
end

Graphs.nv(g::UndirectedFlowGraph) = nv(g.g)
Graphs.ne(g::UndirectedFlowGraph) = length(edges(g))
Graphs.is_directed(::Type{<:UndirectedFlowGraph}) = false
Graphs.is_directed(g::UndirectedFlowGraph) = false
Graphs.has_edge(g::UndirectedFlowGraph, src, dst) = has_edge(g.g, e.src, e.dst) || has_edge(g.g, e.dst, e.src)

Graphs.inneighbors(g::UndirectedFlowGraph, v) = union(inneighbors(g.g, v), outneighbors(g.g, v))
Graphs.outneighbors(g::UndirectedFlowGraph, v) = union(inneighbors(g.g, v), outneighbors(g.g, v))

function Graphs.edges(g::UndirectedFlowGraph)
    es = edges(g.g)
    for i in eachindex(es)
        e = es[i]
        if !(reverse(e) in es)
            push!(es, reverse(e))
        end
    end
    return filter(e -> e.src < e.dst, es)
end

Graphs.vertices(g::UndirectedFlowGraph) = vertices(g.g)

"""
Simplified data structres based on the BikePathNet project.
https://github.com/PhysicsOfMobility/BikePathNet
"""

### Simplified BPN Graph ###

"""
Node of a [`Graph`](@ref) which represents an intersection in the street network.
"""
struct Node
    "unique id of the node"
    id::Int
end

"""
Edge of a [`Graph`](@ref) which represents a directed street in the street network.
"""
@kwdef mutable struct Edge
    "source id of the street"
    source::Int
    "destination id of the street"
    destination::Int
    "physical length of the street in meters"
    length::Float64
    "type of the street (e.g. `:residential`, `:primary`)"
    street_type::Symbol
    "slope of the street in percent (rise over run)"
    slope::Float64
    "`true` if there exists a bike path along this edge, `false` otherwise"
    bike_path::Bool
    "`true` if there is existing bike infrastructure on this edge, `false` otherwise"
    ex_inf::Bool
    "cost of build a bike path along this edge"
    cost::Float64
end

function Base.show(io::IO, ::MIME"text/plain", thing::T) where {T<:Union{Node,Edge}}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(thing, field))
    end
end

"""
Graph representing a simple street network.
"""
struct Graph
    "intersections of network"
    nodes::Dict{Int,Node}
    "outbound (directed) adjacency between nodes"
    adjacency_lists::Dict{Int,Set{Int}}
    "streets (edges) between the intersections (nodes)"
    edges::Dict{Tuple{Int,Int},Edge}
end

"Empty constructor for a [`Graph`](@ref)."
Graph() = Graph(Dict(), Dict(), Dict())

#### Graph loading #####
"""
Loads the `graphml` file at `path` into a graph.
"""
function load_graph(path)
    g = open(path, "r") do io
        reader = EzXML.StreamReader(io)
        keys = Dict{String,Dict{String,String}}()
        for typ in reader
            if typ == EzXML.READER_ELEMENT
                elname = EzXML.nodename(reader)
                # extract all relevant keys
                if elname == "key"
                    attrs = EzXML.nodeattributes(reader)
                    keys[attrs["id"]] = attrs
                elseif elname == "graph"
                    # parse the first graph we come across
                    parsed_graph = parse_graph!(reader, keys)
                    close(reader)
                    return parsed_graph
                end
            end
        end
    end
    return g
end

"""
Parses the `reader` into a graph of type `graphtype`.
`keys::Dict{String,Dict{String,String}}` map the `key` attributes of the nodes
and edges to the attributes of the `key` nodes.

Assumes current node of the `reader` to be the `graph` node, advances the reader.
"""
function parse_graph!(reader, keys)
    g = Graph()

    graph_data = Dict{String,String}()

    nodes = []
    edges = []

    current_depth = EzXML.nodedepth(reader)
    for typ in reader
        if typ == EzXML.READER_ELEMENT
            elname = EzXML.nodename(reader)
            if elname == "node"
                node_data = parse_node!(reader, keys)
                unsafe_add_node!(g, node_data)
                push!(nodes, node_data)
            elseif elname == "edge"
                edge_data = parse_edge!(reader, keys)
                unsafe_add_edge!(g, edge_data)
                push!(edges, edge_data)
            elseif elname == "data"
                data_key = reader["key"]
                keyname = keys[data_key]["attr.name"]
                graph_data[keyname] = EzXML.nodecontent(reader)
            else
                @warn "There is an unexpected $(elname) in your Graph."
            end
        end
        if current_depth >= EzXML.nodedepth(reader)
            break
        end
    end

    return g
end

"""
parsers the `reader` into a [`Node`](@ref) and some spatial information.
Assumes current node of the `reader` to be the `node` node.
"""
function parse_node!(reader, keys)
    id = parse(Int, reader["id"])

    node = Node(id)

    return node
end

"""
parsers the `reader` into an [`Edge`](@ref) and some spatial information.
Assumes current node of the `reader` to be the `edge` node.
"""
function parse_edge!(reader, keys)
    source = parse(Int, reader["source"])
    destination = parse(Int, reader["target"])

    edge_dict = parse_data_dict!(reader, keys)

    # create with default values where needed.
    edge = Edge(
        source=source,
        destination=destination,
        length=parse(Float64, edge_dict["length"]),
        street_type=Symbol(edge_dict["highway"]),
        slope=parse(Float64, get(edge_dict, "grade", "0.0")),
        bike_path=true,  # This is set to the correct value when preparing for algorithm with config
        ex_inf=parsebool(get(edge_dict, "ex_inf", "false")),
        cost=parse(Float64, get(edge_dict, "cost", "0.0")),
    )

    return edge
end

"""
Parses the `data` nodes contained in the current `reader` into a `Dict{String, String}`,
using the `keys` which map the `data.key` attribute to human readable keys.
"""
function parse_data_dict!(reader, keys)
    data_dict = Dict{String,String}()

    current_depth = EzXML.nodedepth(reader)
    for typ in reader
        if typ == EzXML.READER_ELEMENT
            data_key = reader["key"]
            keyname = keys[data_key]["attr.name"]
            data_dict[keyname] = EzXML.nodecontent(reader)
        end
        if current_depth >= EzXML.nodedepth(reader)
            break
        end
    end
    return data_dict
end

"""
Adds the node `node` to the graph `g`, possibly overwriting preexisting data.
"""
function unsafe_add_node!(g::Graph, node::Node)
    g.nodes[node.id] = node
end

"""
Adds the edge `edge` to the graph `g`, not checking for data-integrity.
"""
function unsafe_add_edge!(g::Graph, edge::Edge)
    s = edge.source
    d = edge.destination

    g.edges[(s, d)] = edge

    if !(haskey(g.adjacency_lists, s))
        g.adjacency_lists[s] = Set()
    end
    push!(g.adjacency_lists[s], d)
end

parsebool(string) = parse(Bool, lowercase(string))

"""
Converts a BikePathNet style graph `g` into the corresponding `FlowGraph`.
the `edge2id` field maps the tuple of edges in `g` to the corresponding columns
of the incidence matrix. All utility rates will be initialised with at a constant
value of `-1.0`. Use [`set_utility_rates!`](@ref) to set the utility rates.
"""
function bpn2flow(g)
    fg = FlowGraph([], [], [], spzeros(Int, length(g.nodes), length(g.edges)), Dict())
    for (i, (k, e)) in enumerate(g.edges)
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
Sets the correct utility rates of the edges in `fg`, based only on the state of `g`.
"""
function set_utility_rates!(fg, g, base_utility, st_utility_rates, bp_modifiers, slope_utility_rate, bp_utility_change)
    for (k, i) in fg.edge2id
        u_rate, u_rate_change = utility_rate(g.edges[k], base_utility, st_utility_rates, bp_modifiers, bp_utility_change, slope_utility_rate)
        fg.utility_rates[i] = u_rate
        fg.utility_rates_change[i] = u_rate_change
    end
    fg
end

"""
Set the correct flags for existing infrastructure and bike paths.
"""
function prepare_graph!(g, mode)
    if mode == "opt"
        buildup = false
        use_existing_infrastructure = true
    elseif mode == "now"
        buildup = true
        use_existing_infrastructure = true
    else
        buildup = true
        use_existing_infrastructure = false
    end

    for ((origin, destination), edge) in g.edges
        if use_existing_infrastructure
            edge.bike_path = !buildup || edge.ex_inf
        else
            edge.ex_inf = false
            edge.bike_path = !buildup
        end
    end

    return g
end


### Trip ###
"""
A trip from `origin` to `destination`, taken by `number_of_users` travelers with a profile
specified by a [`Traveler`](@ref).
"""
struct Trip
    "unique id of the trip"
    id::Int
    "`id` of origin [`Node`](@ref)"
    origin::Int
    "`id` of destination [`Node`](@ref)"
    destination::Int
    "number of users taking the trip"
    number_of_users::Float64
end

function parse_trips(path::String)
    demand_json = JSON.parsefile(path)
    demand_json = Dict(eval(Meta.parse(k)) => Dict(parse(Int, i) => l for (i, l) in v) for (k, v) in demand_json)
    filter!(p -> p[1][1] != p[1][2], demand_json)
    return demand_json
end

"""
Loads the `json` file at `path` into a `triptype`.

The json file is formatted as follows:
```json
{
    "(origin, destination)": {
        "traveler_id1": number_of_users1,
        "traveler_id2": number_of_users2,
        ...
    },
    ...
}
```
"""
function load_trips(path::String)
    demand_json = parse_trips(path)

    trips = Trip[]
    u_trip_id = 1
    for ((origin, destination), loads) in demand_json
        for (_, load) in loads
            if !(load isa Number) 
                load = load["number_of_users"]
            end
            push!(trips, Trip(u_trip_id, origin, destination, load))
            u_trip_id += 1
        end
    end
    return trips
end
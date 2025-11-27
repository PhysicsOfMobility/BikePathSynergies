function toy_graph()
    lengths = [2, 1, 1, 1, 1, 2]
    util_rates = [-1, -1, -1, -1, -1, -2]
    incidence = spzeros(3, 6)
    for (i, e) in enumerate([(1, 3), (1, 2), (2, 3), (2, 3), (2, 1), (1, 3)])
        incidence[e[1], i] = -1
        incidence[e[2], i] = 1
    end
    return FlowGraph(lengths, util_rates, incidence)
end

function toy_graph_var1()
    g = toy_graph()
    g.utility_rates[4] -= 0.1
    return g
end

function toy_graph_var2()
    g = toy_graph()
    g.lengths[2] -= 0.5
    g.lengths[5] -= 0.5

    g.lengths[3] += 0.5
    g.lengths[4] += 0.5
    return g
end

function grid_flow_graph(dims)
    g = SimpleDiGraph(Graphs.grid(dims))
    l = rand(ne(g))
    l = fill(1.0, ne(g))
    u = fill(-1.0, ne(g))
    A = incidence_matrix(g)
    return FlowGraph(l, u, A), g
end

function braess_flow_graph()
    g = Graphs.grid([2, 2])
    add_edge!(g, 2, 3)
    g = SimpleDiGraph(g)
    l = rand(ne(g))
    l = fill(1.0, ne(g))
    u = fill(-1.0, ne(g))
    A = incidence_matrix(g)
    return FlowGraph(l, u, A), g
end

function to_flowgraph(g, u=(e) -> -1.0)
    A = spzeros(length(g.nodes), length(g.edges))
    for (i, e) in enumerate(values(g.edges))
        A[e.source, i] = -1.0
        A[e.destination, i] = 1.0
    end

    lengths = [e.length for (k, e) in g.edges]
    utility_rates = [u(e) for (k, e) in g.edges]
    return FlowGraph(lengths, utility_rates, A)
end

function malte_ex1()
    lens = ones(4)
    utils = [-1.1, -1, -1, -1]
    incidence_matrix = spzeros(3, 4)
    incidence_matrix[1, 1] = -1
    incidence_matrix[1, 2] = -1
    incidence_matrix[2, 3] = -1
    incidence_matrix[2, 4] = -1

    incidence_matrix[2, 1] = 1
    incidence_matrix[2, 2] = 1
    incidence_matrix[3, 3] = 1
    incidence_matrix[3, 4] = 1
    FlowGraph(lens, utils, incidence_matrix)
end

function malte_ex2()
    lens = [1, 1, 1, 1, 1 / 10, 1 / 10]
    utils = [-1.1, -1, -1, -1, 0, 0]
    incidence_matrix = spzeros(4, 6)

    incidence_matrix[1, 1] = -1
    incidence_matrix[1, 2] = -1
    incidence_matrix[2, 3] = -1
    incidence_matrix[3, 4] = -1
    incidence_matrix[2, 5] = -1
    incidence_matrix[3, 6] = -1

    incidence_matrix[2, 1] = 1
    incidence_matrix[3, 2] = 1
    incidence_matrix[4, 3] = 1
    incidence_matrix[4, 4] = 1
    incidence_matrix[3, 5] = 1
    incidence_matrix[2, 6] = 1
    FlowGraph(lens, utils, incidence_matrix)
end

function malte_ex3()
    lens = [1, 1, 1, 1]
    utils = [-1.1, -1, -1, -1]
    incidence_matrix = spzeros(2, 4)
    for i in 1:3
        incidence_matrix[1, i] = -1
        incidence_matrix[2, i] = 1
    end
    incidence_matrix[1, 4] = 1
    incidence_matrix[2, 4] = -1
    return FlowGraph(lens, utils, incidence_matrix)
end
function malte_ex4()
    lens = [1, 1, 1]
    utils = [-1.1, -1, -1]
    incidence_matrix = spzeros(2, 3)
    for i in 1:3
        incidence_matrix[1, i] = -1
        incidence_matrix[2, i] = 1
    end
    return FlowGraph(lens, utils, incidence_matrix)
end

function two_loop_graph()
    lens = [0.5, 1, 0.5, 1, 0.5, 1, 0.5, 10]
    utils = [-1.1, -1, -1, -1, -1, -1, -1, -1]
    incidence_matrix = spzeros(6, 8)
    incidence_matrix[1, 1] = -1
    incidence_matrix[2, 1] = 1
    incidence_matrix[1, 2] = -1
    incidence_matrix[3, 2] = 1
    incidence_matrix[2, 3] = -1
    incidence_matrix[3, 3] = 1
    incidence_matrix[4, 4] = -1
    incidence_matrix[5, 4] = 1
    incidence_matrix[4, 5] = -1
    incidence_matrix[6, 5] = 1
    incidence_matrix[5, 6] = -1
    incidence_matrix[6, 6] = 1
    incidence_matrix[3, 7] = -1
    incidence_matrix[4, 7] = 1
    incidence_matrix[2, 8] = -1
    incidence_matrix[5, 8] = 1


    return FlowGraph(lens, utils, incidence_matrix)
end

function three_edge_graph()
    lens = [1, 1, 1, 0, 0, 0]
    utils = [-1, -0.9, -1.1, -1, -1, -1]
    incidence_matrix = spzeros(5, 6)
    incidence_matrix[1, 1] = -1
    incidence_matrix[3, 1] = 1
    incidence_matrix[1, 2] = -1
    incidence_matrix[4, 2] = 1
    incidence_matrix[1, 3] = -1
    incidence_matrix[5, 3] = 1

    incidence_matrix[3, 4] = -1
    incidence_matrix[2, 4] = 1
    incidence_matrix[4, 5] = -1
    incidence_matrix[2, 5] = 1
    incidence_matrix[5, 6] = -1
    incidence_matrix[2, 6] = 1

    return FlowGraph(lens, utils, incidence_matrix)
end

function synergy_graph()
    lens = [1, 1, 1, 1, 1, 1]
    utils = [-2, -2.75, -2, -1, -2, -2.5]
    utils_change = [0.05, 1.5, 0.05, 0.0, 0.05, 1.5]

    incidence_matrix = spzeros(6, 6)
    incidence_matrix[1, 1] = -1
    incidence_matrix[2, 1] = 1
    incidence_matrix[1, 2] = -1
    incidence_matrix[3, 2] = 1
    incidence_matrix[2, 3] = -1
    incidence_matrix[4, 3] = 1
    incidence_matrix[3, 4] = -1
    incidence_matrix[5, 4] = 1
    incidence_matrix[4, 5] = -1
    incidence_matrix[6, 5] = 1
    incidence_matrix[5, 6] = -1
    incidence_matrix[6, 6] = 1

    return FlowGraph(lens, utils, utils_change, incidence_matrix)
end
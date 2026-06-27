"""
Barbell graph generator and long-range node classification task.

Graph structure: two cliques connected by a path of length L.
Task: signal injected at source node in bulb A, target node in bulb B must predict it.
"""

import torch
import networkx as nx
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx


def make_barbell_graph(clique_size, path_length):
    """Two cliques connected by a path of length L."""
    G = nx.Graph()

    # bulb A
    bulbA = list(range(clique_size))
    for u in bulbA:
        for v in bulbA:
            if u < v:
                G.add_edge(u, v)
    for n in bulbA:
        G.nodes[n]['role'] = 'bulbA'

    # path between the two bulbs
    prev = bulbA[-1]
    nid = clique_size
    path_nodes = []
    for _ in range(path_length - 1):
        G.add_edge(prev, nid)
        G.nodes[nid]['role'] = 'path'
        path_nodes.append(nid)
        prev = nid
        nid += 1

    # bulb B
    bulbB = list(range(nid, nid + clique_size))
    for u in bulbB:
        for v in bulbB:
            if u < v:
                G.add_edge(u, v)
    for n in bulbB:
        G.nodes[n]['role'] = 'bulbB'

    G.add_edge(prev, bulbB[0])

    G.graph['bulbA_nodes'] = bulbA
    G.graph['bulbB_nodes'] = bulbB
    G.graph['path_nodes'] = path_nodes
    return G


def graph_to_data(G, num_classes, rng):
    """Convert barbell graph to PyG Data with long-range signal task."""
    n = G.number_of_nodes()
    bulbA = G.graph['bulbA_nodes']
    bulbB = G.graph['bulbB_nodes']

    x = torch.zeros((n, num_classes + 1), dtype=torch.float)
    y = torch.full((n,), -100, dtype=torch.long)

    source = rng.choice(bulbA)
    target = rng.choice(bulbB)
    signal = int(rng.integers(0, num_classes))

    # default: no-signal indicator in last dim
    x[:, -1] = 1.0
    x[source, -1] = 0.0
    x[source, signal] = 1.0
    y[target] = signal

    # strip non-tensor attributes before converting
    H = nx.Graph()
    H.add_nodes_from(range(n))
    H.add_edges_from(G.edges())

    data = from_networkx(H)
    data.x = x
    data.y = y
    data.source_idx = torch.tensor([source])
    data.target_idx = torch.tensor([target])
    return data


def make_dataset(num_graphs, path_length, num_classes=4,
                 clique_size_range=(4, 7), seed=0):
    """Generate a dataset of barbell graphs for a fixed path length."""
    rng = np.random.default_rng(seed)
    dataset = []
    for _ in range(num_graphs):
        cs = int(rng.integers(clique_size_range[0], clique_size_range[1] + 1))
        G = make_barbell_graph(cs, path_length)
        dataset.append(graph_to_data(G, num_classes, rng))
    return dataset


def make_dataset_rewired(num_graphs, path_length, k_rewire,
                         num_classes=4, clique_size_range=(4, 7), seed=0):
    """Same as make_dataset but adds k random edges per graph before batching."""
    rng = np.random.default_rng(seed)
    dataset = []
    for _ in range(num_graphs):
        cs = int(rng.integers(clique_size_range[0], clique_size_range[1] + 1))
        G = make_barbell_graph(cs, path_length)
        data = graph_to_data(G, num_classes, rng)

        n = data.num_nodes
        src = torch.tensor(rng.integers(0, n, size=k_rewire * 2))
        dst = torch.tensor(rng.integers(0, n, size=k_rewire * 2))
        mask = src != dst
        src, dst = src[mask][:k_rewire], dst[mask][:k_rewire]
        new_edges = torch.stack([torch.cat([src, dst]),
                                  torch.cat([dst, src])], dim=0)
        data.edge_index = torch.cat([data.edge_index, new_edges], dim=1)
        dataset.append(data)
    return dataset

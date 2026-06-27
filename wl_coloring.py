"""
1-WL color refinement for expressivity analysis (Part C).

Used to measure how many structurally distinct node roles exist
before and after rewiring, following Xu et al. (2019).
"""

import torch
import numpy as np
from collections import defaultdict


def wl_color_refinement(edge_index, num_nodes, max_iters=50):
    """Run 1-WL color refinement until convergence, return color list."""
    adj = defaultdict(list)
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        adj[u].append(v)

    colors = [0] * num_nodes
    for _ in range(max_iters):
        raw = [(colors[v], tuple(sorted(colors[u] for u in adj[v])))
               for v in range(num_nodes)]
        lmap, c = {}, 0
        new_colors = []
        for r in raw:
            if r not in lmap:
                lmap[r] = c
                c += 1
            new_colors.append(lmap[r])
        if new_colors == colors:
            break
        colors = new_colors
    return colors


def count_distinct_colors(colors):
    return len(set(colors))


def expressivity_cost(edge_index_orig, edge_index_rew, num_nodes):
    """Compare WL colors before and after rewiring, return dict with costs."""
    co = wl_color_refinement(edge_index_orig, num_nodes)
    cr = wl_color_refinement(edge_index_rew, num_nodes)

    pairs_lost = sum(
        1 for i in range(num_nodes) for j in range(i + 1, num_nodes)
        if co[i] != co[j] and cr[i] == cr[j]
    )
    return {
        'colors_orig': co, 'colors_rew': cr,
        'n_orig': count_distinct_colors(co),
        'n_rew': count_distinct_colors(cr),
        'cost': count_distinct_colors(co) - count_distinct_colors(cr),
        'pairs_lost': pairs_lost,
    }


def add_random_edges(edge_index, num_nodes, k, seed=0):
    rng = np.random.default_rng(seed)
    src = torch.tensor(rng.integers(0, num_nodes, size=k * 2))
    dst = torch.tensor(rng.integers(0, num_nodes, size=k * 2))
    mask = src != dst
    src, dst = src[mask][:k], dst[mask][:k]
    new_edges = torch.stack([torch.cat([src, dst]),
                              torch.cat([dst, src])], dim=0)
    return torch.cat([edge_index, new_edges], dim=1)

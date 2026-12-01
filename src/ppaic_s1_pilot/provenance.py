"""Trace the unchanged builder through an Atoms proxy; never patch its module."""
from collections import defaultdict
import numpy as np
import torch
from .runtime import require

GRAPH_ARGS = dict(neighbor_strategy='k-nearest', cutoff=8.0, max_neighbors=12,
                  use_canonize=True, use_lattice=True, use_angle=False,
                  atom_features='atomic_number', compute_line_graph=False)
LATTICE_IMAGES = ((0, 0, 1), (0, 1, 0), (1, 0, 0),
                  (0, 1, 1), (1, 0, 1), (1, 1, 0))


class NeighborTrace:
    def __init__(self, atoms):
        self.atoms = atoms
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.atoms, name)

    def get_all_neighbors(self, r):
        require(len(self.calls) < 8, 'Original cutoff recursion exceeds pilot cap')
        result = self.atoms.get_all_neighbors(r=r)
        self.calls.append((float(r), result))
        return result


def trace_graph(atoms, max_nodes=1024, max_edges=250000):
    """Runtime only. Rebuild the intermediate set from the captured final search.

    Replay exactly the original sorted/tie/canonicalization order. Labels are
    accumulated before the set union and transferred by row-exact verification.
    If the replay differs even in one row, stop; never guess from final vectors.
    """
    from matformer.graphs import PygGraph, canonize_edge, build_undirected_edgedata
    require(0 < len(atoms.elements) <= max_nodes, 'Selected structure exceeds node cap')
    proxy = NeighborTrace(atoms)
    graph = PygGraph.atom_dgl_multigraph(proxy, **GRAPH_ARGS)
    require(graph.edge_index.shape[1] <= max_edges, 'Selected graph exceeds edge cap')
    require(proxy.calls, 'No original neighbor trace')
    # This audited original function drops use_lattice/use_angle on recursion.
    effective_lattice = len(proxy.calls) == 1
    replay, labels = defaultdict(set), defaultdict(int)
    for site, neighbors in enumerate(proxy.calls[-1][1]):
        ordered = sorted(neighbors, key=lambda item: item[2])
        require(len(ordered) >= 12, 'Final original neighbor list below k')
        kth = ordered[11][2]
        for nbr in ordered:
            if nbr[2] <= kth:
                s, t, _zero, image = canonize_edge(site, nbr[1], (0, 0, 0), tuple(nbr[3]))
                require(all(np.isfinite(v) and int(v) == v for v in image), 'Noninteger periodic image')
                image = tuple(int(v) for v in image)
                replay[(s, t)].add(image)
                labels[(s, t, image)] |= 1
        if effective_lattice:
            for image in LATTICE_IMAGES:
                replay[(site, site)].add(image)
                labels[(site, site, image)] |= 2
    u, v, r = build_undirected_edgedata(atoms, replay)
    require(torch.equal(graph.edge_index, torch.stack((u, v)))
            and torch.equal(graph.edge_attr, r),
            'Provenance replay differs from original graph: refusing attribution')
    origins, images = [], []
    for (s, t), shifts in replay.items():
        for image in shifts:
            label = labels.get((s, t, image), 0)
            require(label in (1, 2, 3), 'Unexpected unknown origin in traced original path')
            origins.extend((label, label))
            images.extend((list(image), list(-np.array(image))))
    require(len(origins) == graph.edge_index.shape[1], 'Provenance row count differs')
    graph.pilot_origin = torch.tensor(origins, dtype=torch.long)
    graph.pilot_image = torch.tensor(np.asarray(images), dtype=torch.long)
    return graph, dict(neighbor_radii=[x[0] for x in proxy.calls],
                       effective_lattice=effective_lattice, row_exact_replay=True)

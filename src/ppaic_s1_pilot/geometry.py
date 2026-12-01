"""Fixed, label-free radial near-degeneracy gate; no graph construction or model."""
from collections import defaultdict
import torch

RADIAL_WINDOW = 1e-3  # Angstrom, compact support; NOT a strict reuse/equality tolerance.
DISPERSION_SCALE = 1e-3
MAX_PAIR_MEMBERS = 256


def relative_vectors(frac, lattice, edge_index, images):
    """Row-vector cell convention. Used only in the user's synthetic CPU tests."""
    src, dst = edge_index
    return (frac[dst] + images - frac[src]) @ lattice


def features(edge_index, displacement, origin, num_nodes):
    """Origin: 1=neighbor-only, 2=lattice-only, 3=mixed, 0=unknown.

    Only origin==1 enters geometry. All rows still enter the original Matformer.
    Q_i averages outer products of vectors from the central receiver to neighbors.
    The scalar d_e = u_e^T Q_i u_e is an O(3) invariant angular second moment.
    A fixed radial-window-weighted within-endpoint dispersion triggers the residual.
    No label, atom number heuristic, learned threshold, or source inference is used.
    """
    if displacement.device.type != 'cpu' or edge_index.device.type != 'cpu':
        raise ValueError('Geometry preprocessing is CPU-only')
    if displacement.ndim != 2 or displacement.shape[1] != 3:
        raise ValueError('Expected displacement [E,3]')
    e = displacement.shape[0]
    if edge_index.shape != (2, e) or origin.shape != (e,):
        raise ValueError('Edge/origin dimensions differ')
    if e and (edge_index.min().item() < 0 or edge_index.max().item() >= num_nodes):
        raise ValueError('Endpoint outside original nodes')
    if not torch.isfinite(displacement).all() or not ((origin >= 0) & (origin <= 3)).all():
        raise ValueError('Nonfinite displacement or invalid provenance')
    r = displacement.to(torch.float64)
    rho = torch.linalg.norm(r, dim=1)
    if (rho <= 0).any():
        raise ValueError('Zero displacement requires separate audit; never drop it')
    physical = origin == 1
    ids = physical.nonzero(as_tuple=False).flatten()
    src, dst = edge_index
    u = -r / rho[:, None]
    q = torch.zeros((num_nodes, 3, 3), dtype=torch.float64)
    degree = torch.zeros(num_nodes, dtype=torch.float64)
    q.index_add_(0, dst[ids], u[ids, :, None] * u[ids, None, :])
    degree.index_add_(0, dst[ids], torch.ones(len(ids), dtype=torch.float64))
    q = q / degree.clamp_min(1)[:, None, None]
    d = torch.zeros(e, dtype=torch.float64)
    d[ids] = torch.einsum('bi,bij,bj->b', u[ids], q[dst[ids]], u[ids])
    dispersion = torch.zeros(e, dtype=torch.float64)
    pairs = defaultdict(list)
    for n in ids.tolist():
        pairs[(int(src[n]), int(dst[n]))].append(n)
    pair_work = 0
    for members in pairs.values():
        k = len(members)
        if k > MAX_PAIR_MEMBERS:
            raise ValueError('Per-endpoint pair geometry cap exceeded; no truncation')
        if k < 2:
            continue
        ix = torch.tensor(members, dtype=torch.long)
        delta = (rho[ix, None] - rho[ix][None, :]) / RADIAL_WINDOW
        weight = (1 - delta.square()).clamp_min(0).square()
        contrast = (d[ix, None] - d[ix][None, :]).square()
        dispersion[ix] = (weight * contrast).sum(dim=1) / (k - 1)
        pair_work += k * k
    gate = -torch.expm1(-dispersion / DISPERSION_SCALE)
    gate[~physical] = 0
    if not torch.isfinite(d).all() or not torch.isfinite(gate).all():
        raise ValueError('Nonfinite geometry')
    return dict(geo=d[:, None].float(), gate=gate.float(), physical=physical,
                diagnostics=dict(edges=e, physical=int(physical.sum()),
                                 mixed=int((origin == 3).sum()),
                                 lattice=int((origin == 2).sum()),
                                 unknown=int((origin == 0).sum()),
                                 active=int((gate > 0).sum()),
                                 gate_mass=float(gate.sum()), pair_work=pair_work,
                                 anisotropy_sum=float(torch.linalg.norm(q - torch.eye(3, dtype=torch.float64) / 3,
                                                                      dim=(1, 2)).sum())))

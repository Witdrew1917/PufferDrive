"""Pure-PyTorch replacements for ``torch_cluster.radius`` / ``radius_graph``.

``torch_cluster`` ships no wheels for recent Python/PyTorch versions. These dense, chunked
implementations follow its conventions: ``radius`` returns ``[2, E]`` with row 0 indexing ``y``
(queries) and row 1 indexing ``x``; ``radius_graph`` returns ``[source, target]`` edges
(flow ``source_to_target``). At most ``max_num_neighbors`` neighbors are kept per query,
taken in index order.
"""


import torch
from torch import Tensor


_CHUNK = 4096


def radius(
    x: Tensor,
    y: Tensor,
    r: float,
    batch_x: Tensor | None = None,
    batch_y: Tensor | None = None,
    max_num_neighbors: int = 32,
) -> Tensor:
    if batch_x is None:
        batch_x = x.new_zeros(x.shape[0], dtype=torch.long)
    if batch_y is None:
        batch_y = y.new_zeros(y.shape[0], dtype=torch.long)

    r2 = r * r
    rows, cols = [], []
    for start in range(0, y.shape[0], _CHUNK):
        y_c = y[start : start + _CHUNK]
        mask = torch.cdist(y_c, x).pow_(2) <= r2
        mask &= batch_y[start : start + _CHUNK, None] == batch_x[None, :]
        mask &= mask.cumsum(dim=1) <= max_num_neighbors
        row, col = mask.nonzero(as_tuple=True)
        rows.append(row + start)
        cols.append(col)

    if not rows:
        return x.new_zeros((2, 0), dtype=torch.long)
    return torch.stack([torch.cat(rows), torch.cat(cols)], dim=0)


def radius_graph(
    x: Tensor,
    r: float,
    batch: Tensor | None = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
) -> Tensor:
    row, col = radius(x, x, r, batch, batch, max_num_neighbors if loop else max_num_neighbors + 1)
    if not loop:
        mask = row != col
        row, col = row[mask], col[mask]
    return torch.stack([col, row], dim=0)

"""
Jacobian norm for measuring Over-Squashing (Part D).

Following Topping et al. (2022): measures how much the source node's
input features influence the target node's output via backpropagation.
"""

import torch
import numpy as np


def compute_jacobian_norm(model, data, device, use_batch_vec=False):
    """Frobenius norm of d(h_target) / d(x_source) for one graph."""
    model.eval()
    data = data.to(device)
    x = data.x.clone().detach().requires_grad_(True)

    if use_batch_vec:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
        logits = model(x, data.edge_index, batch)
    else:
        logits = model(x, data.edge_index)

    src = data.source_idx.item()
    tgt = data.target_idx.item()
    out_dim = logits.shape[1]

    rows = []
    for d in range(out_dim):
        grad = torch.autograd.grad(logits[tgt, d], x,
                                   retain_graph=True,
                                   create_graph=False)[0]
        rows.append(grad[src].detach())

    J = torch.stack(rows, dim=0)
    return J.norm().item()


def compute_jacobian_norms_dataset(model, dataset, device,
                                   use_batch_vec=False, max_graphs=100):
    norms = [compute_jacobian_norm(model, d, device, use_batch_vec)
             for d in dataset[:max_graphs]]
    return np.mean(norms), np.std(norms)


def train_for_jacobian(model, path_length, k_rewire=None, num_classes=4,
                       epochs=50, device='cpu', seed=42,
                       hidden_dim=32, num_layers=8, use_batch_vec=False):
    import torch.nn.functional as F
    from torch_geometric.loader import DataLoader

    if k_rewire is not None:
        from data_gen import make_dataset_rewired
        train_ds = make_dataset_rewired(400, path_length, k_rewire, num_classes, seed=seed)
        test_ds = make_dataset_rewired(100, path_length, k_rewire, num_classes, seed=seed + 1000)
    else:
        from data_gen import make_dataset
        train_ds = make_dataset(400, path_length, num_classes, seed=seed)
        test_ds = make_dataset(100, path_length, num_classes, seed=seed + 1000)

    loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    torch.manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            logits = (model(batch.x, batch.edge_index, batch.batch)
                      if use_batch_vec else model(batch.x, batch.edge_index))
            mask = batch.y != -100
            F.cross_entropy(logits[mask], batch.y[mask]).backward()
            opt.step()

    return model, test_ds

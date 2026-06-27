"""Training and evaluation helpers."""

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from data_gen import make_dataset


def evaluate(model, loader, device, use_batch_vec=False):
    """Accuracy on masked target nodes only (y != -100)."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if use_batch_vec:
                logits = model(batch.x, batch.edge_index, batch.batch)
            else:
                logits = model(batch.x, batch.edge_index)
            mask = batch.y != -100
            correct += (logits[mask].argmax(-1) == batch.y[mask]).sum().item()
            total += mask.sum().item()
    return correct / total


def train_model(model, path_length, num_classes=4, epochs=60, lr=1e-3,
                device='cpu', seed=0, num_train=800, num_test=200,
                batch_size=32, use_batch_vec=False):
    """Train a model on the barbell task and return (model, test_accuracy)."""
    torch.manual_seed(seed)
    train_ds = make_dataset(num_train, path_length, num_classes, seed=seed)
    test_ds = make_dataset(num_test, path_length, num_classes, seed=seed + 1000)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            logits = (model(batch.x, batch.edge_index, batch.batch)
                      if use_batch_vec else model(batch.x, batch.edge_index))
            mask = batch.y != -100
            F.cross_entropy(logits[mask], batch.y[mask]).backward()
            opt.step()

    return model, evaluate(model, test_loader, device, use_batch_vec)


def train_model_rewired(path_length, k_rewire, num_classes=4, epochs=60,
                        lr=1e-3, device='cpu', seed=0, num_train=800,
                        num_test=200, batch_size=32, hidden_dim=32, num_layers=8):
    from data_gen import make_dataset_rewired
    from models import GCN

    torch.manual_seed(seed)
    train_ds = make_dataset_rewired(num_train, path_length, k_rewire, num_classes, seed=seed)
    test_ds = make_dataset_rewired(num_test, path_length, k_rewire, num_classes, seed=seed + 1000)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    model = GCN(num_classes + 1, hidden_dim, num_classes, num_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            mask = batch.y != -100
            F.cross_entropy(model(batch.x, batch.edge_index)[mask],
                            batch.y[mask]).backward()
            opt.step()

    return evaluate(model, test_loader, device)

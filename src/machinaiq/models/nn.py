"""Neural models (E2 MLP, E3 1D CNN) and a small, deterministic training loop.

Early stopping uses an inner validation *tool* taken from the training tools of the fold, so the
outer test fold never influences training length or weight selection.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

Y_SCALE = 100.0  # wear in µm / 100, so targets are O(1)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ConvBranch(nn.Module):
    """1D CNN encoder: conv blocks, then global average and max pooling."""

    def __init__(self, in_ch: int, widths: tuple[int, ...] = (16, 32, 64, 64), kernel: int = 7):
        super().__init__()
        blocks: list[nn.Module] = []
        c = in_ch
        for w in widths:
            blocks += [
                nn.Conv1d(c, w, kernel, padding=kernel // 2),
                nn.BatchNorm1d(w),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            c = w
        self.body = nn.Sequential(*blocks)
        self.out_dim = 2 * c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.body(x)
        return torch.cat([z.mean(-1), z.amax(-1)], dim=-1)


class WindowCNN(nn.Module):
    """One branch per signal source; branches are concatenated before the regression head.

    ``sources`` is a subset of ("force", "ctrl"): one branch = single-source model, two = late fusion.
    """

    def __init__(self, sources: tuple[str, ...], in_ch: int = 2, dropout: float = 0.2):
        super().__init__()
        self.sources = sources
        self.branches = nn.ModuleDict({s: ConvBranch(in_ch) for s in sources})
        d = sum(b.out_dim for b in self.branches.values())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.branches[s](inputs[s]) for s in self.sources], dim=-1)
        return self.head(z).squeeze(-1)


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 60
    patience: int = 8
    seed: int = 0


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # On the RTX 2060, cuDNN's default (heuristic) Conv1d backward algorithm for batch 256 needs a
    # 12.7 GB workspace: it spills into system memory and takes 3.8 s/step. Benchmark mode times the
    # candidates and picks one that fits (11 ms/step, ~400 MB peak). Seeds stay fixed, but the chosen
    # algorithm can vary between runs, so GPU results may differ slightly; deterministic mode is off.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batches(n: int, bs: int, shuffle: bool, gen: torch.Generator) -> list[torch.Tensor]:
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    return list(idx.split(bs))


def predict(model: nn.Module, inputs: dict[str, torch.Tensor], bs: int = 1024) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    n = next(iter(inputs.values())).shape[0]
    out = []
    with torch.no_grad():
        for b in torch.arange(n).split(bs):
            out.append(model(**{k: v[b].to(dev).float() for k, v in inputs.items()}).cpu())
    return torch.cat(out).numpy() * Y_SCALE


def fit(
    model: nn.Module,
    train: dict[str, torch.Tensor],
    y_train: torch.Tensor,
    val: dict[str, torch.Tensor],
    y_val: torch.Tensor,
    cfg: TrainConfig,
    dev: torch.device | None = None,
) -> tuple[nn.Module, dict[str, float]]:
    """Train with Huber loss; keep the weights with the lowest validation MAE (inner validation tool).

    ``dev`` defaults to the GPU when available. GPU training is not bit-reproducible, so unit tests
    pass the CPU explicitly.
    """
    set_seed(cfg.seed)
    dev = dev or device()
    model = model.to(dev)
    train = {k: v.to(dev) for k, v in train.items()}
    y_train = y_train.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.HuberLoss(delta=0.1)
    gen = torch.Generator().manual_seed(cfg.seed)
    n = y_train.shape[0]
    best, best_state, bad, epochs = float("inf"), None, 0, 0
    for epoch in range(cfg.max_epochs):
        model.train()
        for b in _batches(n, cfg.batch_size, True, gen):
            opt.zero_grad(set_to_none=True)
            b = b.to(dev)
            pred = model(**{k: v[b].float() for k, v in train.items()})
            loss = loss_fn(pred, y_train[b] / Y_SCALE)
            loss.backward()
            opt.step()
        val_mae = float(np.mean(np.abs(predict(model, val) - y_val.cpu().numpy())))
        epochs = epoch + 1
        if val_mae < best - 1e-3:
            best, best_state, bad = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_mae": best, "epochs": epochs}


def inner_validation_tool(train_tools: np.ndarray, fold_index: int) -> int:
    """Deterministically pick one training tool for early stopping (rotates over folds)."""
    tools = np.sort(np.unique(train_tools))
    return int(tools[fold_index % len(tools)])

"""Batching, evaluation, the optimizer and the training loop."""

import time

import torch
import torch.nn as nn


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str,
              g: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Random chunks of the token stream; y is x shifted left by one."""
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=g)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: nn.Module, splits: dict[str, torch.Tensor], block_size: int,
                  batch_size: int, device: str, eval_iters: int = 100) -> dict[str, float]:
    """Mean loss over eval_iters random batches per split, with dropout off."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            _, loss = model(*get_batch(data, block_size, batch_size, device))
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def make_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.1,
                   betas: tuple[float, float] = (0.9, 0.95)) -> torch.optim.AdamW:
    """AdamW, with weight decay only on matrices (Linear/Embedding weights).

    Biases and LayerNorm gains/shifts are 1-D and are left undecayed.
    With weight_decay=0 this is plain Adam.
    """
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def train(model: nn.Module, train_data: torch.Tensor, val_data: torch.Tensor, *,
          block_size: int, batch_size: int, max_iters: int, lr: float, device: str,
          weight_decay: float = 0.1, eval_interval: int = 250, eval_iters: int = 100,
          grad_clip: float = 1.0, g: torch.Generator | None = None) -> list[dict]:
    """Train with AdamW. Returns one {step, train, val, elapsed} dict per eval."""
    optimizer = make_optimizer(model, lr, weight_decay)
    splits = {"train": train_data, "val": val_data}
    history = []
    t0 = time.time()

    for step in range(max_iters + 1):
        if step % eval_interval == 0 or step == max_iters:
            losses = estimate_loss(model, splits, block_size, batch_size, device, eval_iters)
            elapsed = time.time() - t0
            history.append({"step": step, **losses, "elapsed": elapsed})
            print(f"step {step:5d}  train {losses['train']:.4f}  val {losses['val']:.4f}  ({elapsed:5.0f}s)")
        if step == max_iters:
            break

        _, loss = model(*get_batch(train_data, block_size, batch_size, device, g))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return history

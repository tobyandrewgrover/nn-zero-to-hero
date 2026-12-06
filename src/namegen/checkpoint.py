"""Saving and loading trained models, with Jupyter-friendly caching.

A checkpoint is one .pt file holding a plain dict:

    model      the state_dict (parameters and buffers, as CPU tensors)
    config     everything needed to rebuild the model and reproduce its training
    vocab      itos, so a loaded model decodes exactly the characters it was trained on
    metrics    losses, training history, timing
    meta       when it was saved, torch version, git commit
    optimizer  optimizer state, so training could be resumed (optional)

Only tensors, strings, numbers, lists and dicts go in, so files load with
torch.load(weights_only=True), which refuses to run arbitrary pickled code.

Files are named <name>-<hash of config>.pt. The same config always maps to the same
file, which is what makes train_or_load() work like a cache: re-running a notebook
loads the saved model, and changing any hyperparameter trains (and saves) a new one.
"""

import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import torch

CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / 'checkpoints'   # <repo>/checkpoints


def config_hash(config: dict) -> str:
    """Short, stable fingerprint of a config (key order doesn't matter)."""
    blob = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def checkpoint_path(name: str, config: dict, directory: Path | str | None = None) -> Path:
    return Path(directory or CHECKPOINT_DIR) / f'{name}-{config_hash(config)}.pt'


def _git_commit() -> str | None:
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def save_checkpoint(path: Path | str, model: torch.nn.Module, config: dict, vocab: dict | None = None,
                    metrics: dict | None = None, optimizer: torch.optim.Optimizer | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'config': config,
        'vocab': vocab,
        'metrics': metrics or {},
        'meta': {'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'torch': str(torch.__version__),     # a TorchVersion object otherwise, which weights_only rejects
                 'git_commit': _git_commit()},
    }
    if optimizer is not None:
        ckpt['optimizer'] = optimizer.state_dict()
    tmp = path.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    tmp.replace(path)                 # atomic: an interrupted save never leaves a half-written .pt
    return path


def load_checkpoint(path: Path | str) -> dict:
    return torch.load(path, map_location='cpu', weights_only=True)


def _summary(ckpt: dict) -> str:
    m = ckpt['metrics']
    losses = '  '.join(f'{k} {m[k]:.4f}' for k in ('train_loss', 'dev_loss', 'test_loss') if k in m)
    return f"saved {ckpt['meta']['saved_at']}  {losses}"


def train_or_load(name: str, config: dict, build_model: Callable[[dict], torch.nn.Module],
                  train_fn: Callable, vocab: dict | None = None, retrain: bool = False,
                  device: torch.device | str = 'cpu', directory: Path | str | None = None):
    """Return (model, checkpoint) for this exact config: loaded if saved before, otherwise trained and saved.

    build_model(config)      -> a freshly initialized model
    train_fn(model, config)  -> (metrics dict, optimizer or None)
    """
    path = checkpoint_path(name, config, directory)
    model = build_model(config).to(device)
    if path.exists() and not retrain:
        ckpt = load_checkpoint(path)
        if vocab is not None and ckpt['vocab'] != vocab:
            raise ValueError(f'{path.name} was trained with a different vocabulary')
        model.load_state_dict(ckpt['model'])
        print(f'Loaded {path.name}   {_summary(ckpt)}')
        return model, ckpt
    print(f'{"Retraining" if path.exists() else "No checkpoint for this config yet"}: training {path.name}')
    metrics, optimizer = train_fn(model, config)
    save_checkpoint(path, model, config, vocab=vocab, metrics=metrics, optimizer=optimizer)
    ckpt = load_checkpoint(path)
    print(f'Saved {path.name}   {_summary(ckpt)}')
    return model, ckpt


def list_checkpoints(name: str = '*', directory: Path | str | None = None, show: bool = True) -> list[dict]:
    """Every saved checkpoint for `name`, best dev loss first. Prints a table unless show=False."""
    rows = []
    for p in Path(directory or CHECKPOINT_DIR).glob(f'{name}-*.pt'):
        ckpt = load_checkpoint(p)
        rows.append({'path': p, 'file': p.name, 'saved_at': ckpt['meta']['saved_at'],
                     'config': ckpt['config'], **{k: v for k, v in ckpt['metrics'].items() if k != 'history'}})
    rows.sort(key=lambda r: r.get('dev_loss', float('inf')))
    if show:
        if not rows:
            print('No checkpoints yet.')
        for r in rows:
            cfg = r['config']
            shape = ', '.join(f'{k}={cfg[k]}' for k in ('n_layer', 'n_embd', 'dropout', 'max_steps') if k in cfg)
            dev = f"{r['dev_loss']:.4f}" if 'dev_loss' in r else '   -  '
            print(f"{r['file']:<32} dev {dev}   {r['saved_at']}   {shape}")
    return rows


def load_model(name: str, build_model: Callable[[dict], torch.nn.Module], which: str = 'best',
               device: torch.device | str = 'cpu', directory: Path | str | None = None):
    """Load a saved model without knowing its config: which='best' (lowest dev loss), 'latest', or a file name.

    The model is rebuilt from the config stored in the checkpoint, so it can differ from the notebook's config.
    """
    rows = list_checkpoints(name, directory, show=False)
    if not rows:
        raise FileNotFoundError(f'no checkpoints named {name!r} in {directory or CHECKPOINT_DIR}')
    if which == 'best':
        row = rows[0]
    elif which == 'latest':
        row = max(rows, key=lambda r: r['saved_at'])
    else:
        matches = [r for r in rows if r['file'] == which]
        if not matches:
            raise FileNotFoundError(f'{which!r} not found; available: {[r["file"] for r in rows]}')
        row = matches[0]
    ckpt = load_checkpoint(row['path'])
    model = build_model(ckpt['config']).to(device)
    model.load_state_dict(ckpt['model'])
    print(f"Loaded {row['file']}   {_summary(ckpt)}")
    return model, ckpt

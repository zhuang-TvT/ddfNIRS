"""Data loading and the fixed subject-level cross-validation protocol."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset, TensorDataset


def load_dataset(features: Path, labels: Path, config: dict) -> TensorDataset:
    targets = np.load(labels, allow_pickle=False)
    if targets.ndim != 1 or targets.size == 0 or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Labels must be a nonempty integer array of shape [N].")
    num_classes = len(config["class_names"])
    if targets.min() < 0 or targets.max() >= num_classes:
        raise ValueError(f"Labels must be in [0, {num_classes - 1}].")
    targets = np.ascontiguousarray(targets, dtype=np.int64)
    counts = np.bincount(targets, minlength=num_classes).tolist()
    expected = config.get("class_counts")
    if expected is not None and counts != expected:
        raise ValueError(f"Expected cohort class counts {expected}, got {counts}.")

    x = np.load(features, allow_pickle=False)
    model = config["model"]
    shape = (targets.size, 2, model["num_channels"], model["seq_len"])
    if x.shape != shape or not np.issubdtype(x.dtype, np.floating):
        raise ValueError(f"Expected a real floating-point feature array of shape {shape}, got {x.shape} ({x.dtype}).")
    feature = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    standardize_subjects(feature, config["training"]["prestandardize_chunk_size"])
    return TensorDataset(feature, torch.from_numpy(targets))


@torch.no_grad()
def standardize_subjects(feature: torch.Tensor, chunk_size: int = 128) -> None:
    """Apply the original in-place z-score independently to every subject."""
    for chunk in feature.split(chunk_size):
        flattened = chunk.flatten(start_dim=1)
        if not torch.isfinite(flattened).all():
            raise ValueError("Features contain a non-finite value.")
        mean = flattened.mean(dim=1).view(-1, 1, 1, 1)
        std = flattened.std(dim=1, unbiased=True).view(-1, 1, 1, 1)
        chunk.sub_(mean).div_(std + 1e-6)


def make_splits(labels: np.ndarray, cv: dict) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Return the archived shuffle convention and both coordinates for each split."""
    split_seed = cv["split_seed"]
    indices = np.arange(len(labels))
    np.random.default_rng(split_seed).shuffle(indices)
    shuffled = labels[indices]
    outer = StratifiedKFold(n_splits=cv["num_folds"], shuffle=True, random_state=split_seed)
    inner = StratifiedKFold(n_splits=cv["val_folds"], shuffle=True, random_state=split_seed)

    folds = []
    for train_val, test in outer.split(np.zeros(len(labels)), shuffled):
        candidates = shuffled[train_val]
        train, val = next(inner.split(np.zeros_like(candidates), candidates))
        folds.append({
            "train_idx": train_val[train],
            "val_idx": train_val[val],
            "test_idx": test,
            "train_raw_idx": indices[train_val[train]],
            "val_raw_idx": indices[train_val[val]],
            "test_raw_idx": indices[test],
            "val_folds": np.array([cv["val_folds"]], dtype=np.int64),
        })
    return indices, folds


def make_loader(
    dataset: TensorDataset, indices: np.ndarray, training: dict, shuffle_seed: int | None = None
) -> DataLoader:
    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=training["batch_size"],
        shuffle=generator is not None,
        generator=generator,
        num_workers=training["num_workers"],
        pin_memory=True,
    )

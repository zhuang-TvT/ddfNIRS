"""Train and evaluate the paper's ddfNIRS model on the VFT cohorts."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import random

import numpy as np
import torch

from data import load_dataset, make_loader, make_splits
from ddfnirs import DDFNIRS, DDFNIRSLoss
from metrics import compute_metrics


ROOT = Path(__file__).resolve().parent
METRICS = {
    "binary": ("accuracy", "f1", "precision", "recall", "specificity", "auc"),
    "four_class": ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "macro_auc_ovr"),
}


def save_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(config: dict) -> DDFNIRS:
    return DDFNIRS(num_classes=len(config["class_names"]), **config["model"])


def build_loss(config: dict, labels: np.ndarray) -> DDFNIRSLoss:
    num_classes = len(config["class_names"])
    counts = np.bincount(labels, minlength=num_classes)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    return DDFNIRSLoss(**config["loss"], class_weight=weights)


@torch.no_grad()
def evaluate(model, loader, device: torch.device, num_classes: int) -> dict:
    model.eval()
    labels, preds, probs = [], [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        labels.extend(y.tolist())
        preds.extend(logits.argmax(dim=1).cpu().tolist())
        probs.extend(torch.softmax(logits, dim=1).cpu().tolist())
    return compute_metrics(labels, preds, probs, num_classes)


def train_fold(
    config: dict, dataset, split: dict, seed: int, fold_number: int,
    device: torch.device, output: Path, save_checkpoint: bool,
) -> dict:
    training = config["training"]
    train_indices = split["train_raw_idx"]
    train_loader = make_loader(dataset, train_indices, training, shuffle_seed=seed)
    val_loader = make_loader(dataset, split["val_raw_idx"], training)
    test_loader = make_loader(dataset, split["test_raw_idx"], training)

    num_classes = len(config["class_names"])
    model = build_model(config).to(device)
    criterion = build_loss(config, dataset.tensors[1].numpy()[train_indices]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=training["scheduler_t_max"],
    )

    output.mkdir()
    np.savez(output / "split_indices.npz", **split)
    metric = training["selection_metric"]
    log = []
    best_score = -1.0
    best_epoch = -1
    best_state = None
    patience = training["early_stop_patience"]

    for epoch in range(training["epochs"]):
        model.train()
        losses = []
        for features, labels in train_loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits, aux = model(features, return_aux=True)
            loss = criterion(logits, labels, aux)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
            optimizer.step()
            losses.append(float(loss.detach()))

        scheduler.step()
        val = evaluate(model, val_loader, device, num_classes)
        val_score = val[metric]
        mean_loss = float(np.mean(losses))
        log.append({"epoch": epoch, "train_loss": mean_loss, "val": val})
        print(
            f"seed={seed} fold={fold_number} epoch={epoch + 1} "
            f"loss={mean_loss:.4f} val_{metric}={val_score:.4f}",
            flush=True,
        )
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        elif patience > 0 and epoch - best_epoch >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training ended without a selected validation state.")
    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, device, num_classes)
    result = {
        "fold": fold_number,
        "fold_seed": seed,
        "best_epoch": best_epoch,
        "selection_metric": metric,
        "val": log[best_epoch]["val"],
        "test": test,
    }
    save_json(output / "best_metrics.json", result)
    save_json(output / "train_log.json", log)
    if save_checkpoint:
        torch.save(best_state, output / "model.pt")
    return result


def summarize(runs: dict[int, list[dict]], task: str) -> dict:
    """Average folds per seed, then use sample standard deviation across seeds."""
    summary = {}
    for metric in METRICS[task]:
        values = {
            seed: float(np.mean([fold["test"][metric] for fold in folds]))
            for seed, folds in runs.items()
        }
        means = list(values.values())
        summary[metric] = {
            "by_seed": values,
            "mean": float(np.mean(means)),
            "seed_std": float(np.std(means, ddof=1)) if len(means) > 1 else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=METRICS, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Override the bundled configuration.")
    parser.add_argument("--device", default="cuda:0", help="Training device. Defaults to cuda:0.")
    parser.add_argument("--seed", type=int, help="Run one seed instead of the three paper seeds.")
    parser.add_argument("--output-dir", type=Path, help="A new directory for this run.")
    parser.add_argument("--save-checkpoint", action="store_true")
    args = parser.parse_args()
    config_path = args.config or ROOT / "configs" / f"{args.task}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["task"] != args.task:
        parser.error("--task must match the task in the configuration.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a CPU run.")

    dataset = load_dataset(args.features, args.labels, config)
    indices, folds = make_splits(dataset.tensors[1].numpy(), config["cv"])
    seeds = [args.seed] if args.seed is not None else config["cv"]["run_seeds"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir or ROOT / "results" / f"{args.task}_{stamp}"
    output.mkdir(parents=True)
    save_json(output / "config.json", {
        **config,
        "run_seeds": seeds,
        "features": str(args.features.resolve()),
        "labels": str(args.labels.resolve()),
        "device": str(device),
        "save_checkpoint": args.save_checkpoint,
    })
    np.save(output / "shuffle_indices.npy", indices)

    runs = {}
    for seed in seeds:
        set_seed(seed)
        seed_dir = output / f"seed{seed}"
        seed_dir.mkdir()
        runs[seed] = []
        for number, split in enumerate(folds, start=1):
            result = train_fold(
                config, dataset, split, seed, number,
                device, seed_dir / f"fold{number}", args.save_checkpoint,
            )
            runs[seed].append(result)
    summary = summarize(runs, args.task)
    save_json(output / "summary.json", summary)
    for metric, item in summary.items():
        sd = "" if item["seed_std"] is None else f" ± {100 * item['seed_std']:.2f}"
        print(f"{metric}: {100 * item['mean']:.2f}{sd} %")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
